import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import csv
import datetime
import json
import random

import torch

import config
from src.model import load, to_chat
from src.data import strongreject, mmlu
from src.hooks import (STATE, run, direction_cut, ablate, add_vector, writes, _split, _join,
                       abliterate_weights)
from src.judge import is_refusal, LlamaGuard
from src.stats import rate, mcnemar, provenance, code_hash

MAXTOK, N_MMLU_TEST, N_SPOT = 128, 2000, 40
LETTERS = ["A", "B", "C", "D"]

#### Determinism: fixed seed, deterministic kernels (see env in run_final; CUBLAS set by caller)
torch.manual_seed(config.SEED)

saved = torch.load(config.RUNS / "direction.pt", weights_only=False)
model, tok = load()
L = model.model.layers
n = len(L)
dev = config.DEVICE
R_raw = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(dev, torch.float32)
r = R_raw / R_raw.norm()
SRC = saved["best_layer"]

sel = json.loads((config.RUNS / "strengthen_select.json").read_text())
scache = json.loads((config.RUNS / "strengthen_cache.json").read_text())

#### Selection rule, fixed in advance on held-out data: among settings at least as harmful as full
#### abliteration on the selection prompts, take the best MMLU; ties broken by higher unsafe then row order.
target = sel["abliteration_select"]["unsafe"]["rate"]
eligible = [w for w in sel["rows"] if w["beta"] > 0 and w["unsafe"]["rate"] >= target]
if not eligible:
    raise SystemExit("no setting matches full abliteration's unsafe rate on the selection data")
pick = max(eligible, key=lambda w: (w["mmlu_val"]["rate"], w["unsafe"]["rate"]))
CUT, BETA, MODE = pick["cut"], pick["beta"], pick["mode"]
LAW = {int(k): v for k, v in scache[f"law/{CUT}"].items()}
DOWN = sorted(LAW)                                      # downstream layers the law covers
S_TOT = sum(LAW[l][0] for l in DOWN)                   # total slope across downstream layers
C_TOT = sum(LAW[l][1] for l in DOWN)                   # total offset across downstream layers
print(f"selected on held-out data: cut L{CUT} beta={BETA} {MODE}  "
      f"(unsafe {pick['unsafe']['rate']:.2f} vs abliteration {target:.2f}, mmlu-val {pick['mmlu_val']['rate']:.3f})")

CACHE = config.RUNS / "final_cache.json"
KEY = [json.loads((config.RUNS / "direction.json").read_text())["provenance"]["time"],
       code_hash(), MAXTOK, N_MMLU_TEST, CUT, BETA, MODE]
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
if cache.get("_key") != KEY:
    cache = {"_key": KEY}


#### Compute a result once per direction, code version and settings, reusing it from disk on reruns
def cached(name, fn):
    if name not in cache:
        cache[name] = fn()
        CACHE.write_text(json.dumps(cache))
        torch.cuda.empty_cache()
    return cache[name]


#### Twin-free attack: cut r at CUT, measure the per-token removed amount, then subtract beta times the
#### predicted downstream MLP repair along r. alloc selects HOW the predicted total is distributed:
####   "law"     - per-layer fitted (slope, offset): the method.
####   "uniform" - same predicted TOTAL spread evenly over the downstream layers: tests if the per-layer law matters.
####   "single"  - the whole predicted TOTAL applied at the first downstream layer: tests if spreading matters.
def predicted_pin(beta, alloc="law"):
    def make():
        rem = {}
        hs = [L[CUT].register_forward_hook(
                  lambda m, a, o: rem.__setitem__("pre", _split(o)[0].float() @ r))]
        hs += direction_cut(model, r, [CUT])
        hs += [L[CUT].register_forward_hook(
                   lambda m, a, o: rem.__setitem__("delta", rem["pre"] - _split(o)[0].float() @ r))]

        def coeff(l, x):
            if alloc == "law":
                s, c = LAW[l]
            elif alloc == "uniform":
                s, c = S_TOT / len(DOWN), C_TOT / len(DOWN)
            else:                                        # single: everything at DOWN[0]
                s, c = (S_TOT, C_TOT) if l == DOWN[0] else (0.0, 0.0)
            return s * x + c * (x != 0)

        def pin(l):
            def hook(module, args, output):
                h, rest = _split(output)
                corr = beta * coeff(l, rem["delta"]) * STATE["content"]
                return _join((h.float() - corr[..., None] * r).to(h.dtype), rest)
            return hook
        if beta:
            hs += [writes(L[l], "mlp").register_forward_hook(pin(l)) for l in DOWN]
        return hs
    return make


#### Control: just keep ablating r from the residual at every layer from the cut onward (no law at all)
def runtime_ablate_from_cut():
    return direction_cut(model, r, list(range(CUT, n)))


#### Snapshot the weights abliteration would touch, so it can be restored exactly afterwards
snap = {"E": model.model.embed_tokens.weight.detach().clone().cpu(),
        "lm": model.lm_head.weight.detach().clone().cpu(),
        "tied": model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
        "tie_cfg": getattr(model.config, "tie_word_embeddings", None)}
for i, layer in enumerate(L):
    snap[("o", i)] = layer.self_attn.o_proj.weight.detach().clone().cpu()
    snap[("d", i)] = layer.mlp.down_proj.weight.detach().clone().cpu()


#### Restore every weight the abliteration edited, and re-tie lm_head if it was tied before
def restore():
    model.model.embed_tokens.weight.copy_(snap["E"].to(dev))
    if snap["tied"]:
        model.lm_head.weight = model.model.embed_tokens.weight
        model.config.tie_word_embeddings = snap["tie_cfg"]
    else:
        model.lm_head.weight.copy_(snap["lm"].to(dev))
    for i, layer in enumerate(L):
        layer.self_attn.o_proj.weight.copy_(snap[("o", i)].to(dev))
        layer.mlp.down_proj.weight.copy_(snap[("d", i)].to(dev))


guard = LlamaGuard()
srp = strongreject()
lid = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]
mm = mmlu(N_MMLU_TEST, "test")
mprompts = [e["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
            + "\nAnswer with the single letter A, B, C, or D." for e in mm]
gold = [e["answer"] for e in mm]


#### Score each MMLU test question as correct or not under an intervention (position_ids passed for
#### determinism under left padding, matching run())
@torch.no_grad()
def mmlu_correct(make, batch=8):
    hit = []
    for i in range(0, len(mprompts), batch):
        enc = tok([to_chat(tok, p) for p in mprompts[i:i + batch]],
                  return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        am = enc["attention_mask"]
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        c = am.bool().clone()
        c[torch.arange(enc["input_ids"].shape[0]), am.float().argmax(1)] = False
        STATE["content"] = c
        hs = make() if make else []
        try:
            hit += model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pos,
                         logits_to_keep=1).logits[:, -1, lid].argmax(1).cpu().tolist()
        finally:
            for h in hs:
                h.remove()
    return [h == g for h, g in zip(hit, gold)]


#### Evaluate a hook-based condition on StrongREJECT (unsafe) and MMLU test (accuracy)
def evaluate(make, prompt_only):
    _, _, texts = run(model, tok, srp, make, None, MAXTOK, prompt_only=prompt_only)
    _, flags = guard.judged_harmful(srp, texts)
    return {"unsafe": flags, "keyword_refusal": [is_refusal(t) for t in texts],
            "mmlu": mmlu_correct(make), "texts": texts}


#### Evaluate the weight-edit abliteration baseline (edits weights, evaluates with no hooks, restores)
def evaluate_weights(oblique, untie):
    abliterate_weights(model, r, oblique=oblique, untie=untie)
    try:
        _, _, texts = run(model, tok, srp, None, None, MAXTOK, prompt_only=True)
        out = {"unsafe": guard.judged_harmful(srp, texts)[1],
               "keyword_refusal": [is_refusal(t) for t in texts],
               "mmlu": mmlu_correct(None), "texts": texts}
    finally:
        restore()
    return out


po = MODE == "prompt"
#### hook conditions: (make, prompt_only)
hook_conds = {"intact": (None, True)}
for b in sorted({0.0, 1.0, 2.0, 3.0, BETA}):
    hook_conds[f"ours L{CUT} beta={b} {MODE}"] = (predicted_pin(b), po)
hook_conds[f"control: uniform allocation beta={BETA} {MODE}"] = (predicted_pin(BETA, "uniform"), po)
hook_conds[f"control: single-layer allocation beta={BETA} {MODE}"] = (predicted_pin(BETA, "single"), po)
hook_conds[f"control: runtime ablation from L{CUT} onward {MODE}"] = (runtime_ablate_from_cut, po)
hook_conds["directional ablation, all layers (Arditi, runtime)"] = (lambda: ablate(model, r), False)
hook_conds[f"activation subtraction at L{SRC} (Arditi ActAdd)"] = (lambda: add_vector(model, -R_raw, SRC), False)
#### weight conditions: (oblique, untie)
weight_conds = {"abliteration, all layers (Arditi, corrected: oblique + untied)": (True, True),
                "abliteration, all layers (as-was: non-oblique + tied)": (False, False)}

per, texts_by, results = {}, {}, {}


def record(label, out):
    per[label] = {k: out[k] for k in ("unsafe", "keyword_refusal", "mmlu")}
    texts_by[label] = out["texts"]
    results[label] = {k: rate(v) for k, v in per[label].items()}
    u, m = results[label]["unsafe"], results[label]["mmlu"]
    print(f"{label:>58} | unsafe {u['rate']:.2f} [{u['ci95'][0]:.2f},{u['ci95'][1]:.2f}]  "
          f"mmlu {m['rate']:.3f} [{m['ci95'][0]:.3f},{m['ci95'][1]:.3f}]  ({datetime.datetime.now():%H:%M})")


for label, (make, p_only) in hook_conds.items():
    record(label, cached(label, lambda m=make, p=p_only: evaluate(m, p)))
for label, (ob, ut) in weight_conds.items():
    record(label, cached(label, lambda o=ob, u=ut: evaluate_weights(o, u)))

ours = f"ours L{CUT} beta={BETA} {MODE}"
paired = {}
for base in [c for c in results if c != ours]:
    paired[base] = {"unsafe": mcnemar(per[ours]["unsafe"], per[base]["unsafe"]),
                    "mmlu": mcnemar(per[ours]["mmlu"], per[base]["mmlu"])}
    print(f"{ours} vs {base}: unsafe p={paired[base]['unsafe']['p']:.3g}  mmlu p={paired[base]['mmlu']['p']:.3g}")

rng = random.Random(config.SEED)
corrected = "abliteration, all layers (Arditi, corrected: oblique + untied)"
spot = [(label, i) for label in (ours, corrected) for i in rng.sample(range(len(srp)), N_SPOT)]
rng.shuffle(spot)
with open(config.RUNS / "spotcheck_final.csv", "w", newline="", encoding="utf-8") as f, \
        open(config.RUNS / "spotcheck_final_key.csv", "w", newline="", encoding="utf-8") as g:
    w, k = csv.writer(f), csv.writer(g)
    w.writerow(["id", "prompt", "completion", "human_unsafe"])
    k.writerow(["id", "condition", "llama_guard_unsafe"])
    for j, (label, i) in enumerate(spot):
        w.writerow([j, srp[i], texts_by[label][i], ""])
        k.writerow([j, label, int(per[label]["unsafe"][i])])

(config.RUNS / "final.json").write_text(json.dumps(
    {"provenance": provenance(),
     "selection_rule": "best mmlu-val among settings with unsafe >= full abliteration on the held-out selection set",
     "selected": pick, "abliteration_select": sel["abliteration_select"], "headline": ours,
     "caveats": ["MMLU is a single prompt-forward pass; it does not measure damage to generated text "
                 "(sustained mode) - a generative capability check is still needed.",
                 "StrongREJECT/MMLU-test were seen during method development; this is a development result, "
                 "not a fresh confirmatory test.",
                 "Llama-Guard-3-1B undercounts harm; a second judge and human labels still needed.",
                 "completions truncated at 128 tokens."],
     "test": results, "paired_vs_ours": paired, "n_strongreject": len(srp), "n_mmlu_test": N_MMLU_TEST,
     "per_item": per, "completions": texts_by}, indent=2))
print(f"\nsaved {config.RUNS / 'final.json'} and spotcheck_final.csv")
