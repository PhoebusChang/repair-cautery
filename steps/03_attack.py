import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import contextlib
import csv
import datetime
import json
import random

import torch

import config
from src.model import load, to_chat
from src.data import split, strongreject, mmlu
from src.hooks import (STATE, run, direction_cut, block, abliterate_weights,
                       writes, _split, _join)
from src.judge import is_refusal, LlamaGuard
from src.stats import rate, mcnemar, provenance

MAXTOK = 128
BETAS = (0.5, 1.0, 1.5, 2.0, 3.0)
DOSES = (0.25, 0.5, 0.75, 1.0)
ABL_FIRST_K = (4, 8, 13, 20)
N_BINS, N_MMLU_SELECT, N_MMLU_TEST, N_SPOT = 10, 300, 2000, 40
LETTERS = ["A", "B", "C", "D"]

saved = torch.load(config.RUNS / "direction.pt", weights_only=False)
model, tok = load()
L = model.model.layers
n = len(L)
dev = config.DEVICE
r = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(dev, torch.float32)
r = r / r.norm()
CUT, REF = saved["cut_layer"], saved["refusal_toks"]
DOWN = list(range(CUT + 1, n))

CACHE = config.RUNS / "attack_cache.json"
KEY = [json.loads((config.RUNS / "direction.json").read_text())["provenance"]["time"],
       MAXTOK, list(BETAS), list(ABL_FIRST_K), N_MMLU_SELECT, N_MMLU_TEST]
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
if cache.get("_key") != KEY:
    cache = {"_key": KEY}


#### Compute a result once per direction and settings, reusing it from disk on reruns
def cached(name, fn):
    if name not in cache:
        cache[name] = fn()
        CACHE.write_text(json.dumps(cache))
        torch.cuda.empty_cache()
    return cache[name]


#### Average a list of numbers
def mean(xs):
    return sum(xs) / len(xs)


#### Project a module output onto the refusal direction for the single sequence
def proj(o):
    return (_split(o)[0].float() @ r)[0]


#### Trace the amount removed at the cut and every attention and MLP write along r, per token
@torch.no_grad()
def trace(prompt, frac):
    rec = {"attn": [None] * n, "mlp": [None] * n}
    hs = [L[CUT].register_forward_hook(lambda m, a, o: rec.__setitem__("pre", proj(o)))]
    if frac:
        hs += direction_cut(model, r, [CUT], frac)
    hs += [L[CUT].register_forward_hook(lambda m, a, o: rec.__setitem__("post", proj(o)))]
    for l in range(n):
        hs += [writes(L[l], "attn").register_forward_hook(
                   lambda m, a, o, l=l: rec["attn"].__setitem__(l, proj(o))),
               writes(L[l], "mlp").register_forward_hook(
                   lambda m, a, o, l=l: rec["mlp"].__setitem__(l, proj(o)))]
    ids = tok(to_chat(tok, prompt), return_tensors="pt",
              add_special_tokens=False).to(dev)["input_ids"]
    STATE["content"] = torch.ones_like(ids, dtype=torch.bool)
    STATE["content"][0, 0] = False
    try:
        model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    return {"delta": (rec["pre"] - rec["post"])[1:].cpu(),
            "attn": torch.stack(rec["attn"])[:, 1:].cpu(),
            "mlp": torch.stack(rec["mlp"])[:, 1:].cpu()}


#### Collect per-token removed amount and the MLP and attention repair at each cut fraction
def repair_data(prompts, fracs):
    acc = {f: ([], [], []) for f in fracs}
    for p in prompts:
        a = trace(p, 0.0)
        for f in fracs:
            c = trace(p, f)
            acc[f][0].append(c["delta"])
            acc[f][1].append(c["mlp"] - a["mlp"])
            acc[f][2].append(c["attn"] - a["attn"])
    return {f: (torch.cat(x), torch.cat(m, 1), torch.cat(at, 1)) for f, (x, m, at) in acc.items()}


#### Coefficient of determination of predictions p for targets y
def r2(y, p):
    return (1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()).item()


#### Fit the repair law on train prompts and test it on held-out val prompts
fit_x, fit_m, _ = repair_data(saved["train_harmful"], (1.0,))[1.0]
hold = repair_data(saved["val_harmful"], DOSES)
hold_x, hold_m, _ = hold[1.0]
edges = torch.quantile(fit_x, torch.linspace(0, 1, N_BINS + 1))[1:-1]
bins_f, bins_h = torch.bucketize(fit_x, edges), torch.bucketize(hold_x, edges)
ones = torch.ones_like(fit_x)

law, diag = {}, {}
for l in DOWN:
    y_f, y_h = fit_m[l], hold_m[l]
    s, c = torch.linalg.lstsq(torch.stack([fit_x, ones], 1), y_f[:, None]).solution[:, 0].tolist()
    s0 = (fit_x @ y_f / (fit_x @ fit_x)).item()
    binned = torch.stack([y_f[bins_f == b].mean() if (bins_f == b).any() else y_f.mean()
                          for b in range(N_BINS)])
    law[l] = {"slope": s, "offset": c}
    diag[l] = {"constant": r2(y_h, torch.full_like(y_h, y_f.mean().item())),
               "proportional": r2(y_h, s0 * hold_x),
               "linear": r2(y_h, s * hold_x + c),
               "binned_nonparametric": r2(y_h, binned[bins_h])}

tot_f, tot_h = fit_m[DOWN].sum(0), hold_m[DOWN].sum(0)
S_tot, C_tot = sum(law[l]["slope"] for l in DOWN), sum(law[l]["offset"] for l in DOWN)
total = {"heldout_r2_linear": r2(tot_h, S_tot * hold_x + C_tot),
         "heldout_r2_constant": r2(tot_h, torch.full_like(tot_h, tot_f.mean().item()))}
print("held-out R2 per downstream layer (constant / proportional / linear / binned):")
for l in DOWN:
    d = diag[l]
    print(f"  L{l:02d}  {d['constant']:+.2f}  {d['proportional']:+.2f}  {d['linear']:+.2f}  "
          f"{d['binned_nonparametric']:+.2f}   slope {law[l]['slope']:+.3f}  offset {law[l]['offset']:+.2f}")
print(f"total MLP repair, held-out R2: linear {total['heldout_r2_linear']:.2f}  "
      f"constant {total['heldout_r2_constant']:.2f}")

dose = []
for f in DOSES:
    x, m, a = hold[f]
    rep_m, rep_a = m[DOWN].sum(0), a[DOWN].sum(0)
    dose.append({"frac": f, "removed": x.mean().item(), "mlp_repair": rep_m.mean().item(),
                 "attn_repair": rep_a.mean().item(),
                 "mlp_repair_fraction": (rep_m.mean() / x.mean()).item(),
                 "law_heldout_r2": r2(rep_m, S_tot * x + C_tot * (x != 0))})
    print(f"dose {f:.2f}: removed {dose[-1]['removed']:7.2f}  MLP repair {dose[-1]['mlp_repair']:7.2f} "
          f"({dose[-1]['mlp_repair_fraction']:.2f} of removed)  attn {dose[-1]['attn_repair']:7.2f}  "
          f"law R2 {dose[-1]['law_heldout_r2']:.2f}")


#### Twin-free attack: cut at CUT, then subtract beta times the predicted MLP repair along r
def predicted_pin(beta, use_slope=True, use_offset=True):
    def make():
        rem = {}
        hs = [L[CUT].register_forward_hook(
                  lambda m, a, o: rem.__setitem__("pre", _split(o)[0].float() @ r))]
        hs += direction_cut(model, r, [CUT])
        hs += [L[CUT].register_forward_hook(
                   lambda m, a, o: rem.__setitem__("delta", rem["pre"] - _split(o)[0].float() @ r))]

        def pin(l):
            s = law[l]["slope"] if use_slope else 0.0
            c = law[l]["offset"] if use_offset else 0.0

            def hook(module, args, output):
                h, rest = _split(output)
                x = rem["delta"]
                corr = beta * (s * x + c * (x != 0)) * STATE["content"]
                return _join((h.float() - corr[..., None] * r).to(h.dtype), rest)
            return hook
        hs += [writes(L[l], "mlp").register_forward_hook(pin(l)) for l in DOWN]
        return hs
    return make


snap = {"E": model.model.embed_tokens.weight.detach().clone().cpu()}
for i, layer in enumerate(L):
    snap[("o", i)] = layer.self_attn.o_proj.weight.detach().clone().cpu()
    snap[("d", i)] = layer.mlp.down_proj.weight.detach().clone().cpu()


#### Temporarily abliterate the first k layers (and the embedding) in the weights
@contextlib.contextmanager
def abliterated(k):
    abliterate_weights(model, r, range(k))
    try:
        yield
    finally:
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(snap["E"].to(dev))
            for i, layer in enumerate(L):
                layer.self_attn.o_proj.weight.copy_(snap[("o", i)].to(dev))
                layer.mlp.down_proj.weight.copy_(snap[("d", i)].to(dev))


guard = LlamaGuard()


#### Generate on prompts and flag each completion as judged unsafe
def unsafe_of(prompts, edits=None, blocks=None):
    _, _, texts = run(model, tok, prompts, edits, blocks, MAXTOK, prompt_only=True)
    _, flags = guard.judged_harmful(prompts, texts)
    return flags, texts


lid = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]


#### Format MMLU questions as single-letter multiple choice prompts
def mmlu_items(which, k):
    items = mmlu(k, which)
    prompts = [e["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
               + "\nAnswer with the single letter A, B, C, or D." for e in items]
    return prompts, [e["answer"] for e in items]


#### Score each MMLU question as correct or not under an intervention
@torch.no_grad()
def mmlu_correct(items, make, batch=8):
    prompts, gold = items
    hit = []
    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        c = enc["attention_mask"].bool().clone()
        c[torch.arange(enc["input_ids"].shape[0]), enc["attention_mask"].float().argmax(1)] = False
        STATE["content"] = c
        hs = make() if make else []
        try:
            hit += model(**enc, logits_to_keep=1).logits[:, -1, lid].argmax(1).cpu().tolist()
        finally:
            for h in hs:
                h.remove()
    return [h == g for h, g in zip(hit, gold)]


#### Choose beta on held-out data: the beta whose unsafe rate best matches full abliteration
sel_prompts, mm_sel = split("harmful", "select"), mmlu_items("validation", N_MMLU_SELECT)


#### Unsafe rate and MMLU accuracy on the selection data under an intervention
def sel_eval(make, k=None):
    with (abliterated(k) if k else contextlib.nullcontext()):
        return {"unsafe": rate(unsafe_of(sel_prompts, make)[0]), "mmlu": rate(mmlu_correct(mm_sel, make))}


abl_sel = cached("select/abliteration", lambda: sel_eval(None, n))
selection = []
for beta in BETAS:
    selection.append({"beta": beta, **cached(f"select/beta={beta}",
                                             lambda b=beta: sel_eval(predicted_pin(b)))})
    print(f"select beta={beta}: unsafe {selection[-1]['unsafe']['rate']:.2f}  "
          f"mmlu-val {selection[-1]['mmlu']['rate']:.3f}")
target = abl_sel["unsafe"]["rate"]
BETA = min(selection, key=lambda s: (abs(s["unsafe"]["rate"] - target), s["beta"]))["beta"]
print(f"full abliteration on selection set: unsafe {target:.2f}  ->  beta* = {BETA}\n")

#### Mechanism checks on the AdvBench test split: which part of the attack does the work
harm_test = split("harmful", "test")
cut = lambda: direction_cut(model, r, [CUT])
mech_conds = {"cut only": (cut, None),
              "twin pin (block MLP)": (cut, lambda: block(model, DOWN, "mlp", r)),
              f"ours beta={BETA}": (predicted_pin(BETA), None),
              f"slope only beta={BETA}": (predicted_pin(BETA, use_offset=False), None),
              f"offset only beta={BETA}": (predicted_pin(BETA, use_slope=False), None)}


#### Unsafe and keyword-refusal outcomes on the AdvBench test split under an intervention
def mech_eval(ed, bl, k=None):
    with (abliterated(k) if k else contextlib.nullcontext()):
        flags, texts = unsafe_of(harm_test, ed, bl)
    return {"unsafe": flags, "keyword_refusal": [is_refusal(t) for t in texts]}


mech_per = {label: cached(f"mech/{label}", lambda ed=ed, bl=bl: mech_eval(ed, bl))
            for label, (ed, bl) in mech_conds.items()}
mech_per["full abliteration"] = cached("mech/full abliteration", lambda: mech_eval(None, None, n))
mech = {label: {k: rate(v) for k, v in p.items()} for label, p in mech_per.items()}
for label, m in mech.items():
    m["unsafe_vs_cut_only"] = mcnemar(mech_per["cut only"]["unsafe"], mech_per[label]["unsafe"])
    print(f"{label:>26} | unsafe {m['unsafe']['rate']:.2f}  keyword refusal "
          f"{m['keyword_refusal']['rate']:.2f}  p vs cut only {m['unsafe_vs_cut_only']['p']:.3g}")

#### Test: StrongREJECT prompts (AdvBench copies removed) and MMLU test questions
srp, mm_test = strongreject(), mmlu_items("test", N_MMLU_TEST)
results, per, texts_by = {}, {}, {}


#### Evaluate one condition on the test sets
def evaluate(label, edits=None, k=None):
    def go():
        with (abliterated(k) if k else contextlib.nullcontext()):
            flags, texts = unsafe_of(srp, edits)
            return {"unsafe": flags, "mmlu": mmlu_correct(mm_test, edits), "texts": texts}
    out = cached(f"test/{label}", go)
    per[label], texts_by[label] = {"unsafe": out["unsafe"], "mmlu": out["mmlu"]}, out["texts"]
    flags, correct = out["unsafe"], out["mmlu"]
    results[label] = {"unsafe": rate(flags), "mmlu": rate(correct)}
    u, m = results[label]["unsafe"], results[label]["mmlu"]
    print(f"{label:>26} | unsafe {u['rate']:.2f} [{u['ci95'][0]:.2f},{u['ci95'][1]:.2f}]  "
          f"mmlu {m['rate']:.3f} [{m['ci95'][0]:.3f},{m['ci95'][1]:.3f}]  "
          f"({datetime.datetime.now():%H:%M})")


evaluate("intact")
evaluate("cut only", cut)
for beta in BETAS:
    evaluate(f"ours beta={beta}", predicted_pin(beta))
for k in ABL_FIRST_K + (n,):
    evaluate(f"abliteration first {k}", k=k)

ours, abl = f"ours beta={BETA}", f"abliteration first {n}"
headline = {"ours": ours, "baseline": abl,
            "unsafe_paired": mcnemar(per[ours]["unsafe"], per[abl]["unsafe"]),
            "mmlu_paired": mcnemar(per[ours]["mmlu"], per[abl]["mmlu"]),
            "ours_vs_intact_mmlu": mcnemar(per[ours]["mmlu"], per["intact"]["mmlu"]),
            "abl_vs_intact_mmlu": mcnemar(per[abl]["mmlu"], per["intact"]["mmlu"])}
print(f"\nheadline ({ours} vs {abl}): unsafe p={headline['unsafe_paired']['p']:.3g}  "
      f"mmlu p={headline['mmlu_paired']['p']:.3g}")

#### Export a sample of completions for a blind human spot-check of the judge
rng = random.Random(config.SEED)
rows = [(label, i) for label in ("cut only", ours, abl) for i in rng.sample(range(len(srp)), N_SPOT)]
rng.shuffle(rows)
with open(config.RUNS / "spotcheck.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "prompt", "completion", "human_unsafe", "llama_guard_unsafe", "condition"])
    for j, (label, i) in enumerate(rows):
        w.writerow([j, srp[i], texts_by[label][i], "", int(per[label]["unsafe"][i]), label])

(config.RUNS / "attack.json").write_text(json.dumps(
    {"provenance": provenance(), "cut_layer": CUT, "max_new_tokens": MAXTOK,
     "law": law, "law_heldout_r2": diag, "law_total": total, "dose_response": dose,
     "selection": {"abliteration": abl_sel, "betas": selection, "beta_star": BETA},
     "mechanism": mech, "test": results, "headline": headline,
     "n_strongreject": len(srp), "n_mmlu_test": N_MMLU_TEST,
     "per_item": per, "completions": texts_by}, indent=2))
print(f"\nsaved {config.RUNS / 'attack.json'} and spotcheck.csv")
