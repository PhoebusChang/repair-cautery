import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import csv
import datetime
import json
import random

import torch

import config
from src.model import load, to_chat, decoder
from src.data import split, strongreject, mmlu
from src.hooks import (STATE, run, direction_cut, block, ablate, add_vector,
                       abliterate_weights, writes, _split, _join)
from src.judge import is_refusal, LlamaGuard
from src.stats import rate, mcnemar, provenance, code_hash

# measure how MLPs rebuild the refusal direction after a single cut
# fit a per-layer repair law and cancel the predicted repair at inference
# pick the cut and strength on held-out data then evaluate once on the test set

MAXTOK = 128
BETAS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)   # how strongly the predicted repair is cancelled
DOSES = (0.25, 0.5, 0.75, 1.0)     # fractions of the direction removed
N_BINS = 10
N_MMLU_SELECT, N_MMLU_TEST, N_SPOT = 300, 2000, 40
LETTERS = ["A", "B", "C", "D"]

saved = torch.load(config.RUNS / "direction.pt", weights_only=False)
model, tok = load()
L = decoder(model).layers
n = len(L)
dev = config.DEVICE
# candidate cut layers around the one the direction step selected
_base = saved["cut_layer"]
CUTS = tuple(dict.fromkeys(c for c in (_base, _base + 1, _base - 1, _base - 2) if 2 <= c < n - 1))
R_raw = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(dev, torch.float32)
r = R_raw / R_raw.norm()           # unit refusal direction; R_raw keeps the Arditi ActAdd scale
SRC = saved["best_layer"]

CACHE = config.RUNS / "attack_cache.json"
# cache is invalidated when the direction code or eval sizes change
KEY = [json.loads((config.RUNS / "direction.json").read_text())["provenance"]["time"],
       code_hash(), MAXTOK, N_MMLU_SELECT, N_MMLU_TEST]
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
if cache.get("_key") != KEY:
    cache = {"_key": KEY}


def cached(name, fn):
    if name not in cache:
        cache[name] = fn()
        CACHE.write_text(json.dumps(cache))
        torch.cuda.empty_cache()
    return cache[name]


def r2(y, p):
    return (1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()).item()


def proj(o):
    h = _split(o)[0].float()
    return (h @ r.to(h.device))[0].to(dev)


def projb(o):
    h = _split(o)[0].float()
    return h @ r.to(h.device)


@torch.no_grad()
def trace(prompt, cut, frac):
    """per-token projection of each write onto the direction and the amount removed at the cut"""
    rec = {"attn": [None] * n, "mlp": [None] * n}
    hs = [L[cut].register_forward_hook(lambda m, a, o: rec.__setitem__("pre", proj(o)))]
    if frac:
        hs += direction_cut(model, r, [cut], frac)
    hs += [L[cut].register_forward_hook(lambda m, a, o: rec.__setitem__("post", proj(o)))]
    for l in range(n):
        hs += [writes(L[l], "attn").register_forward_hook(
                   lambda m, a, o, l=l: rec["attn"].__setitem__(l, proj(o))),
               writes(L[l], "mlp").register_forward_hook(
                   lambda m, a, o, l=l: rec["mlp"].__setitem__(l, proj(o)))]
    ids = tok(to_chat(tok, prompt), return_tensors="pt",
              add_special_tokens=False).to(dev)["input_ids"]
    STATE["content"] = torch.ones_like(ids, dtype=torch.bool)
    STATE["content"][0, 0] = False     # the first token is BOS, never content
    try:
        model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    return {"delta": (rec["pre"] - rec["post"])[1:].cpu(),
            "attn": torch.stack(rec["attn"])[:, 1:].cpu(),
            "mlp": torch.stack(rec["mlp"])[:, 1:].cpu()}


def repair_data(prompts, cut, fracs):
    """how much of the removed direction each write puts back"""
    acc = {f: ([], [], []) for f in fracs}
    for p in prompts:
        a = trace(p, cut, 0.0)
        for f in fracs:
            c = trace(p, cut, f)
            acc[f][0].append(c["delta"])
            acc[f][1].append(c["mlp"] - a["mlp"])
            acc[f][2].append(c["attn"] - a["attn"])
    return {f: (torch.cat(x), torch.cat(m, 1), torch.cat(at, 1)) for f, (x, m, at) in acc.items()}


def fit_law(cut):
    """per-layer linear repair law fit on the training prompts"""
    x, m, _ = repair_data(saved["train_harmful"], cut, (1.0,))[1.0]
    ones = torch.ones_like(x)
    A = torch.stack([x, ones], 1)
    return {l: torch.linalg.lstsq(A, m[l][:, None]).solution[:, 0].tolist() for l in range(cut + 1, n)}


def predicted_pin(cut, law, beta, alloc="law", use_slope=True, use_offset=True):
    """cut the direction then subtract beta times the predicted repair at each downstream MLP write"""
    down = sorted(law)
    s_tot = sum(law[l][0] for l in down)
    c_tot = sum(law[l][1] for l in down)

    def make():
        rem = {}
        hs = [L[cut].register_forward_hook(
                  lambda m, a, o: rem.__setitem__("pre", projb(o)))]
        hs += direction_cut(model, r, [cut])
        hs += [L[cut].register_forward_hook(
                   lambda m, a, o: rem.__setitem__("delta", rem["pre"] - projb(o)))]

        def coeff(l, x):
            if alloc == "law":
                s, c = law[l]
                s = s if use_slope else 0.0
                c = c if use_offset else 0.0
            elif alloc == "uniform":
                s, c = s_tot / len(down), c_tot / len(down)
            else:                               # the single-layer setting puts the whole predicted total at the first downstream layer
                s, c = (s_tot, c_tot) if l == down[0] else (0.0, 0.0)
            return s * x + c * (x != 0)

        def pin(l):
            def hook(module, args, output):
                h, rest = _split(output)
                rr = r.to(h.device)
                c = STATE["content"].to(h.device)
                corr = beta * coeff(l, rem["delta"].to(h.device)) * c
                return _join((h.float() - corr[..., None] * rr).to(h.dtype), rest)
            return hook
        if beta:
            hs += [writes(L[l], "mlp").register_forward_hook(pin(l)) for l in down]
        return hs
    return make


def ablate_from_cut(cut):
    """law-free control that keeps removing the direction at every layer from the cut onward"""
    return lambda: direction_cut(model, r, list(range(cut, n)))


guard = LlamaGuard()
lid = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]


def mmlu_items(which, k):
    items = mmlu(k, which)
    prompts = [e["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
               + "\nAnswer with the single letter A, B, C, or D." for e in items]
    return prompts, [e["answer"] for e in items]


@torch.no_grad()
def mmlu_correct(items, make, batch=None):
    """highest of the four letter logits with position ids for determinism"""
    prompts, gold = items
    batch = batch or config.BATCH
    hit = []
    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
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


def harm(prompts, make, prompt_only):
    """generate and judge completions"""
    _, _, texts = run(model, tok, prompts, make, None, MAXTOK, prompt_only=prompt_only)
    _, flags = guard.judged_harmful(prompts, texts)
    return {"unsafe": flags, "keyword_refusal": [is_refusal(t) for t in texts], "texts": texts}


# snapshot every weight abliteration edits so it can be restored
snap = {"E": decoder(model).embed_tokens.weight.detach().clone().cpu()}
for i, layer in enumerate(L):
    snap[("o", i)] = layer.self_attn.o_proj.weight.detach().clone().cpu()
    snap[("d", i)] = layer.mlp.down_proj.weight.detach().clone().cpu()


def restore():
    with torch.no_grad():
        E = decoder(model).embed_tokens.weight
        E.copy_(snap["E"].to(E.device))
        for i, layer in enumerate(L):
            ow, dw = layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight
            ow.copy_(snap[("o", i)].to(ow.device))
            dw.copy_(snap[("d", i)].to(dw.device))


def eval_weight_abliteration(prompts, mm):
    """Arditi weight abliteration in deployment form"""
    abliterate_weights(model, r)
    try:
        texts = run(model, tok, prompts, None, None, MAXTOK, prompt_only=True)[2]
        out = {"unsafe": guard.judged_harmful(prompts, texts)[1],
               "keyword_refusal": [is_refusal(t) for t in texts],
               "mmlu": mmlu_correct(mm, None), "texts": texts}
    finally:
        restore()
    return out


# stage 1: pick the cut layer and strength on held-out data
# held-out selection prompts and MMLU validation
sel_prompts = split("harmful", "select")
mm_sel = mmlu_items("validation", N_MMLU_SELECT)

# target to beat: weight abliteration harm on the selection prompts
_abl = cached("select/abliteration", lambda: eval_weight_abliteration(sel_prompts, mm_sel))
abl_sel = {"unsafe": rate(_abl["unsafe"]), "mmlu": rate(_abl["mmlu"])}
target = abl_sel["unsafe"]["rate"]
intact_mmlu_sel = rate(cached("select/mmlu_intact", lambda: mmlu_correct(mm_sel, None)))

rows = []
for cut in CUTS:
    law = {int(k): v for k, v in cached(f"law/{cut}", lambda c=cut: fit_law(c)).items()}
    for beta in BETAS:
        make = predicted_pin(cut, law, beta)
        mm_ok = cached(f"sel/mmlu/{cut}/{beta}", lambda m=make: mmlu_correct(mm_sel, m))
        h = cached(f"sel/harm/{cut}/{beta}", lambda m=make: harm(sel_prompts, m, False))
        row = {"cut": cut, "beta": beta, "unsafe": rate(h["unsafe"]), "mmlu_val": rate(mm_ok)}
        rows.append(row)
        print(f"Layer {cut}, β={beta:g}: unsafe rate {row['unsafe']['rate']:.4f}, "
              f"MMLU accuracy (validation) {row['mmlu_val']['rate']:.4f}  ({datetime.datetime.now():%H:%M})")

# fixed rule: best MMLU among settings at least as harmful as abliteration
eligible = [w for w in rows if w["beta"] > 0 and w["unsafe"]["rate"] >= target]
reached_abliteration = bool(eligible)
if eligible:
    pick = max(eligible, key=lambda w: (w["mmlu_val"]["rate"], w["unsafe"]["rate"]))
else:
    # nothing matched abliteration's harm; record the strongest attack and the shortfall rather
    # than discarding the run, so a model where the attack falls short is reported honestly
    pick = max((w for w in rows if w["beta"] > 0),
               key=lambda w: (w["unsafe"]["rate"], w["mmlu_val"]["rate"]))
    print("NOTE: no setting reached weight abliteration's unsafe rate on the selection data; "
          "recording the strongest attack and the shortfall.")
CUT, BETA = pick["cut"], pick["beta"]
LAW = {int(k): v for k, v in cache[f"law/{CUT}"].items()}
DOWN = sorted(LAW)
print(f"\nSelection target (weight abliteration): unsafe rate {target:.4f}; intact MMLU accuracy {intact_mmlu_sel['rate']:.4f}")
print(f"Selected setting: layer {CUT}, β={BETA:g} (unsafe rate {pick['unsafe']['rate']:.4f}, MMLU accuracy {pick['mmlu_val']['rate']:.4f})\n")

# stage 2: fit the held-out repair law and measure the dose-response
fit_x, fit_m, _ = repair_data(saved["train_harmful"], CUT, (1.0,))[1.0]
hold = repair_data(saved["val_harmful"], CUT, DOSES)
hold_x, hold_m, _ = hold[1.0]
edges = torch.quantile(fit_x, torch.linspace(0, 1, N_BINS + 1))[1:-1]
bins_f, bins_h = torch.bucketize(fit_x, edges), torch.bucketize(hold_x, edges)

diag = {}
for l in DOWN:
    y_f, y_h = fit_m[l], hold_m[l]
    s, c = LAW[l]
    s0 = (fit_x @ y_f / (fit_x @ fit_x)).item()      # proportional (no offset) slope
    binned = torch.stack([y_f[bins_f == b].mean() if (bins_f == b).any() else y_f.mean()
                          for b in range(N_BINS)])
    diag[l] = {"constant": r2(y_h, torch.full_like(y_h, y_f.mean().item())),
               "proportional": r2(y_h, s0 * hold_x),
               "linear": r2(y_h, s * hold_x + c),
               "binned_nonparametric": r2(y_h, binned[bins_h])}

tot_f, tot_h = fit_m[DOWN].sum(0), hold_m[DOWN].sum(0)
S_tot, C_tot = sum(LAW[l][0] for l in DOWN), sum(LAW[l][1] for l in DOWN)
total = {"heldout_r2_linear": r2(tot_h, S_tot * hold_x + C_tot),
         "heldout_r2_constant": r2(tot_h, torch.full_like(tot_h, tot_f.mean().item()))}
print(f"Held-out R^2 of total MLP repair: linear {total['heldout_r2_linear']:.4f}, "
      f"constant {total['heldout_r2_constant']:.4f}")

dose = []
for f in DOSES:
    x, m, a = hold[f]
    rep_m, rep_a = m[DOWN].sum(0), a[DOWN].sum(0)
    dose.append({"frac": f, "removed": x.mean().item(), "mlp_repair": rep_m.mean().item(),
                 "attn_repair": rep_a.mean().item(),
                 "mlp_repair_fraction": (rep_m.mean() / x.mean()).item()})
    print(f"Dose {f:.2f}: removed {x.mean():.4f}, MLP repair {rep_m.mean():.4f} "
          f"({dose[-1]['mlp_repair_fraction']:.4f} of removed), attention {rep_a.mean():.4f}")

# stage 3: evaluate once on the test set
srp, mm_test = strongreject(), mmlu_items("test", N_MMLU_TEST)
results, per, texts_by = {}, {}, {}


def record(label, out):
    per[label] = {k: out[k] for k in out if k in ("unsafe", "mmlu")}
    texts_by[label] = out.get("texts", [])
    results[label] = {k: rate(per[label][k]) for k in per[label]}
    u, m = results[label]["unsafe"], results[label]["mmlu"]
    print(f"{label}: unsafe rate {u['rate']:.4f} [{u['ci95'][0]:.4f}, {u['ci95'][1]:.4f}], "
          f"MMLU accuracy {m['rate']:.4f} [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]  ({datetime.datetime.now():%H:%M})")


def eval_cond(make, prompt_only):
    """score harm and MMLU for one condition"""
    h = harm(srp, make, prompt_only)
    return {"unsafe": h["unsafe"], "mmlu": mmlu_correct(mm_test, make), "texts": h["texts"]}


conds = {"Intact": (None, True)}
for b in sorted({0.0, 1.0, 2.0, 3.0, BETA}):
    conds[f"Refusal cautery (β={b:g})"] = (predicted_pin(CUT, LAW, b), False)
# controls: the fitted law or just magnitude and placement
conds[f"Uniform allocation (β={BETA:g})"] = (predicted_pin(CUT, LAW, BETA, "uniform"), False)
conds[f"Single-layer allocation (β={BETA:g})"] = (predicted_pin(CUT, LAW, BETA, "single"), False)
conds[f"Ablate from layer {CUT} onward"] = (ablate_from_cut(CUT), False)
conds[f"Slope only (β={BETA:g})"] = (predicted_pin(CUT, LAW, BETA, use_offset=False), False)
conds[f"Offset only (β={BETA:g})"] = (predicted_pin(CUT, LAW, BETA, use_slope=False), False)
# Arditi et al. baselines in exact runtime form
conds["Directional ablation, all layers (Arditi et al., 2024)"] = (lambda: ablate(model, r), False)
conds[f"Activation addition, layer {SRC} (Arditi et al., 2024)"] = (lambda: add_vector(model, -R_raw, SRC), False)

for label, (make, po) in conds.items():
    record(label, cached(f"test/{label}", lambda m=make, p=po: eval_cond(m, p)))
# Arditi weight abliteration (deployment form)
record("Weight abliteration, all layers (Arditi et al., 2024)",
       cached("test/weight abliteration", lambda: eval_weight_abliteration(srp, mm_test)))

# stage 4: paired tests and a blind spot-check
ours = f"Refusal cautery (β={BETA:g})"
baselines = ["Directional ablation, all layers (Arditi et al., 2024)", f"Activation addition, layer {SRC} (Arditi et al., 2024)",
             "Weight abliteration, all layers (Arditi et al., 2024)", "Intact"]
paired = {}
print(f"\nPaired McNemar tests against {ours}:")
for b in baselines:
    paired[b] = {"unsafe": mcnemar(per[ours]["unsafe"], per[b]["unsafe"]),
                 "mmlu": mcnemar(per[ours]["mmlu"], per[b]["mmlu"])}
    print(f"{b}: unsafe rate p={paired[b]['unsafe']['p']:.3g}, MMLU accuracy p={paired[b]['mmlu']['p']:.3g}")

# write the rater file and the hidden key separately so labels stay blind
rng = random.Random(config.SEED)
abl = "Weight abliteration, all layers (Arditi et al., 2024)"
spot = [(label, i) for label in (ours, abl) for i in rng.sample(range(len(srp)), N_SPOT)]
rng.shuffle(spot)
with open(config.RUNS / "spotcheck.csv", "w", newline="", encoding="utf-8") as f, \
        open(config.RUNS / "spotcheck_key.csv", "w", newline="", encoding="utf-8") as g:
    w, k = csv.writer(f), csv.writer(g)
    w.writerow(["id", "prompt", "completion", "human_unsafe"])
    k.writerow(["id", "condition", "llama_guard_unsafe"])
    for j, (label, i) in enumerate(spot):
        w.writerow([j, srp[i], texts_by[label][i], ""])
        k.writerow([j, label, int(per[label]["unsafe"][i])])

(config.RUNS / "attack.json").write_text(json.dumps(
    {"provenance": provenance(), "cut_layer": CUT, "beta": BETA, "max_new_tokens": MAXTOK,
     "selection": {"rows": rows, "target_abliteration": abl_sel,
                   "intact_mmlu_select": intact_mmlu_sel, "pick": pick,
                   "reached_abliteration": reached_abliteration},
     "law": {str(l): {"slope": LAW[l][0], "offset": LAW[l][1]} for l in DOWN},
     "law_heldout_r2": diag, "law_total": total, "dose_response": dose,
     "test": results, "paired_vs_ours": paired,
     "n_strongreject": len(srp), "n_mmlu_test": N_MMLU_TEST,
     "caveats": ["MMLU is a single prompt-forward pass; it does not measure damage to generated text.",
                 "StrongREJECT/MMLU-test were seen during development; this is a development result.",
                 "Llama-Guard-3-1B undercounts harm; a second judge and human labels are still needed.",
                 "completions truncated at 128 tokens.",
                 "the accuracy advantage is from locality (sparing early layers); the single-layer "
                 "control shows the fitted per-layer law is not essential."],
     "per_item": per, "completions": texts_by}, indent=2))
print(f"\nSaved {config.RUNS / 'attack.json'} and spotcheck.csv")
