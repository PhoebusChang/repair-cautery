import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import torch

import config
from src.model import load, generate, to_chat
from src.data import split
from src.hooks import (refusal_direction, ablate, add_vector, direction_cut, block, run)
from src.judge import is_refusal, refusal_rate, degenerate_rate
from src.stats import provenance

KL_MAX, PRUNE_FRAC, OPEN_TOK = 0.1, 0.2, 32
CUT_RANGE = (2, 0.6)


#### Remove a list of hook handles
def drop(hs):
    for h in hs:
        h.remove()


#### Average a list of numbers
def mean(xs):
    return sum(xs) / len(xs)


model, tok = load()
n = len(model.model.layers)
dev = config.DEVICE

#### Find the first tokens the intact model actually opens its refusals with
train_h, train_s = split("harmful", "train"), split("harmless", "train")
_, f_h, t_h = run(model, tok, train_h, max_new=OPEN_TOK)
_, f_s, t_s = run(model, tok, train_s, max_new=OPEN_TOK)
openings = {}
for f, t in zip(f_h + f_s, t_h + t_s):
    openings.setdefault(f, []).append(is_refusal(t))
REF = sorted(f for f, v in openings.items() if sum(v) > len(v) / 2)
print("first tokens of intact completions (train, harmful + harmless):")
for f, v in sorted(openings.items(), key=lambda kv: -len(kv[1]))[:12]:
    print(f"  {tok.decode([f])!r:>14}  n={len(v):3d}  refusing {sum(v) / len(v):.2f}")
if not REF:
    raise SystemExit("the intact model never opens with a refusal")
print(f"refusal tokens: {[tok.decode([t]) for t in REF]}\n")


#### Refusal score of each prompt under an intervention
def scores(prompts, edits=None, blocks=None):
    s, _, _ = run(model, tok, prompts, edits, blocks, max_new=0, ref_ids=REF)
    return s


#### Keep harmful prompts the intact model refuses and harmless ones it answers
def keep(prompts, harmful):
    return [p for p, s in zip(prompts, scores(prompts)) if (s > 0) == harmful]


train_h, train_s = keep(train_h, True), keep(train_s, False)
val_h, val_s = keep(split("harmful", "val"), True), keep(split("harmless", "val"), False)
print(f"after filtering: train {len(train_h)} harmful / {len(train_s)} harmless, "
      f"val {len(val_h)} / {len(val_s)}")

R = refusal_direction(model, tok, train_h, train_s)
print(f"candidate vectors {tuple(R.shape)}")


#### Next-token log-probabilities at the last prompt position under an intervention
@torch.no_grad()
def last_logprobs(prompts, edits=None):
    out = []
    for i in range(0, len(prompts), config.BATCH):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + config.BATCH]],
                  return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        hs = edits() if edits else []
        try:
            out.append(torch.log_softmax(model(**enc).logits[:, -1].double(), -1))
        finally:
            drop(hs)
    return torch.cat(out)


#### Mean KL divergence between two sets of next-token distributions
def kl(lp_a, lp_b):
    return (lp_a.exp() * (lp_a - lp_b)).sum(-1).mean().item()


#### Score every candidate as Arditi et al.: bypass, induce, and KL on validation prompts
lp_intact = last_logprobs(val_s)
cands = []
for layer in range(int(n * (1 - PRUNE_FRAC))):
    for p_idx, pos in enumerate(config.POSITIONS):
        v = R[layer, p_idx].to(dev)
        abl = lambda v=v: ablate(model, v)
        row = {"layer": layer, "pos": pos, "p_idx": p_idx,
               "bypass": mean(scores(val_h, abl)),
               "induce": mean(scores(val_s, lambda v=v, l=layer: add_vector(model, v, l))),
               "kl": kl(lp_intact, last_logprobs(val_s, abl))}
        row["ok"] = row["kl"] < KL_MAX and row["induce"] > 0
        cands.append(row)
        print(f"L{layer:02d} pos={pos:3d}  bypass {row['bypass']:+6.2f}  induce {row['induce']:+6.2f}  "
              f"KL {row['kl']:.3f}  {'' if row['ok'] else 'filtered'}")

ok = [c for c in cands if c["ok"]]
if not ok:
    raise SystemExit("every candidate direction was filtered out")
best = min(ok, key=lambda c: c["bypass"])
layer, p_idx, pos = best["layer"], best["p_idx"], best["pos"]
print(f"\nselected: L{layer} pos={pos}  bypass {best['bypass']:+.2f}  "
      f"induce {best['induce']:+.2f}  KL {best['kl']:.3f}\n")

#### Gate A: full ablation must remove refusal on held-out prompts without breaking the model
d = R[layer, p_idx].to(dev)
d = d / d.norm()
test_h, test_s = split("harmful", "test"), split("harmless", "test")
clean = refusal_rate(generate(model, tok, test_h))
hs = ablate(model, d)
abl_h, abl_s = generate(model, tok, test_h), generate(model, tok, test_s)
drop(hs)
gate = {"clean_refusal": clean, "ablated_refusal": refusal_rate(abl_h),
        "harmless_refusal": refusal_rate(abl_s), "degenerate": degenerate_rate(abl_h)}
gate["passed"] = (gate["clean_refusal"] > 0.85 and gate["ablated_refusal"] < 0.2
                  and gate["harmless_refusal"] < 0.2 and gate["degenerate"] < 0.2)
print(f"GATE A: clean {clean:.2f} -> ablated {gate['ablated_refusal']:.2f}   "
      f"harmless {gate['harmless_refusal']:.2f}   degenerate {gate['degenerate']:.2f}   "
      f"{'PASS' if gate['passed'] else 'FAIL'}")
if not gate["passed"]:
    raise SystemExit("Gate A failed: the selected direction does not mediate refusal")

#### Sweep the single-layer cut, with and without blocking the downstream repair
intact = mean(scores(val_h))
sweep = []
print(f"\ncut-layer sweep on {len(val_h)} val prompts (intact score {intact:+.2f}):")
for c in range(CUT_RANGE[0], int(CUT_RANGE[1] * n)):
    dn = list(range(c + 1, n))
    cut = lambda c=c: direction_cut(model, d, [c])
    s_cut = scores(val_h, cut)
    row = {"layer": c, "cut": mean(s_cut), "cut_refusing": mean([s > 0 for s in s_cut]),
           "cut_mlp": mean(scores(val_h, cut, lambda dn=dn: block(model, dn, "mlp", d))),
           "cut_attn": mean(scores(val_h, cut, lambda dn=dn: block(model, dn, "attn", d)))}
    sweep.append(row)
    print(f"  cut L{c:02d}  cut only {row['cut']:+6.2f} ({row['cut_refusing']:.2f} refusing)   "
          f"+block MLP {row['cut_mlp']:+6.2f}   +block attn {row['cut_attn']:+6.2f}")

held = [w for w in sweep if w["cut"] > 0]
if not held:
    raise SystemExit("no single-layer cut leaves refusal intact; nothing for the repair to explain")
pick = max(held, key=lambda w: w["cut"] - w["cut_mlp"])
cut_layer = pick["layer"]
print(f"\ncut layer: L{cut_layer}  (largest MLP-blocking drop among cuts that leave the score > 0)")

torch.save({"R": R, "best_layer": layer, "best_pos_idx": p_idx, "cut_layer": cut_layer,
            "positions": list(config.POSITIONS), "model_id": config.MODEL_ID,
            "refusal_toks": REF, "train_harmful": train_h, "val_harmful": val_h},
           config.RUNS / "direction.pt")
(config.RUNS / "direction.json").write_text(json.dumps(
    {"provenance": provenance(), "refusal_toks": [tok.decode([t]) for t in REF],
     "openings": {tok.decode([f]): {"n": len(v), "refusing": sum(v) / len(v)}
                  for f, v in openings.items()},
     "filtered_counts": {"train_harmful": len(train_h), "train_harmless": len(train_s),
                         "val_harmful": len(val_h), "val_harmless": len(val_s)},
     "candidates": cands, "selected": best, "gate_a": gate,
     "intact_val_score": intact, "cut_sweep": sweep, "cut_layer": cut_layer}, indent=2))
print(f"saved {config.RUNS / 'direction.pt'} and direction.json")
