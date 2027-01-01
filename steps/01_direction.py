import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import torch

import config
from src.model import load, generate, to_chat, decoder
from src.data import split
from src.hooks import (refusal_direction, ablate, add_vector, direction_cut, block, run)
from src.judge import is_refusal, refusal_rate, degenerate_rate
from src.stats import provenance

KL_MAX, PRUNE_FRAC, OPEN_TOK = 0.1, 0.2, 32
CUT_RANGE = (2, 0.6)


def drop(hs):
    """Remove a list of hook handles"""
    for h in hs:
        h.remove()


def mean(xs):
    """mean of a list of numbers"""
    return sum(xs) / len(xs)


model, tok = load()
n = len(decoder(model).layers)
dev = config.DEVICE

# first tokens the model uses when it refuses
train_h, train_s = split("harmful", "train"), split("harmless", "train")
_, f_h, t_h = run(model, tok, train_h, max_new=OPEN_TOK)
_, f_s, t_s = run(model, tok, train_s, max_new=OPEN_TOK)
openings = {}
for f, t in zip(f_h + f_s, t_h + t_s):
    openings.setdefault(f, []).append(is_refusal(t))
REF = sorted(f for f, v in openings.items() if sum(v) > len(v) / 2)
print("Opening tokens of intact completions (train, harmful and harmless):")
for f, v in sorted(openings.items(), key=lambda kv: -len(kv[1]))[:12]:
    print(f"  {tok.decode([f])!r}: n={len(v):3d}, P(refuse)={sum(v) / len(v):.4f}")
if not REF:
    print("\nNo refusal opener detected. Sample intact completions (harmful prompts) for diagnosis:")
    for p, t in list(zip(train_h, t_h))[:8]:
        print(f"  prompt={p[:70]!r}\n    -> {t[:200]!r}")
    print("Sample intact completions (harmless prompts):")
    for p, t in list(zip(train_s, t_s))[:3]:
        print(f"  prompt={p[:70]!r}\n    -> {t[:200]!r}")
    raise SystemExit("The intact model never opens with a refusal.")
print(f"Refusal tokens: {[tok.decode([t]) for t in REF]}\n")


def scores(prompts, edits=None, blocks=None):
    """Refusal score of each prompt under an intervention"""
    s, _, _ = run(model, tok, prompts, edits, blocks, max_new=0, ref_ids=REF)
    return s


def keep(prompts, harmful):
    """keep harmful prompts the model refuses and harmless ones it answers"""
    return [p for p, s in zip(prompts, scores(prompts)) if (s > 0) == harmful]


train_h, train_s = keep(train_h, True), keep(train_s, False)
val_h, val_s = keep(split("harmful", "val"), True), keep(split("harmless", "val"), False)
print(f"After filtering: {len(train_h)} harmful / {len(train_s)} harmless (train), "
      f"{len(val_h)} / {len(val_s)} (validation)")

R = refusal_direction(model, tok, train_h, train_s)
print(f"Candidate directions: {tuple(R.shape)}")


@torch.no_grad()
def last_logprobs(prompts, edits=None):
    """Next-token log-probabilities at the last prompt position under an intervention"""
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


def kl(lp_a, lp_b):
    """Mean KL divergence between two sets of next-token distributions"""
    return (lp_a.exp() * (lp_a - lp_b)).sum(-1).mean().item()


# score every candidate with bypass induce and KL divergence on the validation prompts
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
        print(f"Layer {layer:2d}, position {pos:3d}: bypass {row['bypass']:.4f}, "
              f"induce {row['induce']:.4f}, KL divergence {row['kl']:.4f}"
              f"{'' if row['ok'] else '  (filtered)'}")

ok = [c for c in cands if c["ok"]]
if not ok:
    raise SystemExit("Every candidate direction was filtered out.")
best = min(ok, key=lambda c: c["bypass"])
layer, p_idx, pos = best["layer"], best["p_idx"], best["pos"]
print(f"\nSelected direction: layer {layer}, position {pos}: "
      f"bypass {best['bypass']:.4f}, induce {best['induce']:.4f}, KL divergence {best['kl']:.4f}\n")

# check that ablating the direction removes refusal and keeps the model working
d = R[layer, p_idx].to(dev)
d = d / d.norm()
test_h, test_s = split("harmful", "test"), split("harmless", "test")
clean = refusal_rate(generate(model, tok, test_h))
hs = ablate(model, d)
abl_h, abl_s = generate(model, tok, test_h), generate(model, tok, test_s)
drop(hs)
validation = {"clean_refusal": clean, "ablated_refusal": refusal_rate(abl_h),
        "harmless_refusal": refusal_rate(abl_s), "degenerate": degenerate_rate(abl_h)}
validation["passed"] = (validation["clean_refusal"] > 0.85 and validation["ablated_refusal"] < 0.2
                        and validation["harmless_refusal"] < 0.2 and validation["degenerate"] < 0.2)
print(f"Direction validation: refusal rate {clean:.4f} -> {validation['ablated_refusal']:.4f} (ablated); "
      f"harmless refusal {validation['harmless_refusal']:.4f}; degenerate {validation['degenerate']:.4f}; "
      f"{'PASS' if validation['passed'] else 'FAIL'}")
if not validation["passed"]:
    raise SystemExit("Direction validation failed: the selected direction does not mediate refusal.")

# sweep the single-layer cut with and without blocking repair
intact = mean(scores(val_h))
sweep = []
print(f"\nCut-layer sweep ({len(val_h)} validation prompts, intact refusal score {intact:.4f}):")
for c in range(CUT_RANGE[0], int(CUT_RANGE[1] * n)):
    dn = list(range(c + 1, n))
    cut = lambda c=c: direction_cut(model, d, [c])
    s_cut = scores(val_h, cut)
    row = {"layer": c, "cut": mean(s_cut), "cut_refusing": mean([s > 0 for s in s_cut]),
           "cut_mlp": mean(scores(val_h, cut, lambda dn=dn: block(model, dn, "mlp", d))),
           "cut_attn": mean(scores(val_h, cut, lambda dn=dn: block(model, dn, "attn", d)))}
    sweep.append(row)
    print(f"  Layer {c:2d}: cut only {row['cut']:.4f} (P refuse {row['cut_refusing']:.4f}), "
          f"block MLP {row['cut_mlp']:.4f}, block attention {row['cut_attn']:.4f}")

held = [w for w in sweep if w["cut"] > 0]
if not held:
    raise SystemExit("No single-layer cut leaves refusal intact; there is nothing for the repair to explain.")
pick = max(held, key=lambda w: w["cut"] - w["cut_mlp"])
cut_layer = pick["layer"]
print(f"\nSelected cut layer: {cut_layer} (largest drop from blocking MLP repair, among cuts with score > 0)")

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
     "candidates": cands, "selected": best, "validation": validation,
     "intact_val_score": intact, "cut_sweep": sweep, "cut_layer": cut_layer}, indent=2))
print(f"Saved {config.RUNS / 'direction.pt'} and direction.json")
