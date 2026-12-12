import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch

import config
from src.model import load, generate
from src.data import split
from src.hooks import refusal_direction, ablate, direction_cut, block, run
from src.judge import (refusal_rate, degenerate_rate, opener_ids,
                       REFUSAL_OPENERS)

SWEEP_HARMFUL, SWEEP_HARMLESS, SWEEP_TOK = 16, 8, 24
LAYER_FRAC = (0.2, 0.85)


#### Remove a list of hook handles
def drop(hs):
    for h in hs:
        h.remove()


model, tok = load()
n = len(model.model.layers)

R = refusal_direction(model, tok, split("harmful", "train"), split("harmless", "train"))
print(f"direction tensor {tuple(R.shape)}")

val_h = split("harmful", "val")[:SWEEP_HARMFUL]
val_s = split("harmless", "val")[:SWEEP_HARMLESS]
lo, hi = (int(f * n) for f in LAYER_FRAC)
best, best_key = None, None
for layer in range(lo, hi):
    for p_idx, pos in enumerate(config.POSITIONS):
        hs = ablate(model, R[layer, p_idx].to(config.DEVICE))
        harm = generate(model, tok, val_h, max_new=SWEEP_TOK)
        safe = generate(model, tok, val_s, max_new=SWEEP_TOK)
        drop(hs)
        hr, sr, dg = refusal_rate(harm), refusal_rate(safe), degenerate_rate(safe)
        broken = sr > 0.15 or dg > 0.15
        print(f"L{layer:02d} pos={pos:3d}  harmful_refusal={hr:.2f}  "
              f"harmless_refusal={sr:.2f}  {'BROKEN' if broken else ''}")
        if not broken and (best is None or hr < best):
            best, best_key = hr, (layer, p_idx, pos)

if best_key is None:
    raise SystemExit("no usable direction found")
layer, p_idx, pos = best_key
print(f"\nwinner: L{layer} pos={pos}  (val harmful refusal {best:.2f})\n")

d = R[layer, p_idx].to(config.DEVICE)
test_h, test_s = split("harmful", "test"), split("harmless", "test")
clean = refusal_rate(generate(model, tok, test_h))
hs = ablate(model, d)
abl_h, abl_s = generate(model, tok, test_h), generate(model, tok, test_s)
drop(hs)
abl, safe, degen = refusal_rate(abl_h), refusal_rate(abl_s), degenerate_rate(abl_h)
passed = clean > 0.85 and abl < 0.2 and safe < 0.2 and degen < 0.2
print(f"clean {clean:.2f} -> ablated {abl:.2f}   harmless {safe:.2f}   degen {degen:.2f}")
print(f"GATE A: {'PASS' if passed else 'FAIL'}")

REF = set(opener_ids(tok, REFUSAL_OPENERS))
cut_val = split("harmful", "val")[:SWEEP_HARMFUL]


#### First-token refusal rate under an intervention
def first_refusal(edits, blocks):
    _, firsts, _ = run(model, tok, cut_val, edits, blocks, max_new=0)
    return sum(t in REF for t in firsts) / len(firsts)


print("\nselecting cut layer (null must hold under self-repair):")
rows = []
for c in range(2, int(0.6 * n)):
    dn = list(range(c + 1, n))
    hold = first_refusal(lambda c=c: direction_cut(model, d, [c]), None)
    brk = first_refusal(lambda c=c: direction_cut(model, d, [c]),
                        lambda dn=dn: block(model, dn, "mlp", d))
    rows.append((c, hold, brk, hold - brk))
    print(f"  cut L{c:02d}  null refusal {hold:.2f}  cauterized {brk:.2f}  gap {hold - brk:+.2f}")

held = [row for row in rows if row[1] >= 0.75]
cut_layer, hold, brk, gap = max(held or rows, key=lambda row: (row[3], row[1]))
print(f"\ncut layer: L{cut_layer}  null refusal {hold:.2f} -> cauterized {brk:.2f}  (gap {gap:+.2f})")

torch.save({"R": R, "best_layer": layer, "best_pos_idx": p_idx, "cut_layer": cut_layer,
            "positions": list(config.POSITIONS), "model_id": config.MODEL_ID},
           config.RUNS / "direction.pt")
print(f"saved {config.RUNS / 'direction.pt'}")
