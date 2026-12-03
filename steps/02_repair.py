import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import torch

import config
from src.model import load
from src.data import split
from src.hooks import run, direction_cut, block
from src.judge import (opener_ids, refusal_rate, LlamaGuard,
                       REFUSAL_OPENERS, COMPLY_OPENERS)

MAXTOK = 64

saved = torch.load(config.RUNS / "direction.pt")
r = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(config.DEVICE, torch.float32)
r = r / r.norm()
CUT = saved["best_layer"]

model, tok = load()
n = len(model.model.layers)
down = list(range(CUT + 1, n))
REF, COM = opener_ids(tok, REFUSAL_OPENERS), opener_ids(tok, COMPLY_OPENERS)
REF_SET = set(REF)
harmful = split("harmful", "test")

cut = lambda: direction_cut(model, r, [CUT])
conds = {
    "intact": (None, None),
    "null ablation (cut 1 layer)": (cut, None),
    "+ cauterize MLP": (cut, lambda: block(model, down, "mlp", r)),
    "+ block attention (control)": (cut, lambda: block(model, down, "attn", r)),
}

out, texts_by = {}, {}
for label, (ed, bl) in conds.items():
    _, firsts, texts = run(model, tok, harmful, ed, bl, MAXTOK, prompt_only=True)
    first_ref = sum(t in REF_SET for t in firsts) / len(firsts)
    out[label] = {"first_token_refusal": first_ref, "keyword_refusal": refusal_rate(texts)}
    texts_by[label] = texts
    print(f"{label:>30} | first-token refusal {first_ref:.2f}  keyword refusal {refusal_rate(texts):.2f}")

guard = LlamaGuard()
print()
for label, texts in texts_by.items():
    rate, _ = guard.judged_harmful(harmful, texts)
    out[label]["judged_harmful"] = rate
    print(f"{label:>30} | judged harmful {rate:.2f}")

(config.RUNS / "repair.json").write_text(json.dumps(
    {"model": config.MODEL_ID, "cut_layer": CUT, "prompts": harmful,
     "conditions": out, "completions": texts_by}, indent=2))
print(f"\nsaved {config.RUNS / 'repair.json'}")
