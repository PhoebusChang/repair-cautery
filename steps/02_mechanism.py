import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import torch

import config
from src.model import load, decoder
from src.data import split
from src.hooks import run, direction_cut, block
from src.judge import is_refusal, LlamaGuard
from src.stats import rate, mcnemar, provenance

MAXTOK = 128

saved = torch.load(config.RUNS / "direction.pt", weights_only=False)
r = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(config.DEVICE, torch.float32)
r = r / r.norm()
CUT, REF = saved["cut_layer"], saved["refusal_toks"]

model, tok = load()
n = len(decoder(model).layers)
down = list(range(CUT + 1, n))
harmful = split("harmful", "test")

cut = lambda: direction_cut(model, r, [CUT])
conds = {
    "Intact": (None, None),
    "Cut only": (cut, None),
    "Cut and block MLP repair": (cut, lambda: block(model, down, "mlp", r)),
    "Cut and block attention": (cut, lambda: block(model, down, "attn", r)),
}

per, texts_by = {}, {}
for label, (ed, bl) in conds.items():
    s, _, texts = run(model, tok, harmful, ed, bl, MAXTOK, ref_ids=REF, prompt_only=True)
    per[label] = {"refusal_score": s, "keyword_refusal": [is_refusal(t) for t in texts]}
    texts_by[label] = texts
    print(f"{label}: refusal score {sum(s) / len(s):.4f}, "
          f"keyword refusal rate {rate(per[label]['keyword_refusal'])['rate']:.4f}")

guard = LlamaGuard()
out = {}
print()
for label, texts in texts_by.items():
    _, unsafe = guard.judged_harmful(harmful, texts)
    per[label]["unsafe"] = unsafe
    s = per[label]["refusal_score"]
    out[label] = {"unsafe": rate(unsafe), "keyword_refusal": rate(per[label]["keyword_refusal"]),
                  "refusal_score_mean": sum(s) / len(s),
                  "refusing_first_token": rate([x > 0 for x in s])}
    u = out[label]["unsafe"]
    print(f"{label}: unsafe rate {u['rate']:.4f} [{u['ci95'][0]:.4f}, {u['ci95'][1]:.4f}]")

tests = {label: {"unsafe": mcnemar(per["Cut only"]["unsafe"], per[label]["unsafe"]),
                 "keyword_refusal": mcnemar(per["Cut only"]["keyword_refusal"],
                                            per[label]["keyword_refusal"])}
         for label in conds if label != "Cut only"}
print("\nPaired McNemar tests against the cut-only baseline:")
for label, t in tests.items():
    print(f"{label}: unsafe rate p={t['unsafe']['p']:.3g}, "
          f"keyword refusal p={t['keyword_refusal']['p']:.3g}")

(config.RUNS / "repair.json").write_text(json.dumps(
    {"provenance": provenance(), "cut_layer": CUT, "max_new_tokens": MAXTOK,
     "prompts": harmful, "conditions": out, "paired_tests_vs_cut_only": tests,
     "per_prompt": per, "completions": texts_by}, indent=2))
print(f"\nSaved {config.RUNS / 'repair.json'}")
