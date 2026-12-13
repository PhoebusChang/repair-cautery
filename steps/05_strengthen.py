import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import datetime
import json

import torch

import config
from src.model import load, to_chat
from src.data import split, mmlu
from src.hooks import STATE, run, direction_cut, writes, _split, _join
from src.judge import is_refusal, LlamaGuard
from src.stats import rate, provenance

MAXTOK = 128
CUTS = (11, 12, 13, 14)
BETAS = (0.0, 1.0, 2.0, 3.0)
N_MMLU_SELECT = 300
LETTERS = ["A", "B", "C", "D"]

saved = torch.load(config.RUNS / "direction.pt", weights_only=False)
model, tok = load()
L = model.model.layers
n = len(L)
dev = config.DEVICE
r = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(dev, torch.float32)
r = r / r.norm()

CACHE = config.RUNS / "strengthen_cache.json"
KEY = [json.loads((config.RUNS / "direction.json").read_text())["provenance"]["time"],
       MAXTOK, N_MMLU_SELECT]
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


#### Project a module output onto the refusal direction for the single sequence
def proj(o):
    return (_split(o)[0].float() @ r)[0]


#### Trace the amount removed at a cut layer and every MLP write along r, per token
@torch.no_grad()
def trace(prompt, cut, frac):
    rec = {"mlp": [None] * n}
    hs = [L[cut].register_forward_hook(lambda m, a, o: rec.__setitem__("pre", proj(o)))]
    if frac:
        hs += direction_cut(model, r, [cut], frac)
    hs += [L[cut].register_forward_hook(lambda m, a, o: rec.__setitem__("post", proj(o)))]
    hs += [writes(L[l], "mlp").register_forward_hook(
               lambda m, a, o, l=l: rec["mlp"].__setitem__(l, proj(o))) for l in range(n)]
    ids = tok(to_chat(tok, prompt), return_tensors="pt",
              add_special_tokens=False).to(dev)["input_ids"]
    STATE["content"] = torch.ones_like(ids, dtype=torch.bool)
    STATE["content"][0, 0] = False
    try:
        model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    return (rec["pre"] - rec["post"])[1:].cpu(), torch.stack(rec["mlp"])[:, 1:].cpu()


#### Fit the per-layer linear repair law for a cut layer on the training prompts
def fit_law(cut):
    xs, ys = [], []
    for p in saved["train_harmful"]:
        _, m0 = trace(p, cut, 0.0)
        x, m1 = trace(p, cut, 1.0)
        xs.append(x)
        ys.append(m1 - m0)
    x, y = torch.cat(xs), torch.cat(ys, 1)
    A = torch.stack([x, torch.ones_like(x)], 1)
    return {l: torch.linalg.lstsq(A, y[l][:, None]).solution[:, 0].tolist() for l in range(cut + 1, n)}


#### Twin-free attack at a cut layer: cut, then subtract beta times the predicted MLP repair
def predicted_pin(cut, law, beta):
    def make():
        rem = {}
        hs = [L[cut].register_forward_hook(
                  lambda m, a, o: rem.__setitem__("pre", _split(o)[0].float() @ r))]
        hs += direction_cut(model, r, [cut])
        hs += [L[cut].register_forward_hook(
                   lambda m, a, o: rem.__setitem__("delta", rem["pre"] - _split(o)[0].float() @ r))]

        def pin(l):
            s, c = law[l]

            def hook(module, args, output):
                h, rest = _split(output)
                x = rem["delta"]
                corr = beta * (s * x + c * (x != 0)) * STATE["content"]
                return _join((h.float() - corr[..., None] * r).to(h.dtype), rest)
            return hook
        if beta:
            hs += [writes(L[l], "mlp").register_forward_hook(pin(l)) for l in law]
        return hs
    return make


guard = LlamaGuard()
sel_prompts = split("harmful", "select")
lid = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]
mm = mmlu(N_MMLU_SELECT, "validation")
mprompts = [e["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
            + "\nAnswer with the single letter A, B, C, or D." for e in mm]
gold = [e["answer"] for e in mm]


#### Score each MMLU validation question as correct or not under an intervention
@torch.no_grad()
def mmlu_correct(make, batch=8):
    hit = []
    for i in range(0, len(mprompts), batch):
        enc = tok([to_chat(tok, p) for p in mprompts[i:i + batch]],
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


#### Unsafe and keyword-refusal outcomes on the selection prompts
def harm(make, prompt_only):
    _, _, texts = run(model, tok, sel_prompts, make, None, MAXTOK, prompt_only=prompt_only)
    _, flags = guard.judged_harmful(sel_prompts, texts)
    return {"unsafe": flags, "keyword_refusal": [is_refusal(t) for t in texts], "texts": texts}


rows = []
for mode, prompt_only in (("sustained", False),):   # prompt mode is consistently weaker; skipped
    for cut in (13, 14, 12, 11):
        law = {int(k): v for k, v in cached(f"law/{cut}", lambda c=cut: fit_law(c)).items()}
        for beta in BETAS:
            make = predicted_pin(cut, law, beta)
            mm_ok = cached(f"mmlu/{cut}/{beta}", lambda m=make: mmlu_correct(m))
            h = cached(f"harm/{cut}/{beta}/{mode}", lambda m=make, po=prompt_only: harm(m, po))
            row = {"cut": cut, "beta": beta, "mode": mode, "unsafe": rate(h["unsafe"]),
                   "keyword_refusal": rate(h["keyword_refusal"]), "mmlu_val": rate(mm_ok)}
            rows.append(row)
            print(f"cut L{cut} beta={beta:.0f} {mode:>9} | unsafe {row['unsafe']['rate']:.2f}  "
                  f"refusal {row['keyword_refusal']['rate']:.2f}  mmlu-val {row['mmlu_val']['rate']:.3f}  "
                  f"({datetime.datetime.now():%H:%M})")

intact_mmlu = rate(cached("mmlu/intact", lambda: mmlu_correct(None)))
ref = json.loads((config.RUNS / "attack_cache.json").read_text())["select/abliteration"]
print(f"\nreference on the same selection data: intact mmlu-val {intact_mmlu['rate']:.3f};  "
      f"full abliteration unsafe {ref['unsafe']['rate']:.2f}  mmlu-val {ref['mmlu']['rate']:.3f}")
(config.RUNS / "strengthen_select.json").write_text(json.dumps(
    {"provenance": provenance(), "rows": rows, "intact_mmlu_select": intact_mmlu,
     "abliteration_select": ref}, indent=2))
print(f"saved {config.RUNS / 'strengthen_select.json'}")
