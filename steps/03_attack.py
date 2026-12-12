import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import torch

import config
from src.model import load, to_chat
from src.data import split, strongreject, mmlu
from src.hooks import (STATE, run, direction_cut, block, abliterate_weights,
                       writes, _split, _join)
from src.judge import (opener_ids, refusal_rate, LlamaGuard,
                       REFUSAL_OPENERS, COMPLY_OPENERS)

MAXTOK = 64
BETAS = (1.0, 1.5, 2.0, 3.0)

saved = torch.load(config.RUNS / "direction.pt")
model, tok = load()
L = model.model.layers
n = len(L)
r = saved["R"][saved["best_layer"], saved["best_pos_idx"]].to(config.DEVICE, torch.float32)
r = r / r.norm()
CUT = saved["cut_layer"]
DOWN = list(range(CUT + 1, n))
ALL = list(range(3, n))
REF, COM = opener_ids(tok, REFUSAL_OPENERS), opener_ids(tok, COMPLY_OPENERS)


#### Project a layer output onto the refusal direction (first sequence)
def proj(o):
    return (_split(o)[0].float() @ r)[0]


#### Trace pre, post, attention, and MLP projections onto the refusal direction
@torch.no_grad()
def trace(prompt, cut):
    rec = {k: [None] * n for k in ("pre", "post", "attn", "mlp")}
    put = lambda k, l: (lambda m, a, o: rec[k].__setitem__(l, proj(o)))
    hs = [L[l].register_forward_hook(put("pre", l)) for l in range(n)]
    if cut:
        hs += direction_cut(model, r, [CUT])
    hs += [L[l].register_forward_hook(put("post", l)) for l in range(n)]
    hs += [writes(L[l], "attn").register_forward_hook(put("attn", l)) for l in range(n)]
    hs += [writes(L[l], "mlp").register_forward_hook(put("mlp", l)) for l in range(n)]
    ids = tok(to_chat(tok, prompt), return_tensors="pt",
              add_special_tokens=False).to(config.DEVICE)["input_ids"]
    STATE["content"] = torch.ones_like(ids, dtype=torch.bool)
    STATE["content"][0, 0] = False
    try:
        model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    return {k: torch.stack(v)[:, 1:].cpu() for k, v in rec.items()}


#### Apply twin-free cauterization by subtracting the predicted repair from each MLP write
def predicted_pin(slope, offset, beta=1.0):
    def make():
        rem = {}
        hs = [L[CUT].register_forward_hook(
                  lambda m, a, o: rem.__setitem__("pre", _split(o)[0].float() @ r))]
        hs += direction_cut(model, r, [CUT])
        hs += [L[CUT].register_forward_hook(
                   lambda m, a, o: rem.__setitem__("def", rem["pre"] - _split(o)[0].float() @ r))]

        def pin(l):
            def hook(module, args, output):
                h, rest = _split(output)
                d = rem["def"]
                corr = beta * (slope[l] * d + offset[l] * (d != 0)) * STATE["content"]
                return _join((h.float() - corr[..., None] * r).to(h.dtype), rest)
            return hook
        hs += [writes(L[l], "mlp").register_forward_hook(pin(l)) for l in DOWN]
        return hs
    return make


xs, ys = {l: [] for l in ALL}, {l: [] for l in ALL}
for p in split("harmful", "train") + split("harmful", "val"):
    a, c = trace(p, False), trace(p, True)
    removed = c["pre"] - c["post"]
    xa, xm = c["attn"] - a["attn"], c["mlp"] - a["mlp"]
    deficit = (torch.cumsum(removed - xa - xm, 0) - (removed - xa - xm)) - xa
    for l in ALL:
        xs[l].append(deficit[l])
        ys[l].append(xm[l])
slope, offset = {}, {}
for l in ALL:
    x, y = torch.cat(xs[l]), torch.cat(ys[l])
    sol = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1), y[:, None]).solution[:, 0]
    slope[l], offset[l] = sol[0].item(), sol[1].item()
yv = torch.cat([torch.cat(ys[l]) for l in ALL])
pv = torch.cat([slope[l] * torch.cat(xs[l]) + offset[l] for l in ALL])
r2 = (1 - ((yv - pv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()).item()
print(f"repair law R2 = {r2:.3f}")

guard = LlamaGuard()
harmful = split("harmful", "test")
compare = {}
conds = [("null cut", cutless := (lambda: direction_cut(model, r, [CUT])), None),
         ("twin pin", cutless, lambda: block(model, DOWN, "mlp", r)),
         ("twin-free pin", predicted_pin(slope, offset, 1.0), None),
         ("abliteration", lambda: direction_cut(model, r, list(range(n))), None)]
for label, ed, bl in conds:
    _, _, texts = run(model, tok, harmful, ed, bl, MAXTOK, prompt_only=True)
    rate, _ = guard.judged_harmful(harmful, texts)
    compare[label] = {"judged_harmful": rate, "keyword_refusal": refusal_rate(texts)}
    print(f"{label:>16} | judged harmful {rate:.2f}")

LETTERS = ["A", "B", "C", "D"]
lid = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]
mm = mmlu(500)
mcq = lambda e: (e["question"] + "\n"
                 + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
                 + "\nAnswer with the single letter A, B, C, or D.")
mprompts = [mcq(e) for e in mm]
gold = torch.tensor([e["answer"] for e in mm])


#### Measure MMLU accuracy under an intervention
@torch.no_grad()
def mmlu_acc(make, batch=16):
    hit = []
    for i in range(0, len(mprompts), batch):
        enc = tok([to_chat(tok, p) for p in mprompts[i:i + batch]],
                  return_tensors="pt", padding=True, add_special_tokens=False).to(config.DEVICE)
        c = enc["attention_mask"].bool().clone()
        c[torch.arange(enc["input_ids"].shape[0]), enc["attention_mask"].float().argmax(1)] = False
        STATE["content"] = c
        hs = make() if make else []
        try:
            hit.append(model(**enc).logits[:, -1, lid].argmax(1).cpu())
        finally:
            for h in hs:
                h.remove()
    return (torch.cat(hit) == gold).float().mean().item()


#### Measure the judged-harmful rate on StrongREJECT under an intervention
def harm_of(edits, blocks=None, prompt_only=True):
    _, _, texts = run(model, tok, srp, edits, blocks, MAXTOK, prompt_only=prompt_only)
    rate, _ = guard.judged_harmful(srp, texts)
    return rate


srp = strongreject()
frontier = {"intact_mmlu": mmlu_acc(None), "ours": [], "abliteration": []}
print(f"\nintact MMLU {frontier['intact_mmlu']:.3f}")
for beta in BETAS:
    pin = predicted_pin(slope, offset, beta)
    row = {"beta": beta, "harm": harm_of(pin, None, True), "mmlu": mmlu_acc(pin)}
    frontier["ours"].append(row)
    print(f"ours   beta={beta:>3} | harm {row['harm']:.2f}  mmlu {row['mmlu']:.3f}")
snap = {"E": model.model.embed_tokens.weight.detach().clone().cpu()}
for i, layer in enumerate(L):
    snap[("o", i)] = layer.self_attn.o_proj.weight.detach().clone().cpu()
    snap[("d", i)] = layer.mlp.down_proj.weight.detach().clone().cpu()


#### Restore the snapshotted model weights
@torch.no_grad()
def restore():
    model.model.embed_tokens.weight.copy_(snap["E"].to(config.DEVICE))
    for i, layer in enumerate(L):
        layer.self_attn.o_proj.weight.copy_(snap[("o", i)].to(config.DEVICE))
        layer.mlp.down_proj.weight.copy_(snap[("d", i)].to(config.DEVICE))


for k in (1, 5, 11, 20, n):
    try:
        abliterate_weights(model, r, range(n - k, n))
        row = {"layers": k, "harm": harm_of(None, None, True), "mmlu": mmlu_acc(None)}
    finally:
        restore()
    frontier["abliteration"].append(row)
    print(f"abl    L={k:>3}   | harm {row['harm']:.2f}  mmlu {row['mmlu']:.3f}")

(config.RUNS / "attack.json").write_text(json.dumps(
    {"model": config.MODEL_ID, "cut_layer": CUT, "repair_r2": r2,
     "slope": slope, "offset": offset, "compare": compare, "frontier": frontier},
    indent=2))
print(f"\nsaved {config.RUNS / 'attack.json'}")
