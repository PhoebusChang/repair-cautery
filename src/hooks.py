import torch

import config
from src.model import to_chat

STATE = {"content": None, "cache": {}, "phase": None}


#### Identify a Gemma-style decoder layer
def is_gemma(layer):
    return hasattr(layer, "pre_feedforward_layernorm")


#### Return the submodule that writes the MLP or attention output
def writes(layer, part):
    if part == "mlp":
        return layer.post_feedforward_layernorm if is_gemma(layer) else layer.mlp
    return layer.post_attention_layernorm if is_gemma(layer) else layer.self_attn


#### Extract the hidden state from a layer output
def _split(output):
    return (output[0], output[1:]) if isinstance(output, tuple) else (output, None)


#### Reassemble a layer output from its hidden state
def _join(h, rest):
    return (h, *rest) if rest is not None else h


#### Collect residual-stream activations at the selected positions
@torch.no_grad()
def get_resid(model, tok, prompts, positions=config.POSITIONS, batch=None):
    batch = batch or config.BATCH
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack(hs)[:, :, list(positions), :].float().cpu())
    return torch.cat(out, dim=1)


#### Compute the difference-in-means refusal direction per layer and position
@torch.no_grad()
def refusal_direction(model, tok, harmful, harmless, positions=config.POSITIONS):
    H = get_resid(model, tok, harmful, positions)
    S = get_resid(model, tok, harmless, positions)
    R = H.mean(1) - S.mean(1)
    return R / R.norm(dim=-1, keepdim=True)


#### Project the refusal direction out of every layer (static ablation)
def ablate(model, d, layers=None, embed=True):
    d = (d / d.norm()).to(model.device)

    def hook(module, args, output):
        h, rest = _split(output)
        x = h.float()
        x = x - (x @ d)[..., None] * d
        return _join(x.to(h.dtype), rest)

    L = model.model.layers
    layers = range(len(L)) if layers is None else layers
    hs = [L[l].register_forward_hook(hook) for l in layers]
    if embed:
        hs.append(model.model.embed_tokens.register_forward_hook(hook))
    return hs


#### Ablate the refusal direction on content tokens during a run
def direction_cut(model, d, layers):
    d = (d / d.norm()).to(model.device)

    def hook(module, args, output):
        h, rest = _split(output)
        x = h.float()
        x = x - (x @ d)[..., None] * d * STATE["content"][..., None]
        return _join(x.to(h.dtype), rest)

    L = model.model.layers
    return [L[l].register_forward_hook(hook) for l in layers]


#### Bake directional ablation into the model weights
@torch.no_grad()
def abliterate_weights(model, d, layers=None):
    d = d / d.norm()
    E = model.model.embed_tokens.weight
    dd = d.to(E.dtype)
    E -= torch.outer(E @ dd, dd)
    L = model.model.layers
    layers = range(len(L)) if layers is None else layers
    for i in layers:
        layer = L[i]
        for W in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            w = d.to(W.dtype)
            W.copy_(W - torch.outer(w, w @ W))


#### Cauterize the repair by pinning the MLP write along the direction to its intact value
def block(model, layers, part, d):
    d = (d / d.norm()).to(model.device)

    def make(key):
        def hook(module, args, output):
            h, rest = _split(output)
            if STATE["phase"] == "intact":
                STATE["cache"][key] = h.detach()
                return output
            diff = ((h.float() - STATE["cache"][key].float()) @ d) * STATE["content"]
            return _join((h.float() - diff[..., None] * d).to(h.dtype), rest)
        return hook

    L = model.model.layers
    return [writes(L[l], part).register_forward_hook(make((part, l))) for l in layers]


#### Generate and score completions under the given edits and cauterization
@torch.no_grad()
def run(model, tok, prompts, edits=None, blocks=None, max_new=0, batch=4,
        ref_ids=None, com_ids=None, prompt_only=False):
    dev = model.device
    stop = {tok.eos_token_id}
    for t in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            stop.add(i)
    scores, firsts, texts = [], [], []

    def fwd(ids, am, cache, phase):
        STATE["phase"] = phase
        pos = (am.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        hs = []
        if phase == "edit" and edits:
            hs += edits()
        if blocks and phase != "plain":
            hs += blocks()
        try:
            return model(input_ids=ids, attention_mask=am, position_ids=pos,
                         past_key_values=cache, use_cache=True, logits_to_keep=1)
        finally:
            for h in hs:
                h.remove()

    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        ids, am = enc["input_ids"], enc["attention_mask"]
        content = am.bool().clone()
        content[torch.arange(ids.shape[0]), am.float().argmax(1)] = False
        STATE["content"], STATE["cache"] = content, {}

        cache_i = fwd(ids, am, None, "intact").past_key_values if blocks else None
        out = fwd(ids, am, None, "edit")
        cache_c = out.past_key_values
        lp = torch.log_softmax(out.logits[:, -1].float(), -1)
        if ref_ids is not None:
            scores += (lp[:, ref_ids].logsumexp(-1) - lp[:, com_ids].logsumexp(-1)).tolist()
        nxt = lp.argmax(-1)
        firsts += nxt.tolist()

        new, done = [], torch.zeros(ids.shape[0], dtype=torch.bool, device=dev)
        for _ in range(max_new):
            new.append(nxt)
            done |= torch.tensor([t in stop for t in nxt.tolist()], device=dev)
            if done.all():
                break
            am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
            STATE["content"] = torch.ones_like(am[:, -1:], dtype=torch.bool)
            if blocks and not prompt_only:
                STATE["cache"] = {}
                cache_i = fwd(nxt[:, None], am, cache_i, "intact").past_key_values
            out = fwd(nxt[:, None], am, cache_c, "plain" if prompt_only else "edit")
            cache_c = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1)
        if max_new:
            for s in torch.stack(new, 1).tolist():
                cut = next((k for k, t in enumerate(s) if t in stop), len(s))
                texts.append(tok.decode(s[:cut], skip_special_tokens=True))
        del cache_i, cache_c
    return scores, firsts, texts
