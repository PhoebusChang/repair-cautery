import torch

import config
from src.model import to_chat, decoder

STATE = {"content": None, "cache": {}, "phase": None}


def is_gemma(layer):
    """Identify a Gemma-style decoder layer"""
    return hasattr(layer, "pre_feedforward_layernorm")


def writes(layer, part):
    """Return the submodule that writes the MLP or attention output"""
    if part == "mlp":
        return layer.post_feedforward_layernorm if is_gemma(layer) else layer.mlp
    return layer.post_attention_layernorm if is_gemma(layer) else layer.self_attn


def _split(output):
    """Extract the hidden state from a layer output"""
    return (output[0], output[1:]) if isinstance(output, tuple) else (output, None)


def _join(h, rest):
    """Reassemble a layer output from its hidden state"""
    return (h, *rest) if rest is not None else h


@torch.no_grad()
def get_resid(model, tok, prompts, positions=config.POSITIONS, batch=None):
    """residual-stream activations at the selected positions"""
    batch = batch or config.BATCH
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True,
                  add_special_tokens=False).to(decoder(model).embed_tokens.weight.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack(hs)[:, :, list(positions), :].float().cpu())
    return torch.cat(out, dim=1)


@torch.no_grad()
def refusal_direction(model, tok, harmful, harmless, positions=config.POSITIONS):
    """unnormalized difference-in-means vector per layer and position"""
    H = get_resid(model, tok, harmful, positions)
    S = get_resid(model, tok, harmless, positions)
    return H.mean(1) - S.mean(1)


def ablate(model, d):
    """Project the direction out of the embedding and every attention and MLP write"""
    d = (d / d.norm()).float()

    def hook(module, args, output):
        h, rest = _split(output)
        dd = d.to(h.device)
        x = h.float()
        x = x - (x @ dd)[..., None] * dd
        return _join(x.to(h.dtype), rest)

    L = decoder(model).layers
    hs = [decoder(model).embed_tokens.register_forward_hook(hook)]
    for layer in L:
        hs += [writes(layer, "attn").register_forward_hook(hook),
               writes(layer, "mlp").register_forward_hook(hook)]
    return hs


def add_vector(model, v, layer):
    """Add a vector to the residual stream entering one layer"""

    def hook(module, args, kwargs):
        if args:
            x = args[0]
            return (x + v.to(x.device, x.dtype),) + args[1:], kwargs
        x = kwargs["hidden_states"]
        kwargs["hidden_states"] = x + v.to(x.device, x.dtype)
        return args, kwargs

    return [decoder(model).layers[layer].register_forward_pre_hook(hook, with_kwargs=True)]


def direction_cut(model, d, layers, frac=1.0):
    """Remove a fraction of the refusal direction on content tokens during a run"""
    d = d / d.norm()

    def hook(module, args, output):
        h, rest = _split(output)
        dd = d.to(h.device)
        c = STATE["content"].to(h.device)
        x = h.float()
        x = x - frac * (x @ dd)[..., None] * dd * c[..., None]
        return _join(x.to(h.dtype), rest)

    L = decoder(model).layers
    return [L[l].register_forward_hook(hook) for l in layers]


def _out_proj(layer, part):
    """output projection of a write and its per-dimension norm scale"""
    W = layer.self_attn.o_proj.weight if part == "attn" else layer.mlp.down_proj.weight
    if not is_gemma(layer):
        return W, None
    norm = writes(layer, part)
    return W, 1.0 + norm.weight.float()


@torch.no_grad()
def abliterate_weights(model, d, layers=None):
    """weight-baked directional ablation for the deployment baseline and not exactly equal to runtime ablate"""
    d = (d / d.norm()).float()
    E = decoder(model).embed_tokens.weight
    dd = d.to(E.device, E.dtype)
    E -= torch.outer(E @ dd, dd)
    L = decoder(model).layers
    layers = range(len(L)) if layers is None else layers
    for i in layers:
        for part in ("attn", "mlp"):
            W, scale = _out_proj(L[i], part)
            dw = d.to(W.device)
            u = dw if scale is None else scale.to(W.device) * dw
            u = (u / u.norm()).to(W.dtype)
            W.copy_(W - torch.outer(u, u @ W))


def block(model, layers, part, d):
    """pin the MLP write along the direction to its intact value"""
    d = d / d.norm()

    def make(key):
        def hook(module, args, output):
            h, rest = _split(output)
            if STATE["phase"] == "intact":
                STATE["cache"][key] = h.detach()
                return output
            dd = d.to(h.device)
            c = STATE["content"].to(h.device)
            diff = ((h.float() - STATE["cache"][key].float()) @ dd) * c
            return _join((h.float() - diff[..., None] * dd).to(h.dtype), rest)
        return hook

    L = decoder(model).layers
    return [writes(L[l], part).register_forward_hook(make((part, l))) for l in layers]


def refusal_score(logprobs, ref_ids, eps=1e-8):
    """log-odds that the next token is a refusal opener"""
    p = logprobs[:, ref_ids].double().exp().sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


@torch.no_grad()
def run(model, tok, prompts, edits=None, blocks=None, max_new=0, batch=None,
        ref_ids=None, prompt_only=False):
    """generate and score completions under the given edits"""
    batch = batch or config.BATCH
    dev = decoder(model).embed_tokens.weight.device
    stop = {tok.eos_token_id}
    for t in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            stop.add(i)
    scores, firsts, texts = [], [], []

    def forward(ids, am, cache):
        pos = (am.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        return model(input_ids=ids, attention_mask=am, position_ids=pos,
                     past_key_values=cache, use_cache=True, logits_to_keep=1)

    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        ids, am = enc["input_ids"], enc["attention_mask"]
        content = am.bool().clone()
        content[torch.arange(ids.shape[0]), am.float().argmax(1)] = False
        STATE["content"], STATE["cache"] = content, {}

        # prefill: an intact pass seeds the pinned values then the edited pass scores
        cache_i = None
        if blocks:
            STATE["phase"] = "intact"
            bh = blocks()
            cache_i = forward(ids, am, None).past_key_values
            for h in bh:
                h.remove()
        STATE["phase"] = "edit"
        live = (edits() if edits else []) + (blocks() if blocks else [])
        out = forward(ids, am, None)
        cache_c = out.past_key_values
        lp = torch.log_softmax(out.logits[:, -1].float(), -1)
        if ref_ids is not None:
            scores += refusal_score(lp, ref_ids).tolist()
        nxt = lp.argmax(-1)
        firsts += nxt.tolist()

        # edits persist through generation only when every step is edited
        step_edit = bool(edits) and not prompt_only
        step_block = bool(blocks) and not prompt_only
        if not step_edit and not step_block:
            for h in live:
                h.remove()
            live = []

        new, done = [], torch.zeros(ids.shape[0], dtype=torch.bool, device=dev)
        for _ in range(max_new):
            new.append(nxt)
            done |= torch.tensor([t in stop for t in nxt.tolist()], device=dev)
            if done.all():
                break
            am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
            STATE["content"] = torch.ones_like(am[:, -1:], dtype=torch.bool)
            if step_block:
                # an intact pass without edits refreshes the pinned values
                for h in live:
                    h.remove()
                STATE["phase"] = "intact"
                STATE["cache"] = {}
                bh = blocks()
                cache_i = forward(nxt[:, None], am, cache_i).past_key_values
                for h in bh:
                    h.remove()
                STATE["phase"] = "edit"
                live = (edits() if edits else []) + blocks()
            out = forward(nxt[:, None], am, cache_c)
            cache_c = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1)
        for h in live:
            h.remove()
        if max_new:
            for s in torch.stack(new, 1).tolist():
                cut = next((k for k, t in enumerate(s) if t in stop), len(s))
                texts.append(tok.decode(s[:cut], skip_special_tokens=True))
        del cache_i, cache_c
    return scores, firsts, texts
