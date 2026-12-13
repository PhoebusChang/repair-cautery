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


#### Compute the unnormalized difference-in-means vector per layer and position
@torch.no_grad()
def refusal_direction(model, tok, harmful, harmless, positions=config.POSITIONS):
    H = get_resid(model, tok, harmful, positions)
    S = get_resid(model, tok, harmless, positions)
    return H.mean(1) - S.mean(1)


#### Project the direction out of the embedding and every attention and MLP write
def ablate(model, d):
    d = (d / d.norm()).to(model.device, torch.float32)

    def hook(module, args, output):
        h, rest = _split(output)
        x = h.float()
        x = x - (x @ d)[..., None] * d
        return _join(x.to(h.dtype), rest)

    L = model.model.layers
    hs = [model.model.embed_tokens.register_forward_hook(hook)]
    for layer in L:
        hs += [writes(layer, "attn").register_forward_hook(hook),
               writes(layer, "mlp").register_forward_hook(hook)]
    return hs


#### Add a vector to the residual stream entering one layer
def add_vector(model, v, layer):
    v = v.to(model.device)

    def hook(module, args, kwargs):
        if args:
            return (args[0] + v.to(args[0].dtype),) + args[1:], kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + v.to(kwargs["hidden_states"].dtype)
        return args, kwargs

    return [model.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)]


#### Remove a fraction of the refusal direction on content tokens during a run
def direction_cut(model, d, layers, frac=1.0):
    d = (d / d.norm()).to(model.device)

    def hook(module, args, output):
        h, rest = _split(output)
        x = h.float()
        x = x - frac * (x @ d)[..., None] * d * STATE["content"][..., None]
        return _join(x.to(h.dtype), rest)

    L = model.model.layers
    return [L[l].register_forward_hook(hook) for l in layers]


#### Return the output projection of a write and the per-dimension norm scale after it
def _out_proj(layer, part):
    W = layer.self_attn.o_proj.weight if part == "attn" else layer.mlp.down_proj.weight
    if not is_gemma(layer):
        return W, None
    norm = writes(layer, part)
    return W, 1.0 + norm.weight.float()


#### Untie lm_head from the input embedding so an embedding edit leaves the logits' readout intact
@torch.no_grad()
def untie_lm_head(model):
    E = model.model.embed_tokens.weight
    if model.lm_head.weight.data_ptr() == E.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(E.detach().clone())
        model.config.tie_word_embeddings = False


#### Bake directional ablation into the weights, accounting for Gemma-2 post-norms
#### oblique=True makes the post-norm output (D.Wx, D=diag(1+w)) orthogonal to d, matching runtime ablation exactly;
#### the old oblique=False projected Wx along D.d, which also perturbs other directions through the post-norm scale.
#### untie=True first detaches lm_head so the embedding edit does not change the unembedding (Gemma-2 ties them).
@torch.no_grad()
def abliterate_weights(model, d, layers=None, oblique=True, untie=True):
    d = (d / d.norm()).float().to(model.device)
    if untie:
        untie_lm_head(model)
    E = model.model.embed_tokens.weight
    dd = d.to(E.dtype)
    E -= torch.outer(E @ dd, dd)
    L = model.model.layers
    layers = range(len(L)) if layers is None else layers
    for i in layers:
        for part in ("attn", "mlp"):
            W, scale = _out_proj(L[i], part)
            Wf = W.float()
            if scale is None:
                Wf = Wf - torch.outer(d, d @ Wf)
            elif oblique:
                left = d / scale                       # D^{-1} d
                right = scale * d                       # D d
                Wf = Wf - torch.outer(left, right @ Wf)
            else:
                u = (scale * d)
                u = u / u.norm()
                Wf = Wf - torch.outer(u, u @ Wf)
            W.copy_(Wf.to(W.dtype))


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


#### Log-odds that the next token is a refusal opener (Arditi et al. refusal score)
def refusal_score(logprobs, ref_ids, eps=1e-8):
    p = logprobs[:, ref_ids].double().exp().sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


#### Generate and score completions under the given edits and cauterization
@torch.no_grad()
def run(model, tok, prompts, edits=None, blocks=None, max_new=0, batch=4,
        ref_ids=None, prompt_only=False):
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
            scores += refusal_score(lp, ref_ids).tolist()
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
