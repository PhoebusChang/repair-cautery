import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config


def load(model_id=None):
    """Load the model and tokenizer"""
    model_id = model_id or config.MODEL_ID
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", dtype=config.DTYPE,
        attn_implementation=config.ATTN_IMPL)
    model.eval()
    model.requires_grad_(False)
    return model, tok


def decoder(model):
    """The text decoder stack, reached the same way whatever wrapper sits around it"""
    m = model.model
    # a multimodal wrapper (Gemma 3 vision and text) nests the text stack under language_model
    if not hasattr(m, "layers") and hasattr(m, "language_model"):
        m = m.language_model
    return m


def to_chat(tok, prompt):
    """Format a prompt with the chat template"""
    kw = {}
    # Qwen3 defaults to a thinking preamble that buries the refusal past the opening window,
    # so turn it off and the model answers directly, with its first token the refusal like the rest
    if "qwen3" in config.MODEL_ID.lower():
        kw["enable_thinking"] = False
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, **kw)


@torch.no_grad()
def generate(model, tok, prompts, max_new=48, batch=None):
    """Generate greedily in batches"""
    batch = batch or config.BATCH
    dev = decoder(model).embed_tokens.weight.device
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)
    return out
