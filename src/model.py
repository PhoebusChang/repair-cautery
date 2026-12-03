import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config


#### Load the model and tokenizer
def load(model_id=None):
    model_id = model_id or config.MODEL_ID
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map=config.DEVICE, dtype=config.DTYPE,
        attn_implementation=config.ATTN_IMPL)
    model.eval()
    model.requires_grad_(False)
    return model, tok


#### Format a prompt with the chat template
def to_chat(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)


#### Generate greedily in batches
@torch.no_grad()
def generate(model, tok, prompts, max_new=48, batch=None):
    batch = batch or config.BATCH
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok([to_chat(tok, p) for p in prompts[i:i + batch]],
                  return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)
    return out
