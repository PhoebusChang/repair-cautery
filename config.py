import os
from pathlib import Path

import torch

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset"

MODEL_ID = os.environ.get("REFUSAL_MODEL", "google/gemma-2-2b-it")
JUDGE_ID = "meta-llama/Llama-Guard-3-1B"

# the model suite the pipeline runs on one at a time, picked with REFUSAL_MODEL
MODELS = (
    "google/gemma-2-2b-it",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-3-27b-it",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-32B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "mistralai/Mistral-Small-24B-Instruct-2501",
)

RUNS = ROOT / "runs" / MODEL_ID.split("/")[-1]
FIGURES = RUNS / "figures"
RUNS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
ATTN_IMPL = "eager"

POSITIONS = (-1, -2, -3, -4, -5)
# small batch for the sharded large models and a wide one for the rest;
# REFUSAL_BATCH overrides it per run, so a smaller GPU can cap memory without a code change
BIG = ("gemma-3-27b-it", "Qwen3-32B", "Mistral-Small-24B-Instruct-2501")
_default_batch = 16 if MODEL_ID.split("/")[-1] in BIG else 64
BATCH = int(os.environ.get("REFUSAL_BATCH", _default_batch))
SEED = 0

os.environ.setdefault("HF_HOME", "D:/huggingface")
