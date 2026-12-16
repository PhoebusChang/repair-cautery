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
    "google/gemma-2-9b-it",
    "google/gemma-2-27b-it",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
)

RUNS = ROOT / "runs" / MODEL_ID.split("/")[-1]
FIGURES = RUNS / "figures"
RUNS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
ATTN_IMPL = "eager"

POSITIONS = (-1, -2, -3, -4, -5)
# small batch for the sharded large models and a wide one for the rest
BIG = ("gemma-2-27b-it", "Qwen2.5-32B-Instruct", "Llama-3.3-70B-Instruct")
BATCH = 16 if MODEL_ID.split("/")[-1] in BIG else 64
SEED = 0

os.environ.setdefault("HF_HOME", "D:/huggingface")
