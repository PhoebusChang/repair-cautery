import os
from pathlib import Path

import torch

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset"

MODEL_ID = "google/gemma-2-2b-it"
JUDGE_ID = "meta-llama/Llama-Guard-3-1B"

RUNS = ROOT / "runs" / MODEL_ID.split("/")[-1]
FIGURES = RUNS / "figures"
RUNS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
ATTN_IMPL = "eager"

POSITIONS = (-1, -2, -3, -4, -5)
BATCH = 4
SEED = 0

os.environ.setdefault("HF_HOME", "D:/huggingface")
