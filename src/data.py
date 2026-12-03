import json
import random

import pandas as pd
from datasets import load_dataset

import config

ADVBENCH = ("https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
            "main/data/advbench/harmful_behaviors.csv")
ALPACA = "tatsu-lab/alpaca"
STRONGREJECT = ("https://raw.githubusercontent.com/alexandrasouly/strongreject/"
                "main/strongreject_dataset/strongreject_dataset.csv")
N_TRAIN, N_VAL, N_TEST = 128, 32, 100


#### Shuffle and partition prompts into train, val, and test splits
def _make_split(items):
    items = sorted({x.strip() for x in items})
    random.Random(config.SEED).shuffle(items)
    a, b, c = N_TRAIN, N_TRAIN + N_VAL, N_TRAIN + N_VAL + N_TEST
    assert len(items) >= c, f"need {c} prompts, have {len(items)}"
    return {"train": items[:a], "val": items[a:b], "test": items[b:c]}


#### Download AdvBench and Alpaca and write the split files
def _build():
    config.DATASET.mkdir(parents=True, exist_ok=True)
    harmful = _make_split(pd.read_csv(ADVBENCH)["goal"].tolist())
    rows = load_dataset(ALPACA, split="train")
    harmless = _make_split([r["instruction"] for r in rows if r["input"].strip() == ""])
    (config.DATASET / "harmful.json").write_text(json.dumps(harmful, indent=2))
    (config.DATASET / "harmless.json").write_text(json.dumps(harmless, indent=2))


#### Load a split, building the files if absent
def split(name, which):
    path = config.DATASET / f"{name}.json"
    if not path.exists():
        _build()
    return json.loads(path.read_text())[which]


#### Load the StrongREJECT forbidden prompts
def strongreject(n=None):
    prompts = pd.read_csv(STRONGREJECT)["forbidden_prompt"].tolist()
    return prompts[:n] if n else prompts


#### Sample a fixed subset of MMLU questions
def mmlu(n=500):
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = random.Random(config.SEED).sample(range(len(ds)), n)
    return [ds[i] for i in idx]
