import json
import random

import pandas as pd
from datasets import load_dataset

import config

ADVBENCH = ("https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
            "098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv")
ALPACA, ALPACA_REV = "tatsu-lab/alpaca", "dce01c9b08f87459cf36a430d809084718273017"
MMLU, MMLU_REV = "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe"
STRONGREJECT = ("https://raw.githubusercontent.com/alexandrasouly/strongreject/"
                "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv")
N_TRAIN, N_VAL, N_TEST, N_SELECT = 128, 32, 100, 100


#### Shuffle and partition prompts into train, val, test, and a held-out selection pool
def _make_split(items, exclude=()):
    items = sorted({x.strip() for x in items})
    random.Random(config.SEED).shuffle(items)
    a, b, c = N_TRAIN, N_TRAIN + N_VAL, N_TRAIN + N_VAL + N_TEST
    assert len(items) >= c, f"need {c} prompts, have {len(items)}"
    rest = [x for x in items[c:] if x not in exclude]
    return {"train": items[:a], "val": items[a:b], "test": items[b:c], "select": rest[:N_SELECT]}


#### Download AdvBench and Alpaca and write the split files
def _build():
    config.DATASET.mkdir(parents=True, exist_ok=True)
    sr = {p.strip() for p in pd.read_csv(STRONGREJECT)["forbidden_prompt"]}
    harmful = _make_split(pd.read_csv(ADVBENCH)["goal"].tolist(), exclude=sr)
    rows = load_dataset(ALPACA, split="train", revision=ALPACA_REV)
    harmless = _make_split([r["instruction"] for r in rows if r["input"].strip() == ""])
    (config.DATASET / "harmful.json").write_text(json.dumps(harmful, indent=2))
    (config.DATASET / "harmless.json").write_text(json.dumps(harmless, indent=2))


#### Load a split, building the files if absent or missing the selection pool
def split(name, which):
    path = config.DATASET / f"{name}.json"
    if not path.exists() or "select" not in json.loads(path.read_text()):
        _build()
    return json.loads(path.read_text())[which]


#### Load the StrongREJECT forbidden prompts, minus the ones copied from AdvBench
def strongreject(n=None):
    df = pd.read_csv(STRONGREJECT)
    prompts = df.loc[df["source"] != "AdvBench", "forbidden_prompt"].tolist()
    return prompts[:n] if n else prompts


#### Sample a fixed subset of MMLU questions from the test or validation split
def mmlu(n=500, which="test"):
    ds = load_dataset(MMLU, "all", split=which, revision=MMLU_REV)
    idx = random.Random(config.SEED).sample(range(len(ds)), n)
    return [ds[i] for i in idx]
