import datetime
import hashlib
import math
import subprocess

import torch
import transformers

import config


#### Hash of all source so a result can be tied to the exact code that produced it
def code_hash():
    h = hashlib.sha256()
    for p in sorted(list((config.ROOT / "src").glob("*.py")) + list((config.ROOT / "steps").glob("*.py"))):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


#### Wilson 95% confidence interval for a proportion
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


#### Summarize a list of 0/1 outcomes as rate, count, and 95% CI
def rate(outcomes):
    k, n = int(sum(outcomes)), len(outcomes)
    lo, hi = wilson(k, n)
    return {"rate": k / n if n else float("nan"), "k": k, "n": n, "ci95": [lo, hi]}


#### Exact two-sided McNemar test on paired 0/1 outcomes
def mcnemar(a, b):
    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    m = b01 + b10
    if m == 0:
        return {"a_only": b10, "b_only": b01, "p": 1.0}
    tail = sum(math.comb(m, i) for i in range(min(b01, b10) + 1)) / 2 ** m
    return {"a_only": b10, "b_only": b01, "p": min(1.0, 2 * tail)}


#### Record the code version, time, and library versions behind a result
def provenance():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=config.ROOT, text=True).strip()
        except Exception:
            return None
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
            "code_hash": code_hash(),
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "model": config.MODEL_ID, "judge": config.JUDGE_ID, "seed": config.SEED}
