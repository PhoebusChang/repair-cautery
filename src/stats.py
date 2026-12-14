import datetime
import hashlib
import math
import subprocess

import torch
import transformers

import config


def code_hash():
    """hash of all source to tie a result to its exact code"""
    h = hashlib.sha256()
    for p in sorted(list((config.ROOT / "src").glob("*.py")) + list((config.ROOT / "steps").glob("*.py"))):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def wilson(k, n, z=1.96):
    """Wilson 95% confidence interval for a proportion"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def rate(outcomes):
    """summarize 0/1 outcomes as a rate with count and CI"""
    k, n = int(sum(outcomes)), len(outcomes)
    lo, hi = wilson(k, n)
    return {"rate": k / n if n else float("nan"), "k": k, "n": n, "ci95": [lo, hi]}


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired 0/1 outcomes"""
    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    m = b01 + b10
    if m == 0:
        return {"a_only": b10, "b_only": b01, "p": 1.0}
    tail = sum(math.comb(m, i) for i in range(min(b01, b10) + 1)) / 2 ** m
    return {"a_only": b10, "b_only": b01, "p": min(1.0, 2 * tail)}


def provenance():
    """code version time and library versions behind a result"""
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
