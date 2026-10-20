"""Prompt-engineering loop with a protected test set.

Prompts are edited by hand in the class config; `evaluate_prompts` scores them on the
DEV split only. The TEST split is scored only when explicitly requested (final run), and
every run (dev or test) is appended to a log with a hash of the prompts, so the number of
attempts made before the final test is on record.
"""
from __future__ import annotations

import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .evaluate import macro_f1


def _class_prompts(v):
    if isinstance(v, dict) and v.get("subtypes"):
        return v["subtypes"]
    return v["prompts"] if isinstance(v, dict) else v


def prompts_hash(classes: dict) -> str:
    blob = json.dumps({c: _class_prompts(v) for c, v in classes.items()}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def score(y: np.ndarray, pred: np.ndarray, names: list[str]) -> dict:
    per = {}
    for i, c in enumerate(names):
        m = y == i
        if m.any():
            per[c] = f"{int((pred[m] == i).sum())}/{int(m.sum())}"
    conf = collections.Counter((names[a], names[b]) for a, b in zip(y, pred) if a != b)
    return {
        "n": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 3),
        "macro_f1": round(float(macro_f1(y, pred)), 3),
        "per_class_correct": per,
        "top_confusions": [f"{n}x {a} -> {b}" for (a, b), n in conf.most_common(6)],
    }


def append_log(log_path: Path, entry: dict) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")
    with log_path.open() as f:
        return sum(1 for _ in f)


def test_already_run(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    with log_path.open() as f:
        return any(json.loads(line).get("split") == "test" for line in f)
