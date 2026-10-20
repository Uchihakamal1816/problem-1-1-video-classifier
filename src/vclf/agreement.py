"""Label-quality metrics across annotators, and a consensus label set for training.

With no ground truth, how much independent annotators agree is the best available estimate
of how well-defined the classes are, and an upper bound on the accuracy any classifier can
honestly claim. We report raw agreement and Cohen's kappa (agreement corrected for chance).

Consensus priority: human-validated label > label where teacher and Claude agree >
Claude's label (marked low-confidence).
"""
from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def read_labels(path: str | Path, col: str = "label") -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open() as f:
        return {r["video_id"]: r[col].strip() for r in csv.DictReader(f) if r.get(col, "").strip()}


def pairwise(sources: dict[str, dict[str, str]]) -> list[dict]:
    rows = []
    for (a, la), (b, lb) in itertools.combinations(sources.items(), 2):
        common = sorted(set(la) & set(lb))
        if len(common) < 2:
            continue
        ya, yb = [la[v] for v in common], [lb[v] for v in common]
        rows.append({
            "pair": f"{a} vs {b}", "n": len(common),
            "agreement": round(float(np.mean([x == y for x, y in zip(ya, yb)])), 3),
            "cohen_kappa": round(float(cohen_kappa_score(ya, yb)), 3),
        })
    return rows


def disagreement_matrix(la: dict[str, str], lb: dict[str, str], classes: list[str]) -> np.ndarray:
    common = sorted(set(la) & set(lb))
    return confusion_matrix([la[v] for v in common], [lb[v] for v in common], labels=classes)


def consensus(claude: dict[str, str], teacher: dict[str, str], human: dict[str, str]) -> list[dict]:
    out = []
    for v in sorted(claude):
        if v in human:
            out.append({"video_id": v, "label": human[v], "source": "human"})
        elif teacher.get(v) == claude[v]:
            out.append({"video_id": v, "label": claude[v], "source": "teacher+claude"})
        else:
            out.append({"video_id": v, "label": claude[v], "source": "claude_only"})
    return out
