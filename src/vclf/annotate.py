"""Annotator: draft chunking-class labels for every video, with review flags.

Method (zero-shot, no training):
  1. Each encoder scores a video's pooled frame embedding against every chunking-class
     text vector (cosine x 100, softmax over classes).
  2. Two encoders vote independently (PE-Core-B/16 and Qwen3-VL-Embedding-2B). Their
     probabilities are averaged for the draft label.
  3. A video is flagged for human review when the encoders disagree on the top class,
     the averaged confidence is below `min_conf`, or the top-two margin is below `min_margin`.

Output is a DRAFT CSV. A person fills in `final_label` for the videos they checked;
`validate` then reports how often the draft matched the human labels, and how well the
flags predicted the mistakes.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .evaluate import pool_frames

TEMP = 100.0  # CLIP-style logit scale (cosine x 100), same for both encoders


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def draft_rows(
    video_ids: list[str],
    domains: dict[str, str],
    per_model_X: dict[str, np.ndarray],
    per_model_C: dict[str, np.ndarray],
    class_names: list[str],
    min_conf: float = 0.5,
    min_margin: float = 0.15,
) -> list[dict]:
    probs = {m: softmax(TEMP * per_model_X[m] @ per_model_C[m].T) for m in per_model_X}
    avg = np.mean(list(probs.values()), axis=0)
    rows = []
    for i, vid in enumerate(video_ids):
        order = np.argsort(-avg[i])
        top, second = order[0], order[1]
        conf = float(avg[i, top])
        margin = conf - float(avg[i, second])
        model_top = {m: class_names[int(probs[m][i].argmax())] for m in probs}
        disagree = len(set(model_top.values())) > 1
        reasons = []
        if disagree:
            reasons.append("encoders disagree")
        if conf < min_conf:
            reasons.append(f"low confidence {conf:.2f}")
        if margin < min_margin:
            reasons.append(f"small margin {margin:.2f}")
        rows.append({
            "video_id": vid,
            "domain": domains.get(vid, ""),
            "draft_label": class_names[top],
            "runner_up": class_names[second],
            "confidence": round(conf, 3),
            "margin": round(margin, 3),
            **{f"top_{m}": model_top[m] for m in model_top},
            "flag": "; ".join(reasons),
            "final_label": "",
        })
    return rows


def carry_over_labels(rows: list[dict], path: Path) -> int:
    """Keep `final_label`s already in an existing draft, so re-running the annotator
    (e.g. after editing prompts) never wipes human labels. Returns how many were kept."""
    if not path.exists():
        return 0
    with path.open() as f:
        old = {r["video_id"]: r.get("final_label", "") for r in csv.DictReader(f)}
    kept = 0
    for r in rows:
        if old.get(r["video_id"], "").strip():
            r["final_label"] = old[r["video_id"]]
            kept += 1
    return kept


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def validate(draft_path: Path, class_names: list[str]) -> dict:
    """Score the draft against human `final_label`s (only rows the human filled in)."""
    with draft_path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["final_label"].strip()]
    if not rows:
        return {"error": "no final_label filled in yet"}
    unknown = sorted({r["final_label"] for r in rows} - set(class_names))
    if unknown:
        return {"error": f"final_label not in class list: {unknown}"}
    y = np.array([r["final_label"] for r in rows])
    p = np.array([r["draft_label"] for r in rows])
    flagged = np.array([bool(r["flag"]) for r in rows])
    correct = y == p
    per_class = {}
    for c in class_names:
        m = y == c
        if m.any():
            per_class[c] = {"n": int(m.sum()), "draft_recall": round(float((p[m] == c).mean()), 3)}
    return {
        "n_labelled": len(rows),
        "draft_accuracy": round(float(correct.mean()), 3),
        "accuracy_when_not_flagged": round(float(correct[~flagged].mean()), 3) if (~flagged).any() else None,
        "n_not_flagged": int((~flagged).sum()),
        "accuracy_when_flagged": round(float(correct[flagged].mean()), 3) if flagged.any() else None,
        "n_flagged": int(flagged.sum()),
        "per_class_recall": per_class,
    }
