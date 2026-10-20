"""Classification heads on top of pooled video embeddings + metrics.

Heads:
  - zero_shot: cosine similarity to prompt-ensembled class text embeddings.
  - probe_cv : logistic regression, out-of-fold predictions from repeated
               stratified K-fold (no train split exists in the sample).
Metrics: accuracy, macro-F1, bootstrap 95% CIs over videos.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12, None)


def pool_frames(frame_emb: np.ndarray) -> np.ndarray:
    """(n_frames, d) -> (d,): mean of normalised frame embeddings, renormalised."""
    return l2norm(l2norm(frame_emb).mean(axis=0))


def zero_shot(video_emb: np.ndarray, class_emb: np.ndarray) -> np.ndarray:
    """video_emb (N, d), class_emb (C, d) -> predicted class index (N,)."""
    return (l2norm(video_emb) @ l2norm(class_emb).T).argmax(axis=1)


def probe_cv(X: np.ndarray, y: np.ndarray, n_splits: int = 5, repeats: int = 5, C: float = 1.0, seed: int = 0) -> np.ndarray:
    """Out-of-fold predictions, majority vote across repeats.

    Returns (N,) predicted labels. n_splits is capped by the smallest class size.
    """
    X = l2norm(X)
    k = cv_folds(y, n_splits)
    classes = np.unique(y)
    votes = np.zeros((len(y), len(classes)), dtype=int)
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(X, y):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            votes[te, np.searchsorted(classes, pred)] += 1
    return classes[votes.argmax(axis=1)]


def cv_folds(y: np.ndarray, n_splits: int = 5) -> int:
    """Number of folds probe_cv actually uses: capped by the smallest class size."""
    _, counts = np.unique(y, return_counts=True)
    return int(max(2, min(n_splits, counts.min())))


def probe_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, C: float = 1.0) -> np.ndarray:
    """Train the probe on one set of videos and predict another (the held-out protocol).
    Same model as probe_cv: L2-normalised embeddings, balanced logistic regression."""
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    clf.fit(l2norm(X_train), y_train)
    return clf.predict(l2norm(X_test))


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    vals = [metric(y_true[s], y_pred[s]) for s in (rng.choice(idx, len(idx)) for _ in range(n))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric, n: int = 2000, seed: int = 0) -> dict:
    """metric(b) - metric(a) on the same resampled videos. Pairing removes the
    between-video variance that makes independent CIs overlap on small test sets."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        d.append(metric(y_true[s], pred_b[s]) - metric(y_true[s], pred_a[s]))
    d = np.array(d)
    return {"mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])], "p_b_better": float((d > 0).mean())}


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def report(y_true: np.ndarray, y_pred: np.ndarray, labels: list) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1 = macro_f1(y_true, y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float(acc),
        "accuracy_ci95": bootstrap_ci(y_true, y_pred, accuracy_score),
        "macro_f1": float(f1),
        "macro_f1_ci95": bootstrap_ci(y_true, y_pred, macro_f1),
        "per_class_f1": dict(zip(map(str, labels), f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).round(3).tolist())),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(map(str, labels)),
    }
