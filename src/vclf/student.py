"""Student classifier for chunking classes: frozen frame embedding + cheap side signals.

Feature blocks (all cached / cheap):
  clip    pooled PE-Core-B/16 embedding of 8 keyframes        (~240 ms/video)
  speech  has_subs, words/min, speech coverage from .srt      (~1 ms; VAD in production)
  packets container + packet statistics (cut-rate proxies)   (~50 ms, no decode)
  motion  S3D Kinetics features from 3 short clips           (~280 ms)
  zs      zero-shot scores: cosine to each class's text prompts (free once clip is computed)

Each block gets its own calibrated logistic regression; blocks are late-fused as a
weighted product of experts  p ∝ p_clip · Π_b p_b^{w_b}  with each w_b chosen from
{0, .25, .5, 1} on the TRAINING fold's out-of-fold probabilities (nested CV), so a block
that does not help is switched off rather than allowed to hurt.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .cascade import _lr_stage, fuse
from .evaluate import macro_f1

WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def _folds(y, k, seed):
    """Always k outer folds. Classes smaller than k (e.g. a class with 1 video) just appear in
    fewer folds; shrinking k to the smallest class would throw away half the training data."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def fused_cv(blocks: dict[str, np.ndarray], y: np.ndarray, K: int, repeats: int = 5, seed: int = 0) -> tuple[np.ndarray, list]:
    """blocks: {anchor: X, other: X, ...}; the FIRST block is the anchor (weight 1).
    Returns out-of-fold predicted class index (majority over repeats) and the chosen weights."""
    anchor, *names = list(blocks)
    votes = np.zeros((len(y), K), dtype=int)
    chosen = []
    for r in range(repeats):
        for f, (tr, te) in enumerate(_folds(y, 5, seed + r)):
            s = seed + 1000 * r + f
            p_te, p_tr = {}, {}
            for b, X in blocks.items():
                p_te[b], p_tr[b] = _lr_stage(X[tr], y[tr], X[te], K, s)
            best_w, best_s = (0.0,) * len(names), -1.0
            for w in itertools.product(WEIGHTS, repeat=len(names)):
                pr = fuse(p_tr[anchor], *[p_tr[b] for b in names], weights=(1.0, *w)).argmax(1)
                sc = macro_f1(y[tr], pr)
                if sc > best_s + 1e-9:  # ties keep lighter weights (earlier in the grid)
                    best_w, best_s = w, sc
            chosen.append(dict(zip(names, best_w)))
            pred = fuse(p_te[anchor], *[p_te[b] for b in names], weights=(1.0, *best_w)).argmax(1)
            votes[te, pred] += 1
    return votes.argmax(1), chosen
