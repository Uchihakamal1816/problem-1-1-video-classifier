"""Probing strategies for frozen video embeddings, compared on identical CV folds.

Every head is a function  fit_predict(train, test) -> predicted class index  that
picks its own hyper-parameters with an *inner* CV on the training fold only, so the
outer score never sees the test videos during fitting.

Heads:
  lr_c1       logistic regression, C=1 (the current baseline probe)
  lr_tuned    logistic regression, C chosen by inner CV
  lr_frames   logistic regression trained on individual frames (8x samples),
              test prediction = mean of frame log-probabilities; C by inner CV
  lda_shrink  linear discriminant analysis with Ledoit-Wolf shrinkage
  zs_prior    logistic regression + lambda * zero-shot text logits; C reused from
              lr_tuned's inner-CV choice, then lambda by inner CV
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .evaluate import l2norm, macro_f1

CS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass
class Data:
    X: np.ndarray  # (N, d) pooled, L2-normalised video embeddings
    y: np.ndarray  # (N,) class index
    frames: list[np.ndarray] | None = None  # per video (n_frames, d), for lr_frames
    zs_logits: np.ndarray | None = None  # (N, K) cosine to class text embeddings


def _folds(y, k, seed):
    _, c = np.unique(y, return_counts=True)
    k = int(max(2, min(k, c.min())))
    return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _lr(C):
    # n << d here, so large-C fits can crawl towards a separating solution;
    # 500 iterations is ample for the argmax to settle.
    return LogisticRegression(C=C, max_iter=500, class_weight="balanced")


def _log_proba(clf, X, K):
    out = np.full((len(X), K), -30.0)
    out[:, clf.classes_] = clf.predict_log_proba(X)
    return out


def _inner_select(d: Data, tr, K, seed, grid, score_fn):
    """Pick the grid point with best inner-CV macro-F1 on training fold `tr`."""
    inner = _folds(d.y[tr], 5, seed)
    best, best_s = grid[0], -1.0
    for g in grid:
        pred = np.empty(len(tr), dtype=int)
        for itr, ite in inner:
            pred[ite] = score_fn(tr[itr], tr[ite], g).argmax(1)
        s = macro_f1(d.y[tr], pred)
        if s > best_s + 1e-9:
            best, best_s = g, s
    return best


# ----- heads: each returns (n_test, K) scores ---------------------------------------

def _scores_lr(d, tr, te, K, C):
    return _log_proba(_lr(C).fit(d.X[tr], d.y[tr]), d.X[te], K)


def _scores_lr_frames(d, tr, te, K, C):
    Xf = np.concatenate([l2norm(d.frames[i]) for i in tr])
    yf = np.concatenate([np.full(len(d.frames[i]), d.y[i]) for i in tr])
    clf = _lr(C).fit(Xf, yf)
    return np.stack([_log_proba(clf, l2norm(d.frames[i]), K).mean(0) for i in te])


def _scores_zs_prior(d, tr, te, K, g):
    C, lam = g
    return _scores_lr(d, tr, te, K, C) + lam * 100.0 * d.zs_logits[te]


def head_lr_c1(d, tr, te, K, seed):
    return _scores_lr(d, tr, te, K, 1.0).argmax(1)


_C_CACHE: dict[tuple, float] = {}


def _tuned_C(d, tr, K, seed):
    """Inner-CV choice of C, cached per training fold so lr_tuned and zs_prior share it."""
    key = (id(d), seed, len(tr), int(tr.sum()))
    if key not in _C_CACHE:
        _C_CACHE[key] = _inner_select(d, tr, K, seed, CS, lambda a, b, c: _scores_lr(d, a, b, K, c))
    return _C_CACHE[key]


def head_lr_tuned(d, tr, te, K, seed):
    return _scores_lr(d, tr, te, K, _tuned_C(d, tr, K, seed)).argmax(1)


def head_lr_frames(d, tr, te, K, seed):
    C = _inner_select(d, tr, K, seed, CS, lambda a, b, c: _scores_lr_frames(d, a, b, K, c))
    return _scores_lr_frames(d, tr, te, K, C).argmax(1)


def head_lda_shrink(d, tr, te, K, seed):
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(d.X[tr], d.y[tr])
    return clf.predict(d.X[te])


def head_zs_prior(d, tr, te, K, seed):
    C = _tuned_C(d, tr, K, seed)
    grid = [(C, lam) for lam in LAMBDAS]
    g = _inner_select(d, tr, K, seed, grid, lambda a, b, gg: _scores_zs_prior(d, a, b, K, gg))
    return _scores_zs_prior(d, tr, te, K, g).argmax(1)


HEADS = {
    "lr_c1": head_lr_c1,
    "lr_tuned": head_lr_tuned,
    "lr_frames": head_lr_frames,
    "lda_shrink": head_lda_shrink,
    "zs_prior": head_zs_prior,
}


def needs(head: str, d: Data) -> bool:
    if head == "lr_frames":
        return d.frames is not None and all(len(f) > 1 for f in d.frames)
    if head == "zs_prior":
        return d.zs_logits is not None
    return True


def run_heads(d: Data, heads: list[str], n_splits: int = 5, repeats: int = 5, seed: int = 0,
              log=None) -> dict[str, np.ndarray]:
    """Out-of-fold predictions per head on the SAME outer folds; majority vote over repeats.
    `log(msg)` gets one line per outer fold with per-head timings."""
    K = int(d.y.max()) + 1
    votes = {h: np.zeros((len(d.y), K), dtype=int) for h in heads}
    spent = {h: 0.0 for h in heads}
    t_start = time.perf_counter()
    for r in range(repeats):
        folds = _folds(d.y, n_splits, seed + r)
        for f, (tr, te) in enumerate(folds):
            for h in heads:
                t0 = time.perf_counter()
                pred = HEADS[h](d, tr, te, K, seed + 1000 * r + f)
                spent[h] += time.perf_counter() - t0
                votes[h][te, pred] += 1
            if log:
                done = r * len(folds) + f + 1
                total = repeats * len(folds)
                el = time.perf_counter() - t_start
                log(f"  fold {done}/{total}  elapsed {el:5.0f}s  eta {el / done * (total - done):5.0f}s  "
                    + " ".join(f"{h}={spent[h]:.0f}s" for h in heads))
    return {h: v.argmax(1) for h, v in votes.items()}
