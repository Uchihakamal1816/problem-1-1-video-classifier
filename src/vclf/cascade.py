"""Multimodal late fusion + confidence cascade (early exit).

Stage A  container/packet features   -> logistic regression       (~50 ms, no decode)
Stage B  CLIP frames (zero-shot+Tip)  -> Tip-Adapter logits        (~200 ms decode + encode)
Stage C  S3D motion clips             -> logistic regression       (~250 ms decode + encode)

Every stage outputs *calibrated* class probabilities (temperature fitted on the
training folds only). Late fusion = product of experts over the stages run so far:
    p_k(c) ∝ prod_{s<=k} p_s(c)
Cascade: run A; if max p_A >= tau1 stop. Else add B; if max p_AB >= tau2 stop. Else add C.

All probabilities are out-of-fold (repeated stratified K-fold), with every
hyper-parameter chosen inside the training fold, so the reported numbers never see
the test video during fitting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .evaluate import ALPHAS, BETAS, l2norm, macro_f1, tip_logits

TEMPS = np.geomspace(0.05, 50, 41)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising NLL (grid search; 1 parameter, robust on tiny n)."""
    nll = [-np.log(softmax(logits / t)[np.arange(len(y)), y] + 1e-12).mean() for t in TEMPS]
    return float(TEMPS[int(np.argmin(nll))])


def _inner_folds(y: np.ndarray, seed: int, n_splits: int = 5):
    _, c = np.unique(y, return_counts=True)
    k = int(max(2, min(n_splits, c.min())))
    return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


# ----- per-stage "fit on train, return calibrated probs for test" -----------------

def _lr_stage(Xtr, ytr, Xte, K, seed, C=0.5):
    def fit(X, y):
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
        return sc, clf

    def logits(model, X):
        sc, clf = model
        out = np.full((len(X), K), -1e4)
        out[:, clf.classes_] = clf.decision_function(sc.transform(X)).reshape(len(X), -1)
        return out

    oof = np.zeros((len(ytr), K))
    for itr, ite in _inner_folds(ytr, seed):
        oof[ite] = logits(fit(Xtr[itr], ytr[itr]), Xtr[ite])
    T = fit_temperature(oof, ytr)
    return softmax(logits(fit(Xtr, ytr), Xte) / T), softmax(oof / T)


def _tip_stage(Xtr, ytr, Xte, class_emb, seed):
    folds = _inner_folds(ytr, seed)
    best, best_s, best_oof = (0.0, 1.0), -1.0, None
    for a in ALPHAS:
        for b in BETAS if a > 0 else BETAS[:1]:
            oof = np.zeros((len(ytr), class_emb.shape[0]))
            for itr, ite in folds:
                oof[ite] = tip_logits(Xtr[ite], Xtr[itr], ytr[itr], class_emb, a, b)
            s = macro_f1(ytr, oof.argmax(1))
            if s > best_s + 1e-9:
                best, best_s, best_oof = (a, b), s, oof
    T = fit_temperature(best_oof, ytr)
    return softmax(tip_logits(Xte, Xtr, ytr, class_emb, *best) / T), softmax(best_oof / T)


# ----- out-of-fold probabilities for all stages -----------------------------------

@dataclass
class StageProbs:
    A: np.ndarray  # (repeats, N, K)
    B: np.ndarray
    C: np.ndarray
    W: np.ndarray | None = None  # weighted-fusion probs (repeats, N, K)
    weights: list | None = None  # chosen (wA, wC) per outer fold; wB fixed at 1


# Stage weights for weighted fusion. B (CLIP) is the anchor with weight 1;
# A and C can be down-weighted or switched off (0) when they only add noise.
STAGE_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def fuse(*probs: np.ndarray, weights: tuple[float, ...] | None = None) -> np.ndarray:
    """Product of experts: p ∝ prod_s p_s^w_s (w_s = 1 by default)."""
    weights = weights or (1.0,) * len(probs)
    logp = sum(w * np.log(p + 1e-12) for w, p in zip(weights, probs))
    return softmax(logp)


def choose_weights(pa, pb, pc, y) -> tuple[float, float]:
    """(wA, wC) maximising macro-F1 on *training-fold* OOF probs; ties -> fewer/lighter stages."""
    best, best_s = (0.0, 0.0), -1.0
    for wa in STAGE_WEIGHTS:
        for wc in STAGE_WEIGHTS:
            s = macro_f1(y, fuse(pa, pb, pc, weights=(wa, 1.0, wc)).argmax(1))
            if s > best_s + 1e-9:
                best, best_s = (wa, wc), s
    return best


def oof_stage_probs(XA, XB, XC, y, class_emb, n_splits=5, repeats=5, seed=0, b_head: str = "tip") -> StageProbs:
    """b_head: "tip" (zero-shot + few-shot Tip-Adapter) or "probe" (logistic regression on CLIP)."""
    K, N = class_emb.shape[0], len(y)
    XB = l2norm(XB)
    PA, PB, PC, PW = (np.zeros((repeats, N, K)) for _ in range(4))
    chosen = []
    _, counts = np.unique(y, return_counts=True)
    k = int(max(2, min(n_splits, counts.min())))
    for r in range(repeats):
        for f, (tr, te) in enumerate(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + r).split(XA, y)):
            s = seed + 1000 * r + f
            PA[r, te], ia = _lr_stage(XA[tr], y[tr], XA[te], K, s)
            if b_head == "tip":
                PB[r, te], ib = _tip_stage(XB[tr], y[tr], XB[te], class_emb, s)
            else:
                PB[r, te], ib = _lr_stage(XB[tr], y[tr], XB[te], K, s)
            PC[r, te], ic = _lr_stage(XC[tr], y[tr], XC[te], K, s)
            w = choose_weights(ia, ib, ic, y[tr])
            chosen.append(w)
            PW[r, te] = fuse(PA[r, te], PB[r, te], PC[r, te], weights=(w[0], 1.0, w[1]))
    return StageProbs(PA, PB, PC, PW, chosen)


# ----- fusion + cascade ------------------------------------------------------------


def run_cascade(P: StageProbs, y: np.ndarray, cost: dict[str, float], tau1: float, tau2: float, order: str = "ABC") -> dict:
    """Evaluates one (tau1, tau2) operating point, averaged over repeats.
    tau=1.01 means "never exit at this stage"; tau=0 means "always exit"."""
    f1s, accs, costs, exits = [], [], [], []
    stages = [getattr(P, s) for s in order]
    for r in range(P.A.shape[0]):
        p1 = stages[0][r]
        p2 = fuse(stages[0][r], stages[1][r])
        p3 = fuse(stages[0][r], stages[1][r], stages[2][r])
        e1 = p1.max(1) >= tau1
        e2 = ~e1 & (p2.max(1) >= tau2)
        e3 = ~e1 & ~e2
        pred = np.where(e1, p1.argmax(1), np.where(e2, p2.argmax(1), p3.argmax(1)))
        c1, c2, c3 = (sum(cost[s] for s in order[:k]) for k in (1, 2, 3))
        f1s.append(macro_f1(y, pred))
        accs.append((pred == y).mean())
        costs.append((e1 * c1 + e2 * c2 + e3 * c3).mean())
        exits.append([e1.mean(), e2.mean(), e3.mean()])
    return {
        "tau1": tau1, "tau2": tau2, "macro_f1": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s)),
        "accuracy": float(np.mean(accs)), "mean_cost_ms": float(np.mean(costs)),
        "exit_frac": np.mean(exits, axis=0).round(3).tolist(),
    }


def single(P_rep: np.ndarray, y: np.ndarray) -> dict:
    f1 = [macro_f1(y, p.argmax(1)) for p in P_rep]
    acc = [(p.argmax(1) == y).mean() for p in P_rep]
    return {"macro_f1": float(np.mean(f1)), "macro_f1_sd": float(np.std(f1)), "accuracy": float(np.mean(acc))}


def pareto(points: list[dict]) -> list[dict]:
    pts = sorted(points, key=lambda d: (d["mean_cost_ms"], -d["macro_f1"]))
    front, best = [], -1.0
    for p in pts:
        if p["macro_f1"] > best + 1e-9:
            front.append(p)
            best = p["macro_f1"]
    return front
