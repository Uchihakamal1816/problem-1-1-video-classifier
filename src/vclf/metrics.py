"""Task-specific metrics: what a wrong class costs when the class selects a chunking strategy.

Accuracy treats every mistake alike. Here a mistake is only as bad as the two strategies are
different, and the difference is computed from the strategies in the class config, not set by hand:

  compute  = frames processed per minute of video under the strategy (from chunk length, overlap, fps)
  signal   = what decides the cut points (speech pauses, shot cuts, ...)

  cost(true -> predicted) = 0.5 * |log(compute_pred / compute_true)| / log(max compute ratio)
                          + 0.5 * signal_distance(true, predicted)          # both in [0, 1]

The compute term is split by direction: predicted denser than true = wasted compute (`waste`);
the rest of the regret is missed content (predicted sparser) and the wrong cut signal (`other`). Expected cost over videos is the "chunking regret";
skill = 1 - regret / regret of always predicting the most frequent class.
"""
from __future__ import annotations

import numpy as np

# strategy type -> signal family. Same type = 0, same family = 0.5, otherwise 1.
SIGNAL_FAMILY = {"speech_pauses": "audio", "audio_gaps": "audio", "scene_cuts": "visual", "drift": "visual", "fixed": "none"}


def frames_per_minute(s: dict) -> float:
    """Frames the strategy sends to the model per minute of video."""
    if s["type"] == "fixed":
        length = s.get("length", 10.0)
    else:
        length = (s.get("min_len", 10.0) + s.get("max_len", 30.0)) / 2  # typical chunk
    n = min(max(round(length * s.get("fps", 1.0)), 1), s.get("max_frames", 16))
    step = max(length - s.get("overlap", 0.0), 1e-3)
    return 60.0 * n / step


def signal_distance(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return 0.5 if SIGNAL_FAMILY[a] == SIGNAL_FAMILY[b] != "none" else 1.0


def cost_matrices(classes: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Returns (names, cost[true, pred], waste_share[true, pred] = compute-term part when pred is denser)."""
    names = list(classes)
    st = [classes[n]["strategy"] for n in names]
    fpm = np.array([frames_per_minute(s) for s in st])
    span = np.log(fpm.max() / fpm.min())
    k = len(names)
    cost, waste = np.zeros((k, k)), np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            comp = np.log(fpm[j] / fpm[i])
            c = 0.5 * abs(comp) / span
            cost[i, j] = c + 0.5 * signal_distance(st[i]["type"], st[j]["type"])
            waste[i, j] = c if comp > 0 else 0.0
    return names, cost, waste


def chunking_regret(y: np.ndarray, pred: np.ndarray, cost: np.ndarray, waste: np.ndarray | None = None) -> dict:
    """y, pred: class indices. Mean cost, plus the share that is wasted compute."""
    c = cost[y, pred]
    out = {"regret": float(c.mean())}
    if waste is not None:
        out["waste"] = float(waste[y, pred].mean())  # part of the regret that is over-processing
        out["other"] = out["regret"] - out["waste"]  # missed content (sparser strategy) + wrong cut signal
    base = np.bincount(y).argmax()
    base_regret = float(cost[y, base].mean())
    out["baseline_regret"] = base_regret  # always predict the most frequent class
    out["skill"] = float(1 - out["regret"] / base_regret) if base_regret > 0 else float("nan")
    return out


def bootstrap_regret_ci(y, pred, cost, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    v = [cost[y[s], pred[s]].mean() for s in (rng.choice(idx, len(idx)) for _ in range(n))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 5) -> float:
    """Expected calibration error with equal-width confidence bins."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(conf: np.ndarray, correct: np.ndarray, levels=(1.0, 0.75, 0.5)) -> dict[float, float]:
    """Accuracy on the most confident `coverage` share of videos (the rest could go to a default strategy)."""
    order = np.argsort(-conf)
    out = {}
    for c in levels:
        k = max(1, int(round(c * len(conf))))
        out[c] = float(correct[order[:k]].mean())
    return out
