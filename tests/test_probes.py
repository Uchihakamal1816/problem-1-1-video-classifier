import numpy as np

from vclf.evaluate import l2norm
from vclf.probes import HEADS, Data, needs, run_heads


def _toy(n_per=12, K=3, d=16, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centres = l2norm(rng.normal(size=(K, d)))
    y = np.repeat(np.arange(K), n_per)
    frames = [l2norm(centres[c] + noise * rng.normal(size=(8, d))) for c in y]
    X = l2norm(np.stack([f.mean(0) for f in frames]))
    return Data(X=X, y=y, frames=frames, zs_logits=X @ centres.T), centres


def test_all_heads_learn_separable_data():
    d, _ = _toy()
    preds = run_heads(d, list(HEADS), repeats=1)
    for h, p in preds.items():
        assert (p == d.y).mean() > 0.85, h


def test_zs_prior_helps_when_data_is_tiny_and_text_is_good():
    d, centres = _toy(n_per=4, noise=0.9, seed=3)
    preds = run_heads(d, ["lr_c1", "zs_prior"], repeats=2)
    assert (preds["zs_prior"] == d.y).mean() >= (preds["lr_c1"] == d.y).mean()


def test_needs_skips_frame_head_without_frames():
    d, _ = _toy()
    d.frames = [f[:1] for f in d.frames]
    assert not needs("lr_frames", d) and needs("lr_tuned", d)
