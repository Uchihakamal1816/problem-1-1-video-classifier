import numpy as np

from vclf.student import _folds, fused_cv


def test_folds_stay_at_k_with_a_singleton_class():
    y = np.array([0] * 20 + [1] * 20 + [2])
    folds = _folds(y, 5, 0)
    assert len(folds) == 5
    assert all(len(tr) >= 30 for tr, _ in folds)


def test_fused_cv_switches_off_noise_block():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 15)
    good = np.eye(3)[y] * 3 + rng.normal(size=(45, 3))
    noise = rng.normal(size=(45, 5))
    pred, chosen = fused_cv({"clip": good, "noise": noise}, y, 3, repeats=1)
    assert (pred == y).mean() > 0.8
    assert np.mean([c["noise"] for c in chosen]) <= 0.5
