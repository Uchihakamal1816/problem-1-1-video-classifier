import numpy as np

from vclf.evaluate import l2norm, pool_frames, probe_cv, report, zero_shot


def test_pool_frames_unit_norm():
    v = pool_frames(np.random.default_rng(0).normal(size=(8, 16)))
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_zero_shot_picks_nearest_class():
    C = np.eye(3)
    X = np.array([[0.9, 0.1, 0], [0, 0.2, 0.8]])
    assert zero_shot(X, C).tolist() == [0, 2]


def test_probe_cv_separable_clusters():
    rng = np.random.default_rng(0)
    centres = l2norm(rng.normal(size=(3, 32)))
    y = np.repeat(np.array(["a", "b", "c"]), 10)
    X = centres[np.repeat(np.arange(3), 10)] + 0.05 * rng.normal(size=(30, 32))
    assert (probe_cv(X, y, repeats=2) == y).mean() > 0.95


def test_probe_cv_handles_small_classes():
    rng = np.random.default_rng(1)
    y = np.array(["a"] * 10 + ["b"] * 2)
    pred = probe_cv(rng.normal(size=(12, 8)), y, repeats=1)
    assert pred.shape == y.shape


def test_report_fields():
    y = np.array(["a", "a", "b", "b"])
    r = report(y, np.array(["a", "b", "b", "b"]), ["a", "b"])
    assert r["accuracy"] == 0.75 and r["n"] == 4
    lo, hi = r["accuracy_ci95"]
    assert 0 <= lo <= hi <= 1


def test_paired_bootstrap_detects_improvement():
    from vclf.evaluate import macro_f1, paired_bootstrap_diff

    y = np.array([0, 1] * 20)
    worse = np.array([0] * 40)
    d = paired_bootstrap_diff(y, worse, y.copy(), macro_f1, n=200)
    assert d["mean"] > 0.4 and d["ci95"][0] > 0 and d["p_b_better"] == 1.0


def test_cv_folds_capped_by_smallest_class():
    from vclf.evaluate import cv_folds

    assert cv_folds(np.array([0] * 10 + [1] * 4)) == 4
    assert cv_folds(np.array([0] * 10 + [1] * 8)) == 5
    assert cv_folds(np.array([0] * 10 + [1])) == 2


def test_probe_fit_predict_generalises_to_new_points():
    from vclf.evaluate import probe_fit_predict

    rng = np.random.default_rng(0)
    centres = l2norm(rng.normal(size=(2, 16)))
    ytr = np.repeat([0, 1], 15)
    Xtr = centres[ytr] + 0.05 * rng.normal(size=(30, 16))
    yte = np.repeat([0, 1], 5)
    Xte = centres[yte] + 0.05 * rng.normal(size=(10, 16))
    assert (probe_fit_predict(Xtr, ytr, Xte) == yte).all()
