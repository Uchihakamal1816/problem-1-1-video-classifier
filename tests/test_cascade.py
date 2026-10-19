import numpy as np

from vclf.cascade import StageProbs, fit_temperature, fuse, oof_stage_probs, pareto, run_cascade, softmax
from vclf.evaluate import l2norm


def test_fuse_is_normalised_product():
    a, b = np.array([[0.8, 0.2]]), np.array([[0.4, 0.6]])
    expect = (a * b) / (a * b).sum()
    assert np.allclose(fuse(a, b), expect)


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    logits = rng.normal(size=(200, 3)) * 20  # pure noise, very confident
    assert fit_temperature(logits, y) > 5


def _toy_probs(n=20, K=2):
    y = np.arange(n) % K
    sure = np.eye(K)[y][None] * 0.98 + 0.01
    unsure = np.full((1, n, K), 1 / K)
    return y, sure, unsure


def test_cascade_exits_early_when_stage_a_is_confident():
    y, sure, unsure = _toy_probs()
    r = run_cascade(StageProbs(sure, unsure, unsure), y, {"A": 1, "B": 10, "C": 100}, tau1=0.9, tau2=0.9)
    assert r["exit_frac"][0] == 1.0 and r["mean_cost_ms"] == 1 and r["macro_f1"] == 1.0


def test_cascade_falls_through_to_c():
    y, sure, unsure = _toy_probs()
    r = run_cascade(StageProbs(unsure, unsure, sure), y, {"A": 1, "B": 10, "C": 100}, tau1=0.9, tau2=0.9)
    assert r["exit_frac"][2] == 1.0 and r["mean_cost_ms"] == 111 and r["macro_f1"] == 1.0


def test_pareto_keeps_only_improving_points():
    pts = [{"mean_cost_ms": 1, "macro_f1": 0.5}, {"mean_cost_ms": 2, "macro_f1": 0.4}, {"mean_cost_ms": 3, "macro_f1": 0.7}]
    assert [p["mean_cost_ms"] for p in pareto(pts)] == [1, 3]


def test_oof_stage_probs_shapes_and_signal():
    rng = np.random.default_rng(0)
    K, n = 3, 30
    y = np.repeat(np.arange(K), n // K)
    centres = l2norm(rng.normal(size=(K, 16)))
    XB = centres[y] + 0.1 * rng.normal(size=(n, 16))
    XA = rng.normal(size=(n, 5)) + y[:, None]  # informative tabular features
    XC = rng.normal(size=(n, 8))  # pure noise stage
    P = oof_stage_probs(XA, XB, XC, y, centres, repeats=1)
    assert P.A.shape == P.B.shape == P.C.shape == (1, n, K)
    assert np.allclose(P.B.sum(-1), 1)
    assert (P.B[0].argmax(1) == y).mean() > 0.9
    assert (softmax(np.log(P.A[0])).argmax(1) == y).mean() > 0.6


def test_choose_weights_switches_off_noise_stage():
    from vclf.cascade import choose_weights

    rng = np.random.default_rng(0)
    K, n = 3, 60
    y = np.repeat(np.arange(K), n // K)
    good = softmax(4 * np.eye(K)[y] + rng.normal(size=(n, K)))  # informative
    noise = softmax(6 * rng.normal(size=(n, K)))  # confident but random
    wa, wc = choose_weights(noise, good, noise, y)
    assert wa == 0.0 and wc == 0.0


def test_weighted_fusion_never_much_worse_than_b():
    rng = np.random.default_rng(1)
    K, n = 3, 30
    y = np.repeat(np.arange(K), n // K)
    centres = l2norm(rng.normal(size=(K, 16)))
    XB = centres[y] + 0.2 * rng.normal(size=(n, 16))
    P = oof_stage_probs(rng.normal(size=(n, 4)), XB, rng.normal(size=(n, 6)), y, centres, repeats=1)
    acc_b = (P.B[0].argmax(1) == y).mean()
    acc_w = (P.W[0].argmax(1) == y).mean()
    assert acc_w >= acc_b - 0.1
    assert len(P.weights) == 5
