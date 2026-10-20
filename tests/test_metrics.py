import numpy as np

from vclf.metrics import cost_matrices, chunking_regret, ece, frames_per_minute, risk_coverage

CLASSES = {
    "speech": {"strategy": {"type": "speech_pauses", "min_len": 20, "max_len": 60, "overlap": 1, "fps": 0.5, "max_frames": 16}},
    "sport": {"strategy": {"type": "fixed", "length": 8, "overlap": 2, "fps": 3, "max_frames": 24}},
    "film": {"strategy": {"type": "scene_cuts", "min_len": 8, "max_len": 30, "overlap": 0, "fps": 1, "max_frames": 16}},
}


def test_cost_matrix_is_zero_on_diagonal_and_bounded():
    _, cost, _ = cost_matrices(CLASSES)
    assert np.allclose(np.diag(cost), 0) and cost.max() <= 1 + 1e-9 and (cost >= 0).all()


def test_denser_strategy_costs_more_than_similar_one():
    names, cost, waste = cost_matrices(CLASSES)
    assert frames_per_minute(CLASSES["sport"]["strategy"]) > frames_per_minute(CLASSES["speech"]["strategy"])
    i, j = names.index("speech"), names.index("sport")
    assert waste[i, j] > 0 and waste[j, i] == 0  # predicting sport for a speech video wastes compute


def test_regret_and_skill():
    _, cost, waste = cost_matrices(CLASSES)
    y = np.array([0, 0, 0, 1, 2])
    perfect = chunking_regret(y, y.copy(), cost, waste)
    assert perfect["regret"] == 0 and perfect["skill"] == 1
    allwrong = chunking_regret(y, np.array([1, 1, 1, 0, 0]), cost, waste)
    assert allwrong["regret"] > allwrong["baseline_regret"] * 0.5 and allwrong["skill"] < 1


def test_ece_and_risk_coverage():
    conf = np.array([0.9, 0.9, 0.6, 0.6])
    assert ece(conf, np.array([1, 1, 0, 1])) < 0.35
    rc = risk_coverage(conf, np.array([1, 1, 0, 1]), levels=(1.0, 0.5))
    assert rc[0.5] == 1.0 and rc[1.0] == 0.75
