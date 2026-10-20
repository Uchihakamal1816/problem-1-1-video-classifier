import numpy as np

from vclf.prompt_eval import append_log, prompts_hash, score
from vclf.prompt_eval import test_already_run as already_tested


def test_score_counts_and_confusions():
    r = score(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ["a", "b"])
    assert r["accuracy"] == 0.75 and r["per_class_correct"] == {"a": "1/2", "b": "2/2"}
    assert r["top_confusions"] == ["1x a -> b"]


def test_hash_changes_with_prompts():
    a = {"x": {"prompts": ["one"], "strategy": "s"}}
    b = {"x": {"prompts": ["two"], "strategy": "s"}}
    assert prompts_hash(a) != prompts_hash(b)
    assert prompts_hash(a) == prompts_hash({"x": {"prompts": ["one"], "strategy": "other"}})


def test_test_guard(tmp_path):
    log = tmp_path / "log.jsonl"
    append_log(log, {"split": "dev"})
    assert not already_tested(log)
    append_log(log, {"split": "test"})
    assert already_tested(log)
