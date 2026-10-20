import numpy as np
import pytest

from vclf.prompt_eval import prompts_hash
from vclf.taxonomy import group_prompts, major_of

CLASSES = {
    "speech_led": {"strategy": "s", "subtypes": {"talking_head": ["a", "b"], "news": ["c"]}},
    "stage": {"strategy": "s", "prompts": ["d"]},
}


def test_groups_map_to_majors():
    prompts, g2m = group_prompts(CLASSES)
    assert list(prompts) == ["talking_head", "news", "stage"]
    assert g2m.tolist() == [0, 0, 1]


def test_best_group_decides_major():
    _, g2m = group_prompts(CLASSES)
    sims = np.array([[0.1, 0.3, 0.2], [0.1, 0.2, 0.5]])
    assert major_of(sims, g2m).tolist() == [0, 1]


def test_duplicate_group_names_rejected():
    bad = {"a": {"strategy": "s", "prompts": ["x"]}, "b": {"strategy": "s", "subtypes": {"a": ["y"]}}}
    with pytest.raises(ValueError):
        group_prompts(bad)


def test_hash_handles_subtypes_and_matches_flat_configs():
    flat = {"x": {"strategy": "s", "prompts": ["one"]}}
    assert prompts_hash(flat) == prompts_hash({"x": {"strategy": "t", "prompts": ["one"]}})
    assert prompts_hash(CLASSES) != prompts_hash(flat)
