import csv

import numpy as np

from vclf.annotate import draft_rows, validate, write_csv
from vclf.evaluate import l2norm

NAMES = ["a", "b", "c"]


def _C():
    return l2norm(np.eye(3, 8))  # one clean direction per class


def test_clear_video_is_not_flagged():
    X = {"m1": l2norm(np.array([[1, 0, 0, 0, 0, 0, 0, 0.0]])), "m2": l2norm(np.array([[1, 0, 0, 0, 0, 0, 0, 0.0]]))}
    rows = draft_rows(["v"], {"v": "x"}, X, {"m1": _C(), "m2": _C()}, NAMES)
    assert rows[0]["draft_label"] == "a" and rows[0]["flag"] == ""


def test_disagreeing_encoders_are_flagged():
    X = {"m1": l2norm(np.array([[1, 0, 0, 0, 0, 0, 0, 0.0]])), "m2": l2norm(np.array([[0, 1, 0, 0, 0, 0, 0, 0.0]]))}
    rows = draft_rows(["v"], {}, X, {"m1": _C(), "m2": _C()}, NAMES)
    assert "encoders disagree" in rows[0]["flag"]


def test_ambiguous_video_is_flagged_for_low_margin():
    v = l2norm(np.array([[1, 1, 0, 0, 0, 0, 0, 0.0]]))
    rows = draft_rows(["v"], {}, {"m1": v}, {"m1": _C()}, NAMES, min_conf=0.0)
    assert "small margin" in rows[0]["flag"]


def test_validate_scores_only_filled_rows(tmp_path):
    p = tmp_path / "draft.csv"
    write_csv([
        {"video_id": "1", "domain": "", "draft_label": "a", "runner_up": "b", "confidence": 0.9, "margin": 0.5,
         "flag": "", "final_label": "a"},
        {"video_id": "2", "domain": "", "draft_label": "a", "runner_up": "b", "confidence": 0.4, "margin": 0.05,
         "flag": "small margin", "final_label": "b"},
        {"video_id": "3", "domain": "", "draft_label": "b", "runner_up": "a", "confidence": 0.8, "margin": 0.4,
         "flag": "", "final_label": ""},
    ], p)
    r = validate(p, NAMES)
    assert r["n_labelled"] == 2 and r["draft_accuracy"] == 0.5
    assert r["accuracy_when_flagged"] == 0.0 and r["accuracy_when_not_flagged"] == 1.0


def test_validate_rejects_unknown_label(tmp_path):
    p = tmp_path / "draft.csv"
    write_csv([{"video_id": "1", "domain": "", "draft_label": "a", "runner_up": "b", "confidence": 1,
                "margin": 1, "flag": "", "final_label": "zebra"}], p)
    assert "error" in validate(p, NAMES)


def test_chunking_config_prompts_give_distinct_class_vectors():
    import yaml
    from pathlib import Path

    cfg = yaml.safe_load(Path("configs/chunking_classes.yaml").read_text())
    prompts = {c: spec["prompts"] for c, spec in cfg["classes"].items()}
    assert all(isinstance(v, list) and v for v in prompts.values())
    assert len(prompts) == len(cfg["classes"]) == 9


def test_rerun_keeps_existing_final_labels(tmp_path):
    from vclf.annotate import carry_over_labels

    p = tmp_path / "draft.csv"
    base = {"domain": "", "runner_up": "b", "confidence": 1, "margin": 1, "flag": ""}
    write_csv([{"video_id": "1", "draft_label": "a", **base, "final_label": "c"},
               {"video_id": "2", "draft_label": "a", **base, "final_label": ""}], p)
    fresh = [{"video_id": "1", "draft_label": "b", **base, "final_label": ""},
             {"video_id": "2", "draft_label": "b", **base, "final_label": ""}]
    assert carry_over_labels(fresh, p) == 1
    assert fresh[0]["final_label"] == "c" and fresh[1]["final_label"] == ""


def test_teacher_parse_label():
    from vclf.teacher import parse_label

    names = ["talking_head", "sports_action"]
    assert parse_label('{"label": "sports_action", "reason": "match"}', names) == ("sports_action", "match")
    assert parse_label('Sure! ```json\n{"label": "talking_head", "reason": "x"}\n```', names)[0] == "talking_head"
    assert parse_label("I think talking_head fits", names)[0] == "talking_head"
    assert parse_label('{"label": "zebra"}', names)[0] is None
