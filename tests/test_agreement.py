from vclf.agreement import consensus, pairwise


def test_pairwise_kappa_perfect_and_chance():
    a = {"1": "x", "2": "y", "3": "x", "4": "y"}
    rows = pairwise({"a": a, "b": dict(a)})
    assert rows[0]["agreement"] == 1.0 and rows[0]["cohen_kappa"] == 1.0


def test_consensus_priority():
    claude = {"1": "x", "2": "x", "3": "x"}
    teacher = {"1": "x", "2": "y", "3": "y"}
    human = {"3": "z"}
    got = {r["video_id"]: (r["label"], r["source"]) for r in consensus(claude, teacher, human)}
    assert got == {"1": ("x", "teacher+claude"), "2": ("x", "claude_only"), "3": ("z", "human")}
