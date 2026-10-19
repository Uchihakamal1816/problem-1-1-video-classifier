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


def test_tip_alpha_zero_equals_zero_shot():
    from vclf.evaluate import tip_logits

    rng = np.random.default_rng(0)
    C, Xq, Xk = rng.normal(size=(3, 16)), rng.normal(size=(5, 16)), rng.normal(size=(9, 16))
    lg = tip_logits(Xq, Xk, np.arange(9) % 3, C, alpha=0.0, beta=5.0)
    assert (lg.argmax(1) == zero_shot(Xq, C)).all()


def test_tip_adapter_fixes_bad_prompts():
    """Text prototypes point the wrong way; labelled neighbours should rescue it."""
    from vclf.evaluate import tip_adapter_cv

    rng = np.random.default_rng(0)
    centres = l2norm(rng.normal(size=(3, 32)))
    y_idx = np.repeat(np.arange(3), 12)
    X = centres[y_idx] + 0.05 * rng.normal(size=(36, 32))
    # every class prompt leans towards the wrong cluster, with realistic CLIP-like
    # image-text cosines (~0.2) rather than near-identical vectors
    bad_text = l2norm(0.25 * centres[[1, 2, 0]] + l2norm(rng.normal(size=(3, 32))))
    zs_acc = (zero_shot(X, bad_text) == y_idx).mean()
    pred, chosen = tip_adapter_cv(X, y_idx, bad_text, repeats=1)
    assert (pred == y_idx).mean() > zs_acc + 0.2
    assert all(a > 0 for a, _ in chosen)  # nested CV learned to trust the neighbours


def test_paired_bootstrap_detects_improvement():
    from vclf.evaluate import macro_f1, paired_bootstrap_diff

    y = np.array([0, 1] * 20)
    worse = np.array([0] * 40)
    d = paired_bootstrap_diff(y, worse, y.copy(), macro_f1, n=200)
    assert d["mean"] > 0.4 and d["ci95"][0] > 0 and d["p_b_better"] == 1.0


def test_conv3d_patch_embed_as_linear_is_exact():
    """The Qwen speed fix must give the same output as the original Conv3d."""
    import torch

    from vclf.models import _conv3d_patch_embed_as_linear

    class PatchEmbed(torch.nn.Module):  # mirrors Qwen3VLVisionPatchEmbed
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv3d(3, 32, kernel_size=(2, 4, 4), stride=(2, 4, 4), bias=True)

        def forward(self, x):
            return self.proj(x.view(-1, 3, 2, 4, 4)).view(-1, 32)

    torch.manual_seed(0)
    pe = PatchEmbed()
    x = torch.randn(50, 3 * 2 * 4 * 4)
    ref = pe(x)
    _conv3d_patch_embed_as_linear(pe)
    assert torch.allclose(pe(x), ref, atol=1e-5)
