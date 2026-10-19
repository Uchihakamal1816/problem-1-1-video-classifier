# Results: Method 1 vs Method 2 (VideoMME-10%, target = `domain`, 5 classes, n = 88)

Multilingual (2 videos) excluded. 8 frames/video, keyframe seek. All trained numbers are out-of-fold
(5-fold stratified CV x 5 repeats, hyper-parameters chosen inside training folds). Generated from
`results/domain/n8_keyframe.json` and `results/comparison/*/method_comparison.json`.

## Method 1 (user's): sparse frames -> frozen CLIP -> zero-shot / linear probe

| model | img params | ZS acc | ZS macro-F1 | probe acc | probe macro-F1 |
|---|---|---|---|---|---|
| mobileclip2-s0 | 11.4M | 0.750 | 0.726 | 0.716 | 0.673 |
| mobileclip2-s2 | 35.7M | 0.727 | 0.711 | 0.739 | 0.711 |
| mobileclip2-b | 86.3M | 0.727 | 0.702 | 0.761 | 0.742 |
| siglip2-b16 | 92.9M | 0.761 | 0.746 | 0.761 | 0.732 |
| pe-core-b16 | 93.7M | 0.807 | 0.759 | 0.818 | 0.783 |

## Add-on to Method 1 (Claude's): Tip-Adapter zero-shot + few-shot fusion

| model | Tip acc | Tip macro-F1 | Tip - ZS macro-F1 [95% paired CI] |
|---|---|---|---|
| mobileclip2-s0 | 0.773 | 0.733 | +0.006 [-0.06, +0.07] |
| mobileclip2-s2 | 0.807 | 0.775 | +0.063 [-0.01, +0.14] |
| mobileclip2-b | 0.795 | 0.766 | +0.064 [-0.00, +0.14] |
| siglip2-b16 | 0.818 | 0.765 | +0.017 [-0.07, +0.10] |
| pe-core-b16 | 0.795 | 0.739 | -0.020 [-0.07, +0.00] |

## Method 2 (Claude's): multimodal late fusion + confidence cascade

Stage A packet/container stats (no decode) -> stage B CLIP+Tip -> stage C S3D motion (3 clips).

| CLIP in stage B | A only F1 | C only F1 | full A+B+C F1 | full A+B+C acc | cost ms | Method2 - Method1(ZS) F1 [95% paired CI] |
|---|---|---|---|---|---|---|
| mobileclip2-b | 0.372 | 0.528 | 0.747 | 0.795 | 520 | +0.050 [-0.05, +0.16] |
| mobileclip2-s0 | 0.372 | 0.528 | 0.734 | 0.782 | 540 | +0.048 [-0.03, +0.13] |
| mobileclip2-s2 | 0.372 | 0.528 | 0.739 | 0.784 | 684 | +0.054 [-0.04, +0.15] |
| pe-core-b16 | 0.372 | 0.528 | 0.730 | 0.782 | 568 | -0.027 [-0.11, +0.06] |
| siglip2-b16 | 0.372 | 0.528 | 0.747 | 0.793 | 537 | +0.007 [-0.10, +0.11] |

## Facts to interpret

- Best Method 1: pe-core-b16 (ZS acc 0.807; probe macro-F1 0.783).
- Method 2 never beats Method 1 significantly; with pe-core-b16 it is lower (-0.027 macro-F1). Cost ~2.4x.
- Stage A alone 0.372 macro-F1, stage C alone 0.528: weak for *topic* labels; early exit at A rarely triggers.
- Untested: whether motion/packet stages help on chunking-type labels (needs hand labels via `--labels-csv`).
- Latency: encode ms include CPU preprocessing and were measured in separate runs; treat as rough.

## Method 2 refinement (Claude's): weighted late fusion, CLIP = pe-core-b16

Stage weights (wA, wC) chosen per outer fold on training-fold OOF probs; wB = 1; grid {0, .25, .5, 1}.

| stage-B head | weighted A+B+C macro-F1 | acc | most-chosen (wA, wC) | minus Method 1 ZS [95% CI] | minus Method 1 probe [95% CI] |
|---|---|---|---|---|---|
| tip | 0.741 | 0.798 | (0.5, 0.0) | -0.027 [-0.09, +0.02] | -0.051 [-0.16, +0.06] |
| probe | 0.731 | 0.784 | (0.0, 0.25) | -0.019 [-0.12, +0.08] | -0.043 [-0.15, +0.06] |

- With the Tip head, the S3D motion stage gets weight 0 in all of the 14 folds that make up the top-3 settings: motion adds noise for topic labels.
- Weighted fusion still does not beat Method 1 (pe-core-b16 zero-shot 0.759 / probe 0.783).
