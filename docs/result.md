# Results

Video classifier for chunking: a frozen PE-Core-B/16 image encoder on 8 keyframes per video, classifying into **5 major classes**. Each class selects a chunking strategy. Reproduce with `run.yaml`; the visual check is in [GALLERY.md](GALLERY.md).

*(See full architecture diagram: [architecture.svg](architecture.svg) / editable Draw.io source: [architecture.drawio](architecture.drawio))*

## Setup and protocol

- **Data:** 90 Video-MME videos, labelled with 5 major classes (`labels/chunking_labels_major.csv`, which also keeps each video's fine label).
- **Labels:** first assigned by an AI assistant from 8-frame contact sheets, following `docs/labelling_guide.md`, then checked by one human labeller (see below). `labels/human_labels_major.csv` holds both, plus the zero-shot prediction.
- **Split:** 60 dev / 30 test, stratified, fixed seed (`labels/split.csv`).
- **Prompts** were tuned on dev only (5 logged dev scorings). The class grouping was chosen on dev, but the test split had already been scored under the 8-class labels. In total the test split was scored 5 times (`results/prompt_eval/log.jsonl`), so it is **not a pristine hold-out**.

## Human check of the labels

One human labelled all 90 videos (`labels/human_labels_major.csv`). `python scripts/agreement.py` reproduces these numbers.

| Comparison | Videos | Agreement | Cohen's kappa |
|---|---|---|---|
| Human vs AI labels | 90 | 0.922 | **0.893** |
| Human vs zero-shot prediction | 90 | 0.856 | **0.804** |
| Human vs zero-shot prediction, test split | 30 | 0.733 | 0.644 |
| AI labels vs zero-shot prediction | 90 | 0.844 | 0.787 |

Human and AI labels disagree on 7 of 90 videos: 5 are speech_led vs film_ad_animation, 1 is egocentric_handheld vs film_ad_animation, and 1 is sports_gameplay vs performance_stage. Of the 7, 2 are in the test split. The human-vs-AI confusion counts are in `scripts/agreement.py` output.

**Caveat:** the labelling sheet showed the AI label and the prediction next to each video, so the human was not blind to them. The 0.893 is an agreement between the two labels, not a blind inter-rater score. A blind second labeller would be needed for that.

## Classification (5 classes)

| Evaluation | Videos | Accuracy [95% CI] | Macro-F1 [95% CI] |
|---|---|---|---|
| Zero-shot (class prompts), all | 90 | 0.844 [0.77, 0.91] | 0.843 [0.75, 0.92] |
| Zero-shot, dev | 60 | 0.900 [0.82, 0.97] | 0.897 [0.78, 0.97] |
| Zero-shot, test | 30 | 0.733 [0.57, 0.87] | 0.757 [0.57, 0.87] |
| Linear probe, 5-fold CV, all | 90 | 0.811 [0.73, 0.89] | 0.820 [0.73, 0.89] |
| Probe fit on dev, scored on test | 30 | 0.867 [0.73, 0.97] | 0.876 [0.67, 0.97] |

Majority-class baseline on all 90 is 0.43.

Per class (correct / total, all 90 videos):

| Class | Videos | Zero-shot | Probe (CV) |
|---|---|---|---|
| speech_led | 39 | 32 | 30 |
| sports_gameplay | 19 | 19 | 19 |
| performance_stage | 6 | 6 | 6 |
| egocentric_handheld | 10 | 7 | 9 |
| film_ad_animation | 16 | 12 | 9 |

Main confusions (zero-shot): speech_led -> film_ad_animation (6), film_ad_animation -> speech_led (3), egocentric_handheld -> film_ad_animation (3).

**Reading:** the fewer classes, the easier the task. The 5-class grouping was chosen for chunking behaviour, not for the score. The probe's test score (26 of 30 correct) is within its wide interval, and zero-shot beats the probe under cross-validation on all 90, so no winner is claimed.

## Accuracy, latency and size trade-off

Linear probe on the same 90 videos (5-fold CV) for each encoder. Encode time is the median per video over 8 frames, from earlier benchmark runs (rough: separate runs, different hardware states). Decode is the same for all (sparse keyframe decode, ~140–260 ms per video).

| Encoder | Image params | Encode ms | Probe acc [95% CI] | Probe macro-F1 |
|---|---|---|---|---|
| MobileCLIP2-S0 | 11.4M | 42 | 0.756 [0.67, 0.84] | 0.745 |
| MobileCLIP2-S2 | 35.7M | 87 | 0.789 [0.70, 0.88] | 0.774 |
| MobileCLIP2-B | 86.3M | 50 | 0.778 [0.69, 0.86] | 0.778 |
| SigLIP2-B/16 | 92.9M | 53 | 0.789 [0.71, 0.87] | 0.798 |
| **PE-Core-B/16 (used)** | **93.7M** | **59** | **0.811 [0.73, 0.89]** | **0.820** |
| PE-Core-L/14 | 317.2M | 417 | 0.811 [0.73, 0.89] | 0.819 |
| Qwen3-VL-Embedding-2B | 2127.5M | 661 | 0.811 [0.73, 0.89] | 0.778 |

Bigger encoders (PE-Core-L, Qwen3-VL) are 7–11x slower with no gain here. MobileCLIP2-S0 is 8x smaller and scored within the interval of PE-Core-B. Those encoders' text towers are no longer in the code, so only the probe is compared.

**Deployed model, measured here (CUDA, fp16):** encode 8 frames median 66 ms (p90 69 ms), peak GPU memory 899 MiB. The whole model is 448M parameters, but only the 94M image tower runs at inference.

**Chunking stage (CPU, 4 threads):** auto-VAD runs at ~77x real time and shot-cut detection at ~486x real time. Both are computed once per video and cached.

## Chunking strategies per class

The classifier output selects one strategy (`configs/chunking_major.yaml`). Every cut point is chosen by one shared segmenter: cut at the strongest candidate between `min_len` and `max_len` after the chunk start; if there is none, cut at `max_len` (a "forced" cut). `overlap` extends the next chunk backwards.

| Class | Cut-point source | Chunk length | Overlap | Frames |
|---|---|---|---|---|
| speech_led | Speech pauses from **automatic VAD** (Silero, pauses ≥ 0.5 s). A shot change on a pause adds weight; a shot change away from any pause is a last resort. | 20–60 s | 1 s | 0.5 fps, max 16 |
| sports_gameplay | Fixed windows | 8 s | 2 s | 3 fps, max 24 |
| film_ad_animation | Shot / scene cuts (keyframe histogram distance) | 8–30 s | 0 | 1 fps, max 16 |
| egocentric_handheld | Activity change: embedding drift (a sample every 3 s; cut where the embedding moves away from the current chunk) | 10–20 s | 2 s | 1 fps, max 16 |
| performance_stage | Quiet audio gaps ≥ 1 s between acts, plus shot cuts | 20–30 s | 0 | 1 fps, max 16 |

**Auto-VAD.** Audio is decoded to 16 kHz mono and passed to Silero VAD. If the video's speech ratio is below 15%, or it has no audio, speech_led falls back to shot cuts. (3 of 39 speech_led videos fell back.) If Silero cannot load, an energy detector is used. Other fallbacks: egocentric falls back to fixed 15 s windows when no encoder is available; performance_stage falls back to shot cuts when there is no audio.

**Measured properties of the plans** (no ground-truth chunk boundaries exist, so these are not accuracy):

| Class (videos) | Speech ratio | Chunks / video | Median chunk | Forced cuts | Cuts inside speech (chunker vs fixed windows) |
|---|---|---|---|---|---|
| speech_led (39) | 0.75 | 25.1 | 41 s | 2% | **18%** vs 66% |
| film_ad_animation (16) | 0.32 | 25.5 | 23 s | 23% | n/a |
| egocentric_handheld (10) | 0.40 | 69.4 | 17 s | 9% | n/a |
| performance_stage (6) | 0.37 | 52.8 | 30 s | 47% | n/a |
| sports_gameplay (19) | 0.45 | 227.4 | 8 s | 0% | n/a |

- speech_led is 75% speech; the other classes are 32–45%. That supports routing speech on VAD.
- The 18% figure uses the same Silero detector that placed the cuts. It shows the chunker avoids what the detector calls speech; it does not check the detector against humans.
- The scoring was changed once after looking at the first run (27% → 18%): short pauses now outrank visual cuts. Only speech_led was rerun. The thresholds are design choices, not fitted.
- Forced cuts are high for performance_stage (47%) and film_ad_animation (23%) because shot cuts come from sparse keyframes. sports_gameplay produces ~227 chunks per video, a real downstream cost.
- The egocentric drift chunker ran, but its cut points were not checked by eye.

## Custom metric: chunking regret

Accuracy counts every wrong class the same. Chunking regret prices a wrong class by how far the two strategies are apart (frames per minute, and whether the cut signal is audio, visual or fixed), computed from the config, not set by hand. Definition and code: `src/vclf/metrics.py`. Output: `scripts/tradeoff.py`.

| Predictor | Accuracy | Regret [95% CI] | Of which wasted compute | Skill vs always-majority |
|---|---|---|---|---|
| Zero-shot, all 90 | 0.844 | 0.084 [0.04, 0.13] | 0.012 | 0.81 |
| Probe (CV), all 90 | 0.811 | 0.117 [0.07, 0.17] | 0.018 | 0.73 |
| Probe fit on dev, test only | 0.867 | 0.090 [0.02, 0.18] | 0.005 | 0.79 |
| Zero-shot, test only | 0.733 | 0.142 [0.05, 0.24] | 0.023 | 0.67 |

The metric is new and not validated against any downstream outcome. Treat it as a proposal.

## Calibration

Zero-shot confidence (softmax over prompt similarities, all 90): expected calibration error 0.039; mean confidence 0.85 vs accuracy 0.84. Accuracy on the most confident 75% of videos is 0.912; on the most confident 50%, 0.978. Low-confidence videos could be given a default strategy.

## Limits

- Labels: one human checked all 90 (kappa 0.89 vs the AI labels), but the human saw the AI labels and predictions. Blind double-labelling would be the stronger check.
- Test-set exposure: 5 scorings (see Setup).
- Fewer classes (5 vs 8) make the task easier; the 8-class results (zero-shot test 0.633, all 90 0.767) are in the git history at commit `5df6b8d`.
- No wildlife or fixed-camera class: the corpus has no such videos.
- Chunk boundaries are not evaluated against any ground truth.
