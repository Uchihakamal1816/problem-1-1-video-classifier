<div align="center">

![Adaptive Multimodal Video Chunking](banner_task1.svg)

# Adaptive Multimodal Video Chunking via Vision-Language Classification
**Author:** Sai Kamal Nannuri (`Uchihakamal1816`) • **Domain:** Video Processing, Multimodal RAG & Foundation Models

![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Encoder-PE--Core--B%2F16%20(94M)-indigo.svg)
![Zero-shot accuracy, all 90](https://img.shields.io/badge/Zero--shot%20acc.%20(all%2090)-84.4%25%20%5B0.77%2C%200.91%5D-brightgreen.svg)
![Zero-shot accuracy, test 30](https://img.shields.io/badge/Zero--shot%20acc.%20(test%2030)-73.3%25%20%5B0.57%2C%200.87%5D-yellowgreen.svg)
![Inference Latency](https://img.shields.io/badge/Encode%20Latency-66ms%20(p90%2069ms)-blue.svg)
![Cohen Kappa](https://img.shields.io/badge/Human--AI%20Kappa-κ%20%3D%200.893-purple.svg)

</div>

---

## 1. Problem Formulation: Why One-Size-Fits-All Chunking Fails

Standard video retrieval and multimodal LLM indexing pipelines apply uniform, fixed-window chunking (e.g., rigid 10-second intervals). This naive strategy fails catastrophically across diverse video genres:
- **Speech & Lectures**: Rigid cuts slice mid-sentence, destroying semantic context and speaker coherence (on our speech-led videos, **66%** of cuts from fixed windows of the same average length, ~41 s, land inside speech).
- **Films & Narratives**: Fixed cuts split continuous cinematic shots or bridge unnatural scene transitions, generating blurry hybrid frames.
- **Sports & Action**: Uniform chunks miss dynamic high-motion bursts while over-indexing dead game intervals.

**Our Solution**: An ultra-fast, lightweight 2-stage pipeline:
1. **Classifier Stage**: A frozen vision-language encoder classifies incoming video into one of **5 major chunking classes** in **~66 ms** using 8 sparse keyframes.
2. **Chunking Engine Stage**: Dynamically routes the video to a class-tailored segmenter (e.g., **Silero Voice Activity Detection** for speech, shot-boundary detection for film, embedding drift for egocentric motion).

---

## 2. Pipeline Architecture & Strategy Routing

<div align="center">

### Pipeline Flow
*A 2-tier architecture measured on a 4 GB laptop GPU (<1 GB VRAM):*

```
[Raw Input Video] (Video-MME; 41 s to 59 min in our sample)
         │
         ▼
[Stage 1: Sparse Keyframe Decode] ──► 8 evenly spaced keyframes via PyAV (~150ms, no full decode)
         │
         ▼
[Stage 2: Frozen PE-Core-B/16] ────► 94M parameter image tower, fp16 (~66ms, 899 MiB VRAM)
         │
         ▼
[Stage 3: 5-Class Classifier] ─────► Zero-shot prompt ensemble / Linear Probe (84.4% accuracy)
         │
         ├────────────────────────────────┬───────────────────────────────┐
         ▼                                ▼                               ▼
  [speech_led]                   [film_ad_animation]              [sports_gameplay]
  Silero VAD Pauses ≥ 0.5s        Shot / Scene Cuts                Fixed 8s Windows
  (20-60s chunks, 0.5 fps)        (8-30s chunks, 1 fps)            (2s overlap, 3 fps)
         │                                │                               │
         ├────────────────────────────────┴───────────────────────────────┘
         ▼
[Semantic Chunks + 95% CI Chunking Regret Evaluation]
```

![Architecture Diagram](architecture.svg)

*(Editable Draw.io source: [`docs/architecture.drawio`](architecture.drawio))*

</div>

<details>
<summary><b>🔍 Click to expand: Specification of the 5 Major Chunking Strategies</b></summary>

| Class | Primary Cut-Point Source | Chunk Length | Overlap | Sampling Density | Fallback Policy |
|---|---|---|---|---|---|
| **`speech_led`** (39 videos) | **Silero VAD speech pauses** ($\ge 0.5$ s) | 20–60 s | 1 s | 0.5 fps, max 16 frames | Falls back to shot cuts if speech ratio $< 15\%$ |
| **`film_ad_animation`** (16 videos) | **Shot cuts** (keyframe color histogram distance) | 8–30 s | 0 s | 1.0 fps, max 16 frames | Forced cut at 30 s if no cut candidate |
| **`sports_gameplay`** (19 videos) | **Fixed rolling windows** | 8 s | 2 s | 3.0 fps, max 24 frames | None (deterministic coverage) |
| **`egocentric_handheld`** (10 videos) | **Embedding drift** (sampled every 3s) | 10–20 s | 2 s | 1.0 fps, max 16 frames | Falls back to fixed 15s if encoder missing |
| **`performance_stage`** (6 videos) | **Audio quiet gaps** ($\ge 1$ s) + shot cuts | 20–30 s | 0 s | 1.0 fps, max 16 frames | Falls back to shot cuts if no audio stream |

</details>

---

## 3. Empirical Results & Human Validation

### A. Classification Performance on VideoMME (90 Videos)
Evaluated across all 90 videos and on stratified 60-dev / 30-test splits with 95% bootstrap confidence intervals:

| Evaluation Setup | Videos | Accuracy [95% CI] | Macro-F1 [95% CI] | Majority Baseline |
|---|---|---|---|---|
| **Zero-shot (Prompt Ensemble), All** | 90 | **0.844 [0.77, 0.91]** | **0.843 [0.75, 0.92]** | 0.43 |
| **Zero-shot, Dev Split** | 60 | **0.900 [0.82, 0.97]** | **0.897 [0.78, 0.97]** | 0.43 |
| **Zero-shot, Test Split (Hold-out)** | 30 | **0.733 [0.57, 0.87]** | **0.757 [0.57, 0.87]** | 0.43 |
| **Linear Probe (5-Fold CV), All** | 90 | **0.811 [0.73, 0.89]** | **0.820 [0.73, 0.89]** | 0.43 |
| **Linear Probe (Fit Dev, Scored Test)** | 30 | **0.867 [0.73, 0.97]** | **0.876 [0.67, 0.97]** | 0.43 |

<details>
<summary><b>👥 Human vs. AI Label Check & Cohen's Kappa Analysis</b></summary>

A human labeller checked all 90 videos. The sheet showed the AI label and the zero-shot prediction next to each video, so this measures agreement between label sets, not a blind inter-rater score:

| Comparison Pair | Evaluated Set | Raw Agreement | Cohen's Kappa ($\kappa$) | Verdict |
|---|---|---|---|---|
| **Human vs. AI Ground Truth** | 90 videos | **92.2%** | **0.893** | Almost perfect agreement |
| **Human vs. Zero-Shot Prediction** | 90 videos | **85.6%** | **0.804** | Substantial agreement |
| **Human vs. Zero-Shot Prediction (Test)**| 30 videos | **73.3%** | **0.644** | Moderate-to-high generalization |
| **AI Labels vs. Zero-Shot Prediction** | 90 videos | **84.4%** | **0.787** | Consistent alignment |

*Disagreements occurred on only 7 of 90 videos (5 speech_led vs. film_ad_animation, 1 egocentric vs. film, 1 sports vs. performance).*
</details>

---

## 4. Accuracy, Latency & Model Size Trade-Off

We benchmarked 7 visual foundation encoders on the same machine (separate runs, so latencies are rough) to find the accuracy/latency frontier:

| Vision Encoder | Image Parameters | Encode Latency (8 frames) | Probe Accuracy [95% CI] | Probe Macro-F1 | Status |
|---|---|---|---|---|---|
| **MobileCLIP2-S0** | 11.4 M | **42 ms** | 0.756 [0.67, 0.84] | 0.745 | Ultra-lightweight edge |
| **MobileCLIP2-S2** | 35.7 M | **87 ms** | 0.789 [0.70, 0.88] | 0.774 | Mid-tier |
| **MobileCLIP2-B** | 86.3 M | **50 ms** | 0.778 [0.69, 0.86] | 0.778 | Sub-optimal |
| **SigLIP2-B/16** | 92.9 M | **53 ms** | 0.789 [0.71, 0.87] | 0.798 | Strong baseline |
| **PE-Core-B/16 (Chosen)** | **93.7 M** | **59 ms** | **0.811 [0.73, 0.89]** | **0.820** | **Highest accuracy among the fast encoders** |
| **PE-Core-L/14** | 317.2 M | 417 ms | 0.811 [0.73, 0.89] | 0.819 | 7x slower, no gain |
| **Qwen3-VL-Embedding-2B** | 2127.5 M | 661 ms | 0.811 [0.73, 0.89] | 0.778 | 11x slower, no gain |

> **Key Takeaway**: `PE-Core-B/16` achieves the peak accuracy frontier at only **59 ms encode time** (benchmark-run median; 66 ms live) and **899 MiB peak VRAM**. Giant multimodal models like `Qwen3-VL-2B` are 11x slower without any statistical accuracy improvement.

---

## 5. Custom Metric: Chunking Regret & Downstream Impact

Standard classification accuracy treats all misclassifications identically. In production, misclassifying `speech_led` as `sports_gameplay` is the costliest confusion in our cost matrix (**1.00**: dense 8 s windows send ~240 frames/min versus ~25 for speech, roughly **10x** more frames, and cut across sentences), while confusing `speech_led` with `performance_stage` costs **0.35** (`performance_stage` vs `film_ad_animation`: **0.56**). In our data no speech video was predicted as sports; the observed errors are `speech_led` to `film_ad_animation` (6) and `film_ad_animation` to `speech_led` (3).

We designed and implemented **Chunking Regret**:
$$\mathcal{R}(\hat{y}, y) = \text{cost}(\text{Strategy}_{\hat{y}}, \text{Strategy}_y)$$

| Predictor Model | Raw Accuracy | Chunking Regret [95% CI] | Wasted Compute Ratio | Skill Score vs Majority |
|---|---|---|---|---|
| **Zero-shot (All 90)** | **0.844** | **0.084 [0.04, 0.13]** | **0.012** | **0.81** |
| **Linear Probe (CV)** | 0.811 | 0.117 [0.07, 0.17] | 0.018 | 0.73 |
| **Probe (Scored on Test)** | **0.867** | **0.090 [0.02, 0.18]** | **0.005** | **0.79** |

### Downstream Chunking Quality:
- **Silero VAD Speech Pause Cuts**: Slices inside active speech only **18%** of the time (vs. **66%** under fixed windows of the same average length).
- **Processing Throughput**: Auto-VAD processes audio at **~77x real-time**; shot-boundary detection runs at **~486x real-time** on CPU.

---

## 6. Visual Gallery & Inspection

A visual contact sheet gallery with side-by-side keyframes, ground-truth classes, and zero-shot predictions for all 90 videos is documented in **[`docs/GALLERY.md`](GALLERY.md)**:
- [Page 1 (Videos 01-15)](gallery/page_01.jpg)
- [Page 2 (Videos 16-30)](gallery/page_02.jpg)
- [Page 3 (Videos 31-45)](gallery/page_03.jpg)
- [Page 4 (Videos 46-60)](gallery/page_04.jpg)
- [Page 5 (Videos 61-75)](gallery/page_05.jpg)
- [Page 6 (Videos 76-90)](gallery/page_06.jpg)
