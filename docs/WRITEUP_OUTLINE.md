# Task 1 (Video Classifier) Write-up Outline & Interview Defense Guide

*Use this outline to write your authentic write-up in `docs/README.md` (maximum 2 pages or 3 slides). Every point is backed by our experimental results in `docs/RESULTS.md`.*

---

## 1. Problem Formulation & Chunking-Driven Taxonomy
- **The Core Premise**: Video classification for Retrieval-Augmented Generation (RAG) and multimodal search should NOT classify by arbitrary entertainment genres (e.g. "Comedy" vs "Action"). It must classify by **visual and temporal structure to select the optimal chunking strategy**.
- **The 9 Structural Classes & Downstream Chunking Strategies**:
  1. `talking_head` (e.g. podcasts, lectures) $\to$ **ASR / Transcript topic boundary chunks** (dialogue-driven).
  2. `screen_or_slides` (e.g. tutorials, coding, slides) $\to$ **OCR-diff & slide transition chunks** (content-change driven).
  3. `sports_action` (e.g. football, athletics) $\to$ **Short fixed windows (2–5s)** (high motion, event-dense).
  4. `gameplay` (e.g. CS:GO, Minecraft) $\to$ **HUD / state-change chunks** (action-conditioned).
  5. `performance_stage` (e.g. concerts, theater) $\to$ **Audio-visual beat / scene boundary chunks**.
  6. `egocentric_handheld` (e.g. vlogs, GoPro) $\to$ **Activity segment chunks** (camera-motion driven).
  7. `news_documentary` (e.g. news reports, interviews + B-roll) $\to$ **Shot-boundary & speaker-turn chunks**.
  8. `film_ad_animation` (e.g. trailers, movies, cartoons) $\to$ **Hard cut & narrative scene chunks**.
  9. `static_scene` (e.g. surveillance, nature cam) $\to$ **Motion-triggered chunks** (0 videos in sample).

---

## 2. Pipeline Architecture & Feature Engineering
```
Raw Video (.mp4)
      │
      ▼ (PyAV sparse keyframe decode, ~150 ms)
8 Uniform Keyframes (224x224 RGB)
      │
      ▼ (Frozen PE-Core-B/16 image encoder, ~60 ms, fp16)
8 Normalized Frame Embeddings (D = 768)
      │
      ▼ (Mean Pooling + L2 Normalization)
Single Video Embedding v (D = 768)
      ├──► Zero-Shot Classification: Cosine similarity vs. Prompt-Ensembled Class Embeddings
      └──► Linear Probe Classification: Logistic Regression head (L2-regularized)
            │
            ▼
Output: Predicted Class + Downstream Chunking Strategy + Confidence
```
- **Why Sparse Keyframe Decode (PyAV)**: Decoding 8 uniform keyframes takes ~150 ms instead of ~3,500 ms for a full decode (a 23x speedup). 8 frames provide sufficient temporal context without redundant intra-shot frames.
- **Why PE-Core-B/16 (Personalized Embedding / Pretrained Vision-Language)**:
  - Specifically pretrained with video-caption datasets (Kinetics-400 zero-shot acc: 65.6%).
  - Compact: ~86M parameters (~170 MB fp16 weights), fits comfortably inside 1 GB VRAM (suitable for edge or cost-efficient cloud inference).
  - Outperformed MobileCLIP2 (S0/S2/B), SigLIP2-B, and heavy VLMs on the accuracy-vs-latency Pareto front.

---

## 3. Quantitative Results & Dev/Test Split Protocol
*Cite these numbers from `docs/RESULTS.md`:*
- **Dev / Test Split**: 60 dev / 30 test (stratified by duration: 10 short, 10 medium, 10 long).
- **Zero-Shot Performance**:
  - Full dataset (90 videos): **Accuracy 0.767** [95% CI: 0.68, 0.86], **Macro-F1 0.789** [0.67, 0.86].
  - Dev split (60 videos): **0.833 / 0.859** (optimistic: class prompts were iterated on dev).
  - Test split (30 videos - strictly held out): **0.633 / 0.560** (the honest generalization benchmark).
- **Linear Probe Performance**:
  - 4-fold cross-validation on all 90: **Accuracy 0.744, Macro-F1 0.767**.
  - Fitted on Dev (60), evaluated on Test (30): **Accuracy 0.667, Macro-F1 0.608**.
- **Class-Level Breakdown (Zero-Shot Correct / Total)**:
  - Strong classes: `sports_action` (15/15, 100%), `performance_stage` (6/6, 100%), `screen_or_slides` (8/9, 89%), `gameplay` (3/4, 75%).
  - Hard / Ambiguous classes: `talking_head` (4/9, 44%) and `news_documentary` (14/21, 67%), frequently confused because news documentaries contain talking-head interview segments.

---

## 4. Custom Metric: Chunking-Cost-Weighted Error
- **The Concept**: Standard accuracy treats all misclassifications equally. But in a downstream indexing pipeline:
  - Misclassifying `talking_head` as `news_documentary` is cheap (both extract transcript and shot chunks).
  - Misclassifying `screen_or_slides` as `sports_action` is disastrously expensive (it applies dense 2-second fixed windows and runs expensive VLM passes on static slide text, missing slide OCR transitions).
- **Cost Matrix $C(y_{\text{true}}, \hat{y})$**:
  - Penalizes severe mismatch between content type and chunking strategy.
  - Weighted loss: $\mathcal{L}_{\text{chunk}} = \frac{1}{N} \sum C(y_i, \hat{y}_i)$.

---

## 5. Production Deployment Architecture & Cost
- **Asynchronous Ingestion Architecture**:
  ```
  S3 / Object Store (Video Upload Event)
        │
        ▼
  SQS / Kafka Ingestion Queue
        │
        ▼
  CPU Worker Pool (FFmpeg/PyAV keyframe seek & decode, 8 frames in ~150ms)
        │
        ▼
  GPU Batch Worker Pool (Batched PE-Core-B/16 inference, B=32, ~4ms/video amortized)
        │
        ▼
  Strategy Router ──► [ASR Chunker / OCR Slide Chunker / Dense Window Chunker]
        │
        ▼
  Vector Database / Index Builder
  ```
- **Throughput & Cost Estimation per 1,000 Videos**:
  - Total latency per video: ~210 ms (150 ms CPU decode + 60 ms GPU embedding).
  - GPU compute: 1,000 videos $\times$ 60 ms = 60 GPU-seconds $\approx 0.017$ GPU-hours.
  - On an AWS `g4dn.xlarge` (T4 GPU, \$0.526/hr): GPU cost $\approx \$0.009$ per 1k videos.
  - CPU compute: ~0.042 CPU-hours $\approx \$0.015$ per 1k videos.
  - **Total estimated serving cost: $\approx \$0.024$ per 1,000 videos processed.**

---

## 6. Honest Limitations & Failure Modes
1. **AI-Assisted Ground Truth**: Labels in `labels/chunking_labels.csv` were assigned by an AI assistant inspecting 8-frame contact sheets based on written rules (`docs/labelling_guide.md`); they lack full human expert consensus.
2. **Small Test Split ($N=30$)**: While bootstrap 95% confidence intervals are reported, 30 videos mean a single error swings accuracy by 3.3%.
3. **Multi-Modal Ambiguity**: Short clips with mixed modalities (e.g. an interview interspersed with video clips) span both `talking_head` and `news_documentary`, suggesting soft multi-label assignment would be more suitable than hard single-class argmax.
