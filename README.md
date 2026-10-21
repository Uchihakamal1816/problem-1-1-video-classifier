<div align="center">

![Adaptive Multimodal Video Chunking](docs/banner_task1.svg)

# Adaptive Multimodal Video Classifier for Semantic Chunking
**Author:** Sai Kamal Nannuri (`Uchihakamal1816`) • **Track:** Part 1, Problem 1.1

![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Encoder-PE--Core--B%2F16%20(94M)-indigo.svg)
![Zero-shot accuracy, all 90](https://img.shields.io/badge/Zero--shot%20acc.%20(all%2090)-84.4%25%20%5B0.77%2C%200.91%5D-brightgreen.svg)
![Zero-shot accuracy, test 30](https://img.shields.io/badge/Zero--shot%20acc.%20(test%2030)-73.3%25%20%5B0.57%2C%200.87%5D-yellowgreen.svg)
![Inference Latency](https://img.shields.io/badge/Keyframe%20Encode-66ms%20(p90%2069ms)-blue.svg)
![Cohen Kappa](https://img.shields.io/badge/Human--AI%20Kappa-κ%20%3D%200.893-purple.svg)
![Tests](https://img.shields.io/badge/Tests-Passing-success.svg)

[📖 Read the Full Technical Write-up (docs/README.md)](docs/README.md) • [📊 Detailed Numerical Results (docs/result.md)](docs/result.md) • [🖼️ Visual Contact Sheets (docs/GALLERY.md)](docs/GALLERY.md)

</div>

---

## Executive Summary

Standard video indexing and multimodal RAG systems slice videos using rigid, uniform 10-second windows. This one-size-fits-all approach truncates speech mid-sentence (on our speech-led videos, **66% of cuts from fixed windows of the same average length, ~41 s, land inside active speech**) and breaks cinematic continuity.

This repository provides an ultra-lightweight, 2-stage adaptive video classification and chunking pipeline:
1. **Classifier**: A frozen **PE-Core-B/16** vision-language encoder processes 8 sparse keyframes in **~66 ms** (<900 MiB VRAM), classifying videos into **5 major chunking classes** with **84.4% zero-shot accuracy** (dev: 90.0%, test: 73.3%, linear probe: 81.1%).
2. **Dynamic Chunking Engine**: Dynamically routes videos to class-specific chunking strategies:
   - **`speech_led`** (39 videos): **Silero Voice Activity Detection** cuts at speech pauses $\ge 0.5$s, slashing cuts inside speech to **18%**.
   - **`sports_gameplay`** (19 videos): Fixed 8s rolling windows (2s overlap, 3 fps).
   - **`film_ad_animation`** (16 videos): Shot/scene cut detection via keyframe color histogram distance.
   - **`egocentric_handheld`** (10 videos): Feature embedding drift detection every 3s.
   - **`performance_stage`** (6 videos): Audio quiet gaps $\ge 1$s combined with stage lighting cuts.

---

## System Architecture

<div align="center">

![Architecture Diagram](docs/architecture.svg)
*(Figure 1: End-to-end architecture from sparse keyframe decode to class-specific multimodal chunking. Editable Draw.io source: [`docs/architecture.drawio`](docs/architecture.drawio))*

</div>

---

## Key Results & Trade-Offs

- **Chosen Encoder**: Compared 7 vision encoders. `PE-Core-B/16` achieves the accuracy ceiling (81.1% probe CV) at only **59 ms** encode time (median of the 7-encoder benchmark runs; 66 ms in a separate live measurement). Massive models like `Qwen3-VL-2B` are **11x slower** (661 ms) with no statistical gain.
- **Human Label Validation**: A human labeller checked all 90 videos (not blind: the sheet showed the AI labels and the predictions), achieving **92.2% raw agreement** and **$\kappa = 0.893$ Cohen's kappa** against AI labels.
- **Custom Metric (Chunking Regret)**: We formulated a regret metric $\mathcal{R}(\hat{y}, y)$ pricing misclassifications by how far apart the two chunking strategies are (frames per minute and cut signal). Zero-shot achieves **0.084 regret** (Skill score **0.81** vs. majority baseline).

---

## Quickstart & Reproduction

The complete evaluation and chunking pipeline runs end-to-end via `run.yaml`:

```bash
# 1. Setup environment and download 10% VideoMME dataset (11.2 GB)
pip install -r requirements.txt
python scripts/download_data.py --out data/videomme

# 2. Extract sparse keyframes and cache PE-Core-B/16 embeddings
python src/main.py embed

# 3. Evaluate zero-shot prompts and linear probe
python src/main.py eval

# 4. Generate side-by-side visual contact sheet gallery
python src/main.py gallery

# 5. Evaluate VAD-driven chunking on speech videos
python src/main.py chunk-eval --classes speech_led

# 6. Verify human agreement & compute trade-off table
python scripts/agreement.py
python scripts/tradeoff.py

# 7. Predict and plan chunks for individual videos
python src/main.py predict --chunks data/videomme/videos/YPaLGP_xr-w.mp4

# 8. Run test suite
python -m pytest -q tests
```

---

## Repository Structure

```text
problem-1-1-video-classifier/
├── configs/
│   └── chunking_major.yaml     # 5 major class definitions & chunking parameters
├── docs/
│   ├── README.md               # Technical write-up
│   ├── result.md               # Detailed evaluation report & metrics
│   ├── GALLERY.md              # Visual contact sheets for all 90 videos
│   ├── architecture.svg        # Architecture diagram (SVG)
│   ├── architecture.drawio     # Editable Draw.io diagram source
│   └── banner_task1.svg        # Animated pipeline banner
├── labels/
│   ├── chunking_labels_major.csv # Ground-truth labels for all 90 videos
│   ├── human_labels_major.csv    # Human check vs AI labels vs predictions
│   └── split.csv                 # Stratified 60-dev / 30-test splits
├── scripts/
│   ├── download_data.py        # Idempotent VideoMME downloader
│   ├── agreement.py            # Cohen's kappa & confusion matrices
│   └── tradeoff.py             # Accuracy / latency / size / regret table
├── src/
│   ├── main.py                 # CLI entrypoint (embed, eval, chunk-eval, predict)
│   └── vclf/                   # Core modular library
│       ├── frames.py           # Sparse keyframe extraction via PyAV
│       ├── models.py           # OpenCLIP PE-Core-B/16 wrapper
│       ├── embed.py            # decode + embed + cache
│       ├── chunking.py         # Multi-strategy segmenter (VAD, cuts, drift)
│       ├── vad.py              # Silero VAD pause detector
│       └── metrics.py          # Chunking regret & calibration
├── tests/                      # Unit & integration test suite
└── run.yaml                    # Automated evaluation contract
```
