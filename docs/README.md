# Video classifier for chunking

Sai Kamal Nannuri (Uchihakamal1816) | Task 1, Video Classifier

How to use this file: every line starting with `TYPE:` is a gap for you to write in your own words (the keywords after it are reminders, not text to paste). Delete the keywords once you have written the paragraph. Tables are numbers from the repo; check them against `docs/result.md`. Target: 2 pages.

## 1. Problem

> TYPE: 2-3 sentences. Why the best way to chunk a video depends on what kind of video it is; what the classifier decides; what "lightweight and fast" means here.
> Keywords: video index, chunking strategy per video type, fixed windows cut speech mid-sentence, classifier picks the strategy, lightweight.
>
> Your line from the README, to reuse or replace: "Our method classifies videos by utilizing Encoders and chunk according to speech, frame continuity and static window frame."

## 2. Classes and what each one gets

| Class | Videos | Cut points | Chunk length |
|---|---|---|---|
| speech_led | 39 | speech pauses (Silero VAD, pause >= 0.5 s) | 20-60 s |
| sports_gameplay | 19 | fixed windows, 2 s overlap | 8 s |
| film_ad_animation | 16 | shot / scene cuts | 8-30 s |
| egocentric_handheld | 10 | embedding drift, sampled every 3 s | 10-20 s |
| performance_stage | 6 | quiet audio gaps + shot cuts | 20-30 s |

> TYPE: why these 5 classes. 
> Keywords: merged 8 fine classes into 5 because they get the same chunking; decided on dev videos only; no wildlife / fixed-camera class because no such videos in the 90; speech_led vs film_ad_animation is the main confusion.

## 3. Pipeline and feature engineering

> DRAW: one draw.io diagram here (decode -> encode -> classify -> route -> chunk). Save it as `docs/diagram.drawio` and export a PNG.

> TYPE: the pipeline in your words, one paragraph, then the features.
> Keywords (pipeline): 8 sparse keyframes with PyAV (about 150 ms, no full decode), frozen PE-Core-B/16 image tower (94M, fp16), mean of the 8 frame embeddings, L2 norm, cosine to class prompts (zero-shot) or logistic regression (probe), route to the class strategy.
> Keywords (feature engineering): which frames and why 8; why mean-pool; prompt ensemble per class; audio-side features for chunking (VAD speech ratio, quiet gaps); fallback when there is no audio.

## 4. Evaluation: metrics and criteria

| Setup | Videos | Accuracy [95% CI] | Macro-F1 |
|---|---|---|---|
| Zero-shot, all | 90 | 0.844 [0.77, 0.91] | 0.843 |
| Zero-shot, dev | 60 | 0.900 [0.82, 0.97] | 0.897 |
| Zero-shot, test | 30 | 0.733 [0.57, 0.87] | 0.757 |
| Linear probe, 5-fold CV, all | 90 | 0.811 [0.73, 0.89] | 0.820 |
| Probe fit on dev, scored on test | 30 | 0.867 [0.73, 0.97] | 0.876 |

Majority-class baseline: 0.43.

> TYPE: the metrics you chose and the pass criteria.
> Keywords: accuracy, macro-F1, bootstrap CI over videos, dev/test split with prompts tuned on dev only; chunking regret (cost of a wrong class = how different the two strategies are: frames per minute and cut signal; zero-shot regret 0.084, skill 0.81 vs always-majority); calibration (ECE 0.039); what you call good enough and why.

> TYPE: how you checked the labels.
> Keywords: labels first assigned by AI from contact sheets, then you checked all 90; agreement 92.2%, kappa 0.893; you saw the AI labels (not blind); 7 disagreements (5 speech vs film).

## 5. Accuracy, latency, size

| Encoder | Image params | Encode ms (8 frames) | Probe accuracy |
|---|---|---|---|
| MobileCLIP2-S0 | 11.4M | 42 | 0.756 |
| MobileCLIP2-S2 | 35.7M | 87 | 0.789 |
| MobileCLIP2-B | 86.3M | 50 | 0.778 |
| SigLIP2-B/16 | 92.9M | 53 | 0.789 |
| PE-Core-B/16 (chosen) | 93.7M | 59 | 0.811 |
| PE-Core-L/14 | 317.2M | 417 | 0.811 |
| Qwen3-VL-Embedding-2B | 2127.5M | 661 | 0.811 |

> TYPE: why PE-Core-B/16.
> Keywords: same accuracy as the 7-11x slower models; MobileCLIP2-S0 is 8x smaller but lower accuracy (inside the interval); 899 MiB GPU; live encode 66 ms (the table's 59 ms is from the benchmark runs); latencies are rough, separate runs.

## 6. Deployment (on paper)

> TYPE: how you would run this at scale.
> Keywords: per video about 150 ms decode + 66 ms encode (my estimate: roughly 10-18k videos per hour per GPU if run one after another, more if decode and encode overlap); decode on CPU workers, encode on GPU in batches; cache embeddings; VAD about 77x real time and shot detection about 486x real time on CPU, run only for the classes that need them; CPU fallback; routing table in a config file (`configs/chunking_major.yaml`); monitoring (class mix, confidence / calibration, share of forced cuts); when to relabel or retrain; rollback = fixed windows.

## 7. Limits

> TYPE: what could be wrong with these numbers.
> Keywords: only 90 videos, so wide intervals; test split looked at 5 times (see `results/prompt_eval/log.jsonl`); 5 classes is an easier task than 8 (8-class zero-shot test was 0.633); labels not blind; chunk boundaries have no ground truth, so chunking quality is only measured by cuts inside speech (18% vs 66% for fixed windows of the same average length, same detector that placed the cuts); no wildlife class.

## Files

- `docs/result.md`: all numbers and caveats.
- `docs/GALLERY.md`: two frames, ground truth and prediction for every video.
- `run.yaml`: the commands that reproduce everything.
