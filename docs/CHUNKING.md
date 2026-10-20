# Per-class chunking, with automatic VAD

Technical notes on what the code does. Not the write-up: that has to be in your own words.

## Method

1. The classifier (PE-Core-B/16, 8 frames, zero-shot) picks one of 5 major classes.
2. The class selects a strategy from `configs/chunking_major.yaml`. Every strategy is a cut-point source plus one shared segmenter (`src/vclf/chunking.py`): cut at the strongest candidate between `min_len` and `max_len` after the chunk start; if there is none, cut at `max_len` ("forced"). `overlap` extends the next chunk backwards.
3. Frames per chunk = `fps` x chunk length, capped (`max_frames`).

| Class | Cut-point source | Chunk length | Overlap | Frames |
|---|---|---|---|---|
| speech_led | **VAD pauses** (visual cut on a pause adds weight; a visual cut away from a pause is a last resort) | 20-60 s | 1 s | 0.5 fps |
| sports_gameplay | fixed windows | 8 s | 2 s | 3 fps |
| film_ad_animation | shot cuts | 8-30 s | 0 | 1 fps |
| egocentric_handheld | embedding drift (PE-Core-B, a sample every 3 s) | 10-20 s | 2 s | 1 fps |
| performance_stage | quiet audio gaps + shot cuts | 20-30 s | 0 | 1 fps |

## Auto-VAD (`src/vclf/vad.py`)

- Audio is decoded to 16 kHz mono with PyAV; **Silero VAD** (small jit model, CPU) gives speech segments. If Silero cannot load, an energy detector takes over, so the pipeline does not fail on the dependency.
- Pauses = gaps between speech segments of at least 0.5 s. Pause score = its length (capped at 3 s), +1 if a visual cut lies on it.
- "Auto" = the usability check per video. If the speech ratio is below 0.15 (or there is no audio track), the speech strategy is dropped and the class's `fallback` strategy (shot cuts) is used. The plan records which strategy was actually applied and why.
- Results are cached per video in `results/cache/vad/`.

## What was measured (`python src/main.py chunk-eval`, outputs in `results/chunking*/`)

There are no ground-truth chunk boundaries in the data, so these are properties of the plans, not accuracy.

| Class (n videos) | Mean speech ratio | Chunks / video | Median chunk | Forced cuts | Cuts inside speech | Same-length fixed windows |
|---|---|---|---|---|---|---|
| speech_led (39) | **0.75** | 25.1 | 41 s | 2% | **18%** | 66% |
| film_ad_animation (16) | 0.32 | 25.5 | 23 s | 23% | n/a | n/a |
| egocentric_handheld (10) | 0.40 | 69.4 | 17 s | 9% | n/a | n/a |
| performance_stage (6) | 0.37 | 52.8 | 30 s | 47% | n/a | n/a |
| sports_gameplay (19) | 0.45 | 227.4 | 8 s | 0% | n/a | n/a |

Rows other than speech_led come from the first full run (their code is unchanged since); "cuts inside speech" is only meaningful for the speech-led strategy.

- **Speech ratio supports the routing:** speech_led videos are 75% speech, the others 32-45%.
- **Cuts inside speech:** 18% for the VAD chunker against 66% for fixed windows of the same length. Remaining cases: forced cuts (2%), the 3 videos that fell back to shot cuts, and visual cuts used when a window had no pause.
- **Caveat on that number:** the speech/non-speech decision comes from the same Silero detector that placed the cuts, so it measures how well the chunker avoids what the detector calls speech, not how correct the detector is. No human check of the pauses was done.
- **Tuned after looking:** the first run gave 27% cuts inside speech because weak visual cuts outranked short pauses. I changed the scoring (pauses first) after seeing that, then reran only speech_led (27% -> 18%). The thresholds (0.5 s pause, 0.15 speech ratio, 0.4 shot-cut threshold, lengths) are design choices, not fitted.
- **Weak spots:** forced cuts are high for performance_stage (47%) and film_ad_animation (23%) because shot cuts come from keyframes only (fast, but sparse on long-GOP videos). sports_gameplay produces ~227 chunks per video at 8 s, which is a real downstream cost.
- Not verified: the drift chunker on the egocentric videos has run but its cut points were not inspected by eye.
