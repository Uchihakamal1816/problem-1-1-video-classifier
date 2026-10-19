"""Stage A: container + compressed-stream features. No pixel is decoded.

We only demux packets (read headers/sizes), in a few fixed-length windows spread
over the video, so cost is constant regardless of video length.

Why these features carry signal about video type:
  - keyframe interval irregularity: encoders insert extra keyframes at scene cuts,
    so edited content (news, film, sports broadcast) has irregular, frequent
    keyframes; static or single-shot content (talks, vlogs) has a regular GOP.
  - packet size statistics: in inter-coded video, P/B packet size grows with motion
    and texture change -> a free motion-energy proxy.
  - resolution / fps / bitrate / audio layout: production-pipeline fingerprints
    (broadcast 25/50 fps, phone vertical video, mono speech audio, ...).
"""
from __future__ import annotations

import time
from pathlib import Path

import av
import numpy as np

FEATURE_NAMES = [
    "log_duration", "fps", "log_pixels", "aspect", "log_bitrate", "bits_per_pixel",
    "kf_per_min", "kf_interval_cv", "kf_interval_min_s",
    "pkt_log_mean", "pkt_cv", "pkt_p90_over_median", "nonkey_pkt_log_mean", "pkt_size_autocorr",
    "has_audio", "audio_channels", "audio_log_bitrate", "audio_rate_khz",
]


def _windows(duration: float, n: int, length: float) -> list[tuple[float, float]]:
    if duration <= n * length:
        return [(0.0, duration)]
    step = duration / n
    return [(step * (i + 0.5) - length / 2, step * (i + 0.5) + length / 2) for i in range(n)]


def extract_meta(path: str | Path, n_windows: int = 6, window_s: float = 20.0) -> tuple[np.ndarray, float]:
    """Returns (feature vector aligned with FEATURE_NAMES, wall-time ms)."""
    t0 = time.perf_counter()
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        tb = float(v.time_base)
        duration = float(v.duration * v.time_base) if v.duration else (c.duration or 0) / av.time_base
        fps = float(v.average_rate or 0)
        w, h = v.codec_context.width, v.codec_context.height
        bitrate = float(c.bit_rate or 0)

        sizes, key_t, nonkey = [], [], []
        for start, end in _windows(duration, n_windows, window_s):
            c.seek(int(max(0.0, start) / tb), stream=v, backward=True, any_frame=False)
            for p in c.demux(v):
                if p.size == 0 or p.pts is None:
                    continue
                t = p.pts * tb
                if t > end:
                    break
                if t < start:
                    continue
                sizes.append(p.size)
                if p.is_keyframe:
                    key_t.append(t)
                else:
                    nonkey.append(p.size)

        a = c.streams.audio[0] if c.streams.audio else None
        audio = [1.0, float(a.channels or 0), np.log1p(float(a.bit_rate or 0)), float(a.rate or 0) / 1000] if a else [0.0, 0.0, 0.0, 0.0]

    sizes = np.asarray(sizes, dtype=float) if sizes else np.ones(2)
    covered = max(1e-6, min(duration, n_windows * window_s) / 60)
    gaps = np.diff(sorted(key_t)) if len(key_t) > 1 else np.array([duration or 1.0])
    gaps = gaps[gaps > 0] if (gaps > 0).any() else np.array([1.0])
    ac = float(np.corrcoef(sizes[:-1], sizes[1:])[0, 1]) if len(sizes) > 2 and sizes.std() > 0 else 0.0

    feats = [
        np.log1p(duration), fps, np.log1p(w * h), w / max(h, 1), np.log1p(bitrate),
        bitrate / max(w * h * max(fps, 1), 1),
        len(key_t) / covered, float(gaps.std() / gaps.mean()), float(gaps.min()),
        float(np.log1p(sizes.mean())), float(sizes.std() / sizes.mean()),
        float(np.percentile(sizes, 90) / max(np.median(sizes), 1)),
        float(np.log1p(np.mean(nonkey))) if nonkey else 0.0, ac,
        *audio,
    ]
    return np.nan_to_num(np.asarray(feats, dtype=np.float32)), (time.perf_counter() - t0) * 1e3
