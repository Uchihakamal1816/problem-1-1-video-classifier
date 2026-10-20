"""Speech-density features from subtitle (.srt) files.

Why: talking heads, lectures and screen tutorials are wall-to-wall speech; sports,
gameplay and scenic footage are mostly not. Frame embeddings can't hear, so a cheap
speech signal complements them. In deployment the .srt would be replaced by a voice-
activity detector or tiny ASR; on VideoMME the provided subtitles stand in for it.

Features (aligned with SPEECH_FEATURES):
  has_subs        1 if a subtitle file exists
  words_per_min   unique caption words / video minutes
  speech_coverage fraction of the video covered by the union of caption intervals
Caveat: no subtitle file != no speech (12/90 VideoMME videos simply have none).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

SPEECH_FEATURES = ["has_subs", "words_per_min", "speech_coverage"]

_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_TAG = re.compile(r"<[^>]+>")


def _secs(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(text: str) -> tuple[list[tuple[float, float]], list[str]]:
    """Returns (intervals, caption lines), tags stripped, consecutive duplicate lines removed
    (rolling auto-captions repeat the previous line)."""
    intervals, lines, last = [], [], None
    for block in re.split(r"\n\s*\n", text.strip()):
        m = _TIME.search(block)
        if not m:
            continue
        g = m.groups()
        intervals.append((_secs(*g[:4]), _secs(*g[4:])))
        for ln in block[m.end():].splitlines():
            ln = _TAG.sub("", ln).strip()
            if ln and ln != last:
                lines.append(ln)
                last = ln
    return intervals, lines


def union_length(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def speech_features(srt_path: str | Path, duration_s: float) -> np.ndarray:
    p = Path(srt_path)
    if not p.exists() or duration_s <= 0:
        return np.zeros(len(SPEECH_FEATURES), dtype=np.float32)
    intervals, lines = parse_srt(p.read_text(errors="ignore"))
    words = sum(len(ln.split()) for ln in lines)
    cov = min(1.0, union_length(intervals) / duration_s)
    return np.array([1.0, words / (duration_s / 60), cov], dtype=np.float32)
