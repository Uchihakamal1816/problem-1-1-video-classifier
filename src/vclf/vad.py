"""Voice-activity detection (VAD) on a video's audio track.

Used by the speech-led chunker: speech pauses are the natural places to cut. "Auto" means the
pipeline decides per video whether the audio is usable: no audio track, or too little speech,
and the caller falls back to a visual/fixed-window strategy.

Detector: Silero VAD (small jit model, CPU). If it cannot be loaded, a simple energy detector
is used instead so the pipeline never hard-fails on a missing dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np

SR = 16000


@dataclass
class SpeechInfo:
    duration: float  # seconds of audio decoded
    segments: list[tuple[float, float]] = field(default_factory=list)  # speech (start, end), seconds
    detector: str = "none"  # "silero" | "energy" | "none"

    @property
    def speech_ratio(self) -> float:
        return sum(e - s for s, e in self.segments) / self.duration if self.duration > 0 else 0.0

    def pauses(self, min_pause: float = 0.5) -> list[tuple[float, float]]:
        """Gaps between speech segments of at least min_pause seconds (start, end)."""
        out = []
        for (_, e0), (s1, _) in zip(self.segments, self.segments[1:]):
            if s1 - e0 >= min_pause:
                out.append((e0, s1))
        return out

    def in_speech(self, t: float) -> bool:
        return any(s <= t <= e for s, e in self.segments)


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray | None:
    """Mono float32 waveform at `sr`, or None if the file has no audio stream."""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        rs = av.AudioResampler(format="s16", layout="mono", rate=sr)
        chunks = []
        for frame in c.decode(audio=0):
            for f in rs.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in rs.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return None
    return np.concatenate(chunks).astype(np.float32) / 32768.0


_silero = None


def _load_silero():
    global _silero
    if _silero is None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(4)  # keep the laptop responsive
        _silero = load_silero_vad()
    return _silero


def energy_vad(wav: np.ndarray, sr: int = SR, frame: float = 0.03, min_speech: float = 0.25, min_gap: float = 0.1) -> list[tuple[float, float]]:
    """Fallback: frames whose RMS is well above the clip's noise floor count as speech."""
    n = int(frame * sr)
    k = len(wav) // n
    if k == 0:
        return []
    rms = np.sqrt((wav[: k * n].reshape(k, n) ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    floor = np.percentile(db, 10)
    active = db > max(floor + 12, -50)
    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        if not a and start is not None:
            segs.append((start * frame, i * frame))
            start = None
    if start is not None:
        segs.append((start * frame, k * frame))
    return _clean(segs, min_speech, min_gap)


def _clean(segs: list[tuple[float, float]], min_speech: float, min_gap: float) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_speech]


def detect_speech(path: str | Path, wav: np.ndarray | None = None) -> SpeechInfo:
    """Speech segments of a video file. `wav` can be passed to reuse an already decoded track."""
    if wav is None:
        wav = load_audio(path)
    if wav is None or len(wav) < SR // 2:
        return SpeechInfo(duration=0.0 if wav is None else len(wav) / SR)
    duration = len(wav) / SR
    try:
        import torch
        from silero_vad import get_speech_timestamps

        ts = get_speech_timestamps(
            torch.from_numpy(wav), _load_silero(), sampling_rate=SR, return_seconds=True,
            min_speech_duration_ms=250, min_silence_duration_ms=100, speech_pad_ms=30,
        )
        return SpeechInfo(duration, [(t["start"], t["end"]) for t in ts], "silero")
    except Exception:
        return SpeechInfo(duration, energy_vad(wav), "energy")


def quiet_gaps(wav: np.ndarray, sr: int = SR, min_gap: float = 1.0, frame: float = 0.05) -> list[tuple[float, float]]:
    """Stretches where the audio level drops to the clip's low percentile: used for stage acts,
    where the break between acts is quiet (applause fading, silence) rather than a speech pause."""
    n = int(frame * sr)
    k = len(wav) // n
    if k == 0:
        return []
    rms = np.sqrt((wav[: k * n].reshape(k, n) ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    quiet = db <= np.percentile(db, 15)
    out, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        if not q and start is not None:
            if (i - start) * frame >= min_gap:
                out.append((start * frame, i * frame))
            start = None
    if start is not None and (k - start) * frame >= min_gap:
        out.append((start * frame, k * frame))
    return out
