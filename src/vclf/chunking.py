"""Per-class chunking: turn a video into time chunks using the strategy of its predicted class.

A strategy is a dict from the class config (`type` + parameters). Types:
  speech_pauses  VAD pauses (+ visual cuts) as cut points; auto-falls back when there is no usable speech
  scene_cuts     shot / scene changes as cut points
  drift          cut where the frame embeddings drift away from the current chunk (needs an embedder)
  audio_gaps     quiet stretches of the audio (+ visual cuts) as cut points
  fixed          fixed windows with overlap

All cut-point types share one segmenter: cut at the strongest candidate between min_len and
max_len after the chunk start; if none exists, cut at max_len ("forced"). Overlap extends the
next chunk backwards, so an event on a boundary appears whole in at least one chunk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import av
import numpy as np

from . import vad


@dataclass
class Chunk:
    start: float
    end: float
    reason: str  # why the chunk ENDS here: pause | scene | gap | drift | forced | fixed | end
    n_frames: int = 1

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class ChunkPlan:
    chunks: list[Chunk]
    used: str  # strategy type actually applied (differs from the requested one after a fallback)
    notes: list[str] = field(default_factory=list)

    def _with_note(self, notes: list[str]) -> "ChunkPlan":
        self.notes = notes + self.notes
        return self


# --------------------------------------------------------------------------- cut-point finders
def video_duration(path: str | Path) -> float:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        if s.duration is not None and s.time_base is not None:
            return float(s.duration * s.time_base)
        return c.duration / av.time_base if c.duration else 0.0


def scene_cuts(path: str | Path, threshold: float = 0.4) -> list[tuple[float, float]]:
    """Visual cuts (time, strength 0..1) from decoded keyframes only: grey-level histogram
    distance between consecutive keyframes. Fast on long videos; time resolution = keyframe gap."""
    cuts, prev = [], None
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        tb = s.time_base
        for f in c.decode(s):
            if f.pts is None:
                continue
            g = f.reformat(width=64, height=36, format="gray").to_ndarray()
            h = np.bincount((g // 8).ravel(), minlength=32).astype(np.float32)
            h /= h.sum()
            if prev is not None:
                d = 0.5 * float(np.abs(h - prev).sum())
                if d >= threshold:
                    cuts.append((float(f.pts * tb), d))
            prev = h
    return cuts


def drift_candidates(times: np.ndarray, emb: np.ndarray, window: int = 3, min_drop: float = 0.06) -> list[tuple[float, float]]:
    """Cut candidates where a sample is less similar to the mean of the preceding `window`
    samples than the local norm. Score = similarity drop. emb must be L2-normalised (n, d)."""
    out = []
    for i in range(window, len(emb)):
        ref = emb[i - window : i].mean(axis=0)
        ref /= np.linalg.norm(ref) + 1e-9
        drop = 1.0 - float(emb[i] @ ref)
        if drop >= min_drop:
            out.append((float(times[i]), drop))
    return out


# --------------------------------------------------------------------------- segmenter
def fixed_windows(duration: float, length: float, overlap: float = 0.0) -> list[Chunk]:
    step = max(length - overlap, 1e-3)
    out, t = [], 0.0
    while t < duration - 1e-6:
        end = min(t + length, duration)
        out.append(Chunk(t, end, "fixed" if end < duration else "end"))
        if end >= duration:
            break
        t += step
    return out


def segment(duration: float, cands: list[tuple[float, float, str]], min_len: float, max_len: float, overlap: float = 0.0) -> list[Chunk]:
    """cands: (time, score, kind). Greedy left-to-right cut at the best candidate in [pos+min_len, pos+max_len]."""
    cands = sorted(cands)
    cuts: list[tuple[float, str]] = []
    pos = 0.0
    while duration - pos > max_len:
        window = [c for c in cands if pos + min_len <= c[0] <= pos + max_len]
        if window:
            t, _, kind = max(window, key=lambda c: (c[1], -c[0]))  # strongest; earlier wins ties
            cuts.append((t, kind))
            pos = t
        else:
            pos += max_len
            cuts.append((pos, "forced"))
    bounds = [0.0] + [t for t, _ in cuts] + [duration]
    reasons = [k for _, k in cuts] + ["end"]
    chunks = [Chunk(max(0.0, bounds[i] - (overlap if i else 0.0)), bounds[i + 1], reasons[i]) for i in range(len(bounds) - 1)]
    if len(chunks) > 1 and chunks[-1].end - bounds[-2] < min_len / 2:  # tiny tail: merge into the previous chunk
        chunks[-2].end = chunks[-1].end
        chunks[-2].reason = "end"
        chunks.pop()
    return chunks


# --------------------------------------------------------------------------- dispatcher
def _set_frames(chunks: list[Chunk], fps: float, max_frames: int) -> list[Chunk]:
    for c in chunks:
        c.n_frames = int(np.clip(round(c.length * fps), 1, max_frames))
    return chunks


def plan_chunks(
    path: str | Path,
    strategy: dict,
    speech: vad.SpeechInfo | None = None,
    wav: np.ndarray | None = None,
    embed_fn: Callable[[list[float]], np.ndarray] | None = None,
) -> ChunkPlan:
    """Chunk one video with a class strategy. `speech`/`wav` can be passed in to reuse cached audio work;
    `embed_fn(times) -> (n, d) L2-normalised embeddings` enables the drift type."""
    t = strategy["type"]
    duration = video_duration(path)
    lo, hi = strategy.get("min_len", 10.0), strategy.get("max_len", 30.0)
    ov = strategy.get("overlap", 0.0)
    notes: list[str] = []
    scene_thr = strategy.get("scene_cut_threshold")
    visual = [(c, s, "scene") for c, s in scene_cuts(path, scene_thr)] if scene_thr else []
    used, cands = t, None

    if t == "speech_pauses":
        speech = speech or vad.detect_speech(path, wav)
        if speech.speech_ratio < strategy.get("min_speech_ratio", 0.15):
            notes.append(f"auto-VAD: speech ratio {speech.speech_ratio:.2f} below threshold ({speech.detector}); using fallback")
            return plan_chunks(path, strategy["fallback"], speech, wav, embed_fn)._with_note(notes)
        # Pauses are the preferred cut: score = pause length (capped at 3 s), +1 if a visual cut sits on it.
        # A visual cut away from any pause is a last resort (scored below the shortest pause), so we do not cut mid-sentence.
        pauses = speech.pauses(strategy.get("min_pause", 0.5))
        vis_t = np.array([v[0] for v in visual])
        cands = [((a + b) / 2, min(b - a, 3.0) + (1.0 if len(vis_t) and np.any((vis_t >= a - 1.0) & (vis_t <= b + 1.0)) else 0.0), "pause")
                 for a, b in pauses]
        cands += [(v, 0.25 * s, "scene") for v, s, _ in visual]
        notes.append(f"auto-VAD ({speech.detector}): speech ratio {speech.speech_ratio:.2f}, {len(pauses)} usable pauses")
    elif t == "scene_cuts":
        cands = visual or [(c, s, "scene") for c, s in scene_cuts(path, strategy.get("scene_cut_threshold", 0.4))]
    elif t == "audio_gaps":
        wav = wav if wav is not None else vad.load_audio(path)
        if wav is None:
            notes.append("no audio track; using fallback")
            return plan_chunks(path, strategy["fallback"], speech, wav, embed_fn)._with_note(notes)
        gaps = vad.quiet_gaps(wav, min_gap=strategy.get("min_gap", 1.0))
        cands = [((a + b) / 2, min(b - a, 3.0), "gap") for a, b in gaps] + visual
    elif t == "drift":
        if embed_fn is None:
            notes.append("no embedder available; using fallback")
            return plan_chunks(path, strategy["fallback"], speech, wav, embed_fn)._with_note(notes)
        step = strategy.get("sample_every", 3.0)
        times = np.arange(step / 2, duration, step)
        cands = [(c, s, "drift") for c, s in drift_candidates(times, embed_fn(list(times)), strategy.get("window", 3), strategy.get("min_drop", 0.06))]
    elif t == "fixed":
        chunks = fixed_windows(duration, strategy.get("length", 10.0), ov)
        return ChunkPlan(_set_frames(chunks, strategy.get("fps", 1.0), strategy.get("max_frames", 16)), "fixed", notes)
    else:
        raise ValueError(f"unknown chunking type {t!r}")

    chunks = segment(duration, cands, lo, hi, ov)
    return ChunkPlan(_set_frames(chunks, strategy.get("fps", 1.0), strategy.get("max_frames", 16)), used, notes)

