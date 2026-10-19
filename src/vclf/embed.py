"""Decode each video once, run every encoder on the same frames, cache to disk.

Cache layout: <cache>/<model>/n<N>_<mode>/<video_id>.npz with
  frame_emb (N, d), timestamps (N,), duration, decode_ms, encode_ms
Cached videos are skipped, so the run can be resumed while data is still downloading.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import VideoItem
from .frames import sample_frames
from .models import Encoder


def cache_path(cache: Path, model: str, n: int, mode: str, vid: str) -> Path:
    return cache / model / f"n{n}_{mode}" / f"{vid}.npz"


def embed_videos(items: list[VideoItem], encoders: list[Encoder], cache: Path, n: int, mode: str, log=print) -> None:
    for i, it in enumerate(items, 1):
        todo = [e for e in encoders if not cache_path(cache, e.name, n, mode, it.video_id).exists()]
        if not todo:
            continue
        t0 = time.perf_counter()
        try:
            s = sample_frames(it.path, n=n, mode=mode)
        except Exception as exc:  # corrupt / partial file: report and move on
            log(f"[{i}/{len(items)}] {it.video_id}: decode failed ({exc})")
            continue
        decode_ms = (time.perf_counter() - t0) * 1e3
        for enc in todo:
            emb, enc_ms = enc.encode_images(s.frames)
            out = cache_path(cache, enc.name, n, mode, it.video_id)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, frame_emb=emb, timestamps=np.array(s.timestamps), duration=s.duration, decode_ms=decode_ms, encode_ms=enc_ms)
        log(f"[{i}/{len(items)}] {it.video_id}: {s.duration/60:.1f} min, decode {decode_ms:.0f} ms")


def load_cached(cache: Path, model: str, n: int, mode: str, items: list[VideoItem]) -> tuple[list[VideoItem], list[dict]]:
    kept, rows = [], []
    for it in items:
        p = cache_path(cache, model, n, mode, it.video_id)
        if p.exists():
            z = np.load(p)
            kept.append(it)
            rows.append({k: z[k] for k in z.files})
    return kept, rows
