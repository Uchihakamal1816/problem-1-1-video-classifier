"""Sparse frame sampling: decode only the N frames we need, never the whole video.

Two seek modes:
  - "keyframe": seek to the nearest keyframe before each target time and take the
    first decoded frame. Fastest; frame may be up to one GOP (~1-10 s) early.
  - "exact": seek, then decode forward until the target timestamp. Slower on
    long-GOP videos, but frames land exactly on the uniform grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image


@dataclass
class SampledFrames:
    frames: list[Image.Image]
    timestamps: list[float]  # seconds, actual timestamps of returned frames
    duration: float  # seconds


def uniform_timestamps(duration: float, n: int) -> list[float]:
    """Centres of n equal segments, so we never sample the very first/last frame
    (often black or a title card)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if duration <= 0:
        return [0.0] * n
    step = duration / n
    return [step * (i + 0.5) for i in range(n)]


def _duration(container: av.container.InputContainer, stream: av.video.stream.VideoStream) -> float:
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return container.duration / av.time_base
    return 0.0


def sample_frames(path: str | Path, n: int = 8, mode: str = "keyframe", max_side: int | None = 448, times: list[float] | None = None) -> SampledFrames:
    """Return n RGB frames sampled uniformly over the video (or at the given `times`, in seconds).

    max_side downsizes frames right after decode to keep memory flat on 4K inputs;
    the CLIP preprocess resizes again anyway.
    """
    if mode not in ("keyframe", "exact"):
        raise ValueError(f"unknown mode {mode!r}")

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        duration = _duration(container, stream)
        tb = stream.time_base

        frames: list[Image.Image] = []
        stamps: list[float] = []
        for t in (times if times is not None else uniform_timestamps(duration, n)):
            container.seek(int(t / tb), stream=stream, backward=True, any_frame=False)
            picked = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                picked = frame
                if mode == "keyframe" or float(frame.pts * tb) >= t:
                    break
            if picked is None:  # seek past end: reuse last frame we have
                if not frames:
                    raise RuntimeError(f"could not decode any frame from {path}")
                frames.append(frames[-1])
                stamps.append(stamps[-1])
                continue
            img = picked.to_image()
            if max_side and max(img.size) > max_side:
                img.thumbnail((max_side, max_side))
            frames.append(img)
            stamps.append(float(picked.pts * tb))

    return SampledFrames(frames=frames, timestamps=stamps, duration=duration)


def contact_sheet(sample: SampledFrames, cols: int = 4, tile: int = 240, title: str | None = None) -> Image.Image:
    """Grid of the sampled frames — used for manual labelling. `title` (e.g. the video id)
    is printed in a header bar so every sheet identifies itself."""
    from PIL import ImageDraw, ImageFont

    rows = int(np.ceil(len(sample.frames) / cols))
    bar = 36 if title else 0
    sheet = Image.new("RGB", (cols * tile, rows * tile + bar))
    for i, f in enumerate(sample.frames):
        im = f.copy()
        im.thumbnail((tile, tile))
        sheet.paste(im, ((i % cols) * tile, bar + (i // cols) * tile))
    if title:
        draw = ImageDraw.Draw(sheet)
        draw.rectangle([0, 0, sheet.width, bar], fill=(255, 220, 0))
        draw.text((8, 4), title, fill=(0, 0, 0), font=ImageFont.load_default(size=24))
    return sheet
