"""Stage C: spatio-temporal features from a Kinetics-400 pretrained S3D (8.3M params).

Image-text models see single frames, so they miss *how things move* (fast camera
pans in sports, hand-object motion in vlogs, static talking heads). A small 3D CNN
on a few short clips adds that. We use torchvision's S3D: same family/size class as
X3D-S, no extra dependency.

Per video: n_clips clips of clip_len consecutive frames (sub-sampled by `stride`)
centred at evenly spaced positions; output = mean of 1024-d pooled clip features.
"""
from __future__ import annotations

import time
from pathlib import Path

import av
import numpy as np
import torch

from .frames import uniform_timestamps


class MotionEncoder:
    def __init__(self, device: str | None = None):
        from torchvision.models.video import S3D_Weights, s3d

        from .models import _default_device

        self.device = device or _default_device()
        weights = S3D_Weights.KINETICS400_V1
        model = s3d(weights=weights)
        model.classifier = torch.nn.Identity()  # keep the 1024-d pooled feature
        self.model = model.eval().to(self.device)
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = self.model.to(self.dtype)
        self.transform = weights.transforms()

    @property
    def params_m(self) -> float:
        return sum(p.numel() for p in self.model.parameters()) / 1e6

    def read_clips(self, path: str | Path, n_clips: int = 3, clip_len: int = 16, stride: int = 2) -> list[torch.Tensor]:
        """Each clip: uint8 tensor (T, H, W, C)."""
        clips = []
        with av.open(str(path)) as c:
            v = c.streams.video[0]
            v.thread_type = "AUTO"
            tb = v.time_base
            duration = float(v.duration * tb) if v.duration else (c.duration or 0) / av.time_base
            for t in uniform_timestamps(duration, n_clips):
                c.seek(int(t / tb), stream=v, backward=True, any_frame=False)
                frames = []
                for i, fr in enumerate(c.decode(v)):
                    if i % stride == 0:
                        frames.append(fr.to_ndarray(format="rgb24", width=256, height=256))
                    if len(frames) == clip_len:
                        break
                if frames:
                    while len(frames) < clip_len:  # pad very short tails
                        frames.append(frames[-1])
                    clips.append(torch.from_numpy(np.stack(frames)))
        if not clips:
            raise RuntimeError(f"no clips decoded from {path}")
        return clips

    @torch.inference_mode()
    def encode(self, path: str | Path, n_clips: int = 3, clip_len: int = 16, stride: int = 2) -> tuple[np.ndarray, float, float]:
        """Returns (1024-d L2-normalised feature, decode ms, encode ms)."""
        t0 = time.perf_counter()
        clips = self.read_clips(path, n_clips, clip_len, stride)
        t1 = time.perf_counter()
        # transforms expect (T, C, H, W) -> returns (C, T, h, w)
        x = torch.stack([self.transform(cl.permute(0, 3, 1, 2)) for cl in clips]).to(self.device, self.dtype)
        f = self.model(x).float().mean(0)
        f = torch.nn.functional.normalize(f, dim=0)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        return f.cpu().numpy(), (t1 - t0) * 1e3, (t2 - t1) * 1e3
