"""Frozen image-text encoders, all loaded through open_clip so every model gets
the same preprocessing path, precision and timing method."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

# short name -> (open_clip architecture, pretrained tag)
REGISTRY: dict[str, tuple[str, str]] = {
    "mobileclip2-s0": ("MobileCLIP2-S0", "dfndr2b"),
    "mobileclip2-s2": ("MobileCLIP2-S2", "dfndr2b"),
    "mobileclip2-b": ("MobileCLIP2-B", "dfndr2b"),
    "siglip2-b16": ("ViT-B-16-SigLIP2", "webli"),
    "pe-core-b16": ("PE-Core-B-16", "meta"),
}


def _default_device() -> str:
    """cuda only if we can actually allocate on it (is_available() can be True
    while the driver is in a broken state, e.g. after laptop suspend)."""
    if torch.cuda.is_available():
        try:
            torch.ones(1, device="cuda")
            return "cuda"
        except Exception:
            pass
    return "cpu"


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@dataclass
class Encoder:
    name: str
    model: torch.nn.Module
    preprocess: object
    tokenizer: object
    device: str
    dtype: torch.dtype

    @classmethod
    def load(cls, name: str, device: str | None = None, fp16: bool = True) -> "Encoder":
        import open_clip

        arch, tag = REGISTRY[name]
        device = device or _default_device()
        dtype = torch.float16 if (fp16 and device.startswith("cuda")) else torch.float32
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
        # MobileCLIP-family models have a reparameterisable trunk (train-time branches
        # fused into single convs for inference). No-op for plain ViTs.
        from timm.utils import reparameterize_model

        model = reparameterize_model(model.eval())
        model = model.to(device=device, dtype=dtype).eval()
        return cls(name, model, preprocess, open_clip.get_tokenizer(arch), device, dtype)

    @property
    def image_params_m(self) -> float:
        return sum(p.numel() for p in self.model.visual.parameters()) / 1e6

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> tuple[np.ndarray, float]:
        """Returns (L2-normalised embeddings (n, d), wall-time ms incl. preprocess)."""
        t0 = time.perf_counter()
        x = torch.stack([self.preprocess(im) for im in images]).to(self.device, self.dtype)
        emb = self.model.encode_image(x)
        emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        _sync(self.device)
        return emb.cpu().numpy(), (time.perf_counter() - t0) * 1e3

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)
        emb = self.model.encode_text(tok)
        return torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()

    def class_embeddings(self, prompts: dict[str, list[str]]) -> tuple[list[str], np.ndarray]:
        """Prompt ensembling: class vector = normalised mean of its prompt vectors."""
        names, vecs = [], []
        for cls_name, ps in prompts.items():
            e = self.encode_texts(ps).mean(axis=0)
            vecs.append(e / np.linalg.norm(e))
            names.append(cls_name)
        return names, np.stack(vecs)
