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
    "pe-core-l14": ("PE-Core-L-14-336", "meta"),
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


# ----- Qwen3-VL-Embedding (video-native multimodal embedder) -----------------------

QWEN_MODELS = {"qwen3vl-emb-2b": "Qwen/Qwen3-VL-Embedding-2B"}

# Instruction-aware model: the video side gets a task instruction, class texts the default.
QWEN_VIDEO_INSTRUCTION = "Represent this video for identifying what type of video it is."


def _conv3d_patch_embed_as_linear(patch_embed: torch.nn.Module) -> None:
    """Replace the vision patch embedding's Conv3d with an identical matmul.

    kernel == stride (2x16x16), so each output is a dot product with one flattened,
    non-overlapping patch: Conv3d(x) == x.flatten() @ W.flatten().T + b. Measured on
    an RTX 2050 with torch 2.9.1/cuDNN 9.10, the fp16 Conv3d took ~11.3 s per video
    (98% of all Qwen inference time); the matmul takes milliseconds.
    """
    proj = patch_embed.proj
    assert tuple(proj.kernel_size) == tuple(proj.stride), "only valid for non-overlapping patches"
    weight = proj.weight.detach().reshape(proj.out_channels, -1)  # (embed_dim, C*T*P*P)
    bias = proj.bias.detach() if proj.bias is not None else None
    in_features = weight.shape[1]

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.reshape(-1, in_features).to(weight.dtype)
        return torch.nn.functional.linear(x, weight, bias)

    patch_embed.forward = forward


class QwenEncoder:
    """Qwen3-VL-Embedding-2B. The sampled frames go in as ONE native video input
    (Qwen3-VL's temporal patching), giving one embedding per video. On a 4 GB GPU the
    language model is loaded in 8-bit (bitsandbytes) with the vision tower kept in bf16."""

    def __init__(self, name: str, device: str | None = None, quantize: str = "8bit"):
        from transformers import BitsAndBytesConfig

        from .third_party.qwen3_vl_embedding import Qwen3VLEmbedder, Qwen3VLForEmbedding, Qwen3VLProcessor

        self.name = name
        self.device = device or _default_device()
        path = QWEN_MODELS[name]
        # bf16 is the model's training dtype; fall back to fp16 on GPUs without bf16.
        half = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
        kwargs: dict = {"dtype": half}
        if self.device.startswith("cuda") and quantize == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["model.visual", "lm_head"])  # prefix match in transformers>=5
            kwargs["device_map"] = {"": 0}
        elif not self.device.startswith("cuda"):
            kwargs["dtype"] = torch.float32
        # Reuse the reference embedder's formatting/pooling, but load the model ourselves
        # (the reference __init__ does .to(device), which breaks quantised weights).
        emb = Qwen3VLEmbedder.__new__(Qwen3VLEmbedder)
        emb.max_length, emb.min_pixels, emb.max_pixels = 8192, 4 * 32 * 32, 1800 * 32 * 32
        emb.total_pixels, emb.fps, emb.default_instruction = 10 * 768 * 32 * 32, 1, "Represent the user's input."
        emb.model = Qwen3VLForEmbedding.from_pretrained(path, **kwargs).eval()
        if "device_map" not in kwargs:
            emb.model = emb.model.to(self.device)
        emb.processor = Qwen3VLProcessor.from_pretrained(path, padding_side="right")
        _conv3d_patch_embed_as_linear(emb.model.model.visual.patch_embed)
        self.emb = emb

    @property
    def image_params_m(self) -> float:
        return sum(p.numel() for p in self.emb.model.parameters()) / 1e6

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> tuple[np.ndarray, float]:
        """All frames -> one video embedding, shape (1, d)."""
        t0 = time.perf_counter()
        n = len(images)
        frames = images if n % 2 == 0 else images + [images[-1]]  # temporal patch size is 2
        self.emb.num_frames = self.emb.max_frames = len(frames)
        out = self.emb.process([{"video": frames, "instruction": QWEN_VIDEO_INSTRUCTION}])
        _sync(self.device)
        return out.float().cpu().numpy(), (time.perf_counter() - t0) * 1e3

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self.emb.process([{"text": t} for t in texts]).float().cpu().numpy()

    class_embeddings = Encoder.class_embeddings


def load_encoder(name: str, device: str | None = None, fp16: bool = True):
    if name in QWEN_MODELS:
        return QwenEncoder(name, device=device)
    return Encoder.load(name, device=device, fp16=fp16)


ALL_MODELS = list(REGISTRY) + list(QWEN_MODELS)
