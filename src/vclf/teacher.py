"""Teacher annotator: a generative VLM labels each video's chunking class offline.

Qwen3-VL-4B-Instruct, pre-quantised 4-bit (bitsandbytes NF4, language model only;
vision tower stays bf16). Fits a 4 GB GPU. It is NOT part of the deployed pipeline:
its labels train/check the lightweight student (frozen encoder + probe).

Input: the same 8 sampled frames the student sees, passed as one native video input.
Output: one class name from the config + a one-line reason, parsed from JSON.
"""
from __future__ import annotations

import json
import re
import time

import torch
from PIL import Image

from .models import _conv3d_patch_embed_as_linear, _default_device

TEACHER_ID = "unsloth/Qwen3-VL-4B-Instruct-bnb-4bit"


def build_prompt(classes: dict) -> str:
    lines = [
        "You are labelling videos for a video-indexing system. Each class decides how the video "
        "will be cut into chunks. Look at the frames (sampled evenly across the whole video) and "
        "pick the ONE class that best describes the video as a whole.",
        "",
        "Classes:",
    ]
    for name, spec in classes.items():
        lines.append(f"- {name}: {spec['prompts'][0]}. Chunking: {spec['strategy']}")
    lines += [
        "",
        'Answer with JSON only, exactly: {"label": "<one class name>", "reason": "<max 15 words>"}',
    ]
    return "\n".join(lines)


def parse_label(text: str, class_names: list[str]) -> tuple[str | None, str]:
    """Extract the label from the model output; tolerate extra text around the JSON."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            lab = str(obj.get("label", "")).strip()
            if lab in class_names:
                return lab, str(obj.get("reason", "")).strip()
        except json.JSONDecodeError:
            pass
    hits = [c for c in class_names if c in text]  # fallback: first class name mentioned
    return (hits[0] if hits else None), text.strip()[:120]


class Teacher:
    def __init__(self, device: str | None = None):
        from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device or _default_device()
        # A pre-quantised checkpoint brings its own quantization_config (which wins over one
        # passed in). Its skip list says "visual", but transformers>=5 matches skip patterns
        # as name *prefixes*, so it misses "model.visual.*" and wraps the bf16 vision weights
        # in 4-bit layers -> crash. Patch the checkpoint's own skip list instead.
        cfg = AutoConfig.from_pretrained(TEACHER_ID)
        skip = list(cfg.quantization_config.get("llm_int8_skip_modules") or [])
        cfg.quantization_config["llm_int8_skip_modules"] = skip + ["model.visual", "model.language_model.embed_tokens"]
        cfg.quantization_config["llm_int8_enable_fp32_cpu_offload"] = True  # allow CPU-placed (unquantised) modules
        # 4 GB GPU budget: the tied token-embedding / output matrix (152k x 2560, ~0.78 GB bf16)
        # lives on CPU; it is a row lookup on input and one row-of-logits matmul per generated
        # token. Vision tower + 4-bit transformer layers stay on GPU.
        device_map = {
            "model.visual": 0,
            "model.language_model.embed_tokens": "cpu",
            "model.language_model.layers": 0,
            "model.language_model.norm": 0,
            "model.language_model.rotary_emb": 0,
            "lm_head": "cpu",
        }
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            TEACHER_ID, config=cfg, dtype=torch.bfloat16, device_map=device_map
        ).eval()
        _conv3d_patch_embed_as_linear(self.model.model.visual.patch_embed)  # same cuDNN Conv3d fix
        self.processor = AutoProcessor.from_pretrained(TEACHER_ID)

    @torch.inference_mode()
    def label(self, frames: list[Image.Image], prompt: str, max_new_tokens: int = 60) -> tuple[str, float]:
        from qwen_vl_utils import process_vision_info

        if len(frames) % 2:  # temporal patch size is 2
            frames = frames + [frames[-1]]
        messages = [{"role": "user", "content": [
            {"type": "video", "video": frames, "total_pixels": len(frames) * 448 * 256},
            {"type": "text", "text": prompt},
        ]}]
        t0 = time.perf_counter()
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        _, videos, vkw = process_vision_info(messages, image_patch_size=16,
                                             return_video_kwargs=True, return_video_metadata=True)
        vids, meta = zip(*videos)
        inputs = self.processor(text=[text], videos=list(vids), video_metadata=list(meta),
                                do_resize=False, return_tensors="pt", **vkw).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        reply = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return reply, (time.perf_counter() - t0) * 1e3
