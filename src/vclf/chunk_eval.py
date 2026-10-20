"""Run the per-class chunkers over the labelled videos and summarise what they do.

There are no ground-truth chunk boundaries in the data, so this reports properties of the plans
(length, forced cuts, cuts landing inside speech, how often the VAD fallback triggers), not accuracy.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from . import vad
from .chunking import fixed_windows, plan_chunks


def cached_speech(path: str | Path, cache_dir: Path, video_id: str, wav=None) -> vad.SpeechInfo:
    f = cache_dir / f"{video_id}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return vad.SpeechInfo(d["duration"], [tuple(s) for s in d["segments"]], d["detector"])
    info = vad.detect_speech(path, wav)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"duration": info.duration, "segments": info.segments, "detector": info.detector}))
    return info


def cut_in_speech(chunks, speech: vad.SpeechInfo) -> float:
    """Share of internal cut points (end of every chunk but the last) that fall inside speech."""
    cuts = [c.end for c in chunks[:-1]]
    return float(np.mean([speech.in_speech(t) for t in cuts])) if cuts else float("nan")


def run(items, labels: dict[str, str], cfg: dict, cache: Path, out_dir: Path, embed_fn_for=None) -> dict:
    """items: video items (.video_id, .path). labels: video_id -> major class. Returns summary dict."""
    vad_dir = cache / "vad"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_class, speech_ratio = [], {}, {}
    t0 = time.time()
    for k, it in enumerate(items, 1):
        cls = labels[it.video_id]
        wav = vad.load_audio(it.path)
        sp = cached_speech(it.path, vad_dir, it.video_id, wav)
        speech_ratio.setdefault(cls, []).append(sp.speech_ratio)
        strat = cfg["classes"][cls]["strategy"]
        emb_fn = embed_fn_for(it.path) if (embed_fn_for and strat["type"] == "drift") else None
        plan = plan_chunks(it.path, strat, speech=sp, wav=wav, embed_fn=emb_fn)
        for c in plan.chunks:
            rows.append({"video_id": it.video_id, "class": cls, "strategy_used": plan.used, "start": round(c.start, 2),
                         "end": round(c.end, 2), "reason": c.reason, "n_frames": c.n_frames})
        d = per_class.setdefault(cls, {"videos": 0, "chunks": 0, "lens": [], "forced": 0, "fallback": 0, "cut_in_speech": [], "base_cut_in_speech": []})
        d["videos"] += 1
        d["chunks"] += len(plan.chunks)
        d["lens"] += [c.length for c in plan.chunks]
        d["forced"] += sum(c.reason == "forced" for c in plan.chunks)
        d["fallback"] += int(plan.used != strat["type"])
        if sp.detector != "none":
            d["cut_in_speech"].append(cut_in_speech(plan.chunks, sp))
            mean_len = float(np.mean([c.length for c in plan.chunks]))
            base = fixed_windows(sp.duration, max(mean_len, 5.0), strat.get("overlap", 0.0))
            d["base_cut_in_speech"].append(cut_in_speech(base, sp))
        if k % 10 == 0:
            print(f"  {k}/{len(items)} videos ({time.time() - t0:.0f}s)", flush=True)

    with (out_dir / "chunks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(x):
        x = [v for v in x if not np.isnan(v)]
        return round(float(np.mean(x)), 3) if x else None

    summary = {}
    for cls, d in per_class.items():
        lens = np.array(d["lens"])
        summary[cls] = {
            "videos": d["videos"], "chunks": d["chunks"], "chunks_per_video": round(d["chunks"] / d["videos"], 1),
            "median_chunk_s": round(float(np.median(lens)), 1), "forced_cut_share": round(d["forced"] / d["chunks"], 3),
            "fallback_videos": d["fallback"], "cut_in_speech": mean(d["cut_in_speech"]),
            "same_length_fixed_cut_in_speech": mean(d["base_cut_in_speech"]),
            "speech_ratio_mean": round(float(np.mean(speech_ratio[cls])), 3),
            "speech_ratio_min_max": [round(float(min(speech_ratio[cls])), 3), round(float(max(speech_ratio[cls])), 3)],
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
