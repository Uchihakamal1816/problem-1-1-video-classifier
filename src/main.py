"""Video classifier CLI: sparse frames -> frozen CLIP-family encoder -> class.

  python src/main.py embed   --models all --frames 8      # decode + embed + cache
  python src/main.py eval    --models all --frames 8      # zero-shot + linear probe
  python src/main.py sheets  --out results/sheets          # contact sheets for hand labelling
  python src/main.py predict --model mobileclip2-s2 video.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from vclf.data import available, load_videomme  # noqa: E402
from vclf.embed import embed_videos, load_cached  # noqa: E402
from vclf.evaluate import macro_f1, paired_bootstrap_diff, pool_frames, probe_cv, report, tip_adapter_cv, zero_shot  # noqa: E402
from vclf.models import REGISTRY  # noqa: E402


def _models(arg: str) -> list[str]:
    names = list(REGISTRY) if arg == "all" else arg.split(",")
    unknown = [m for m in names if m not in REGISTRY]
    if unknown:
        sys.exit(f"unknown model(s) {unknown}; choose from {list(REGISTRY)}")
    return names


def _items(args):
    items = available(load_videomme(args.data, args.labels_csv))
    if not items:
        sys.exit(f"no videos found under {args.data}/videos — run scripts/download_data.py first")
    return items


def cmd_embed(args) -> None:
    from vclf.models import Encoder

    items = _items(args)
    encs = [Encoder.load(m, device=args.device, fp16=not args.fp32) for m in _models(args.models)]
    for e in encs:
        print(f"loaded {e.name}: image tower {e.image_params_m:.1f}M params")
    embed_videos(items, encs, Path(args.cache), args.frames, args.mode)


def cmd_eval(args) -> None:
    from vclf.models import Encoder

    cfg = yaml.safe_load(Path(args.prompts).read_text())
    target, drop = cfg["target"], set(cfg.get("drop", []))
    items = [it for it in _items(args) if it.labels.get(target) and it.labels[target] not in drop]
    summary = {}
    for m in _models(args.models):
        kept, rows = load_cached(Path(args.cache), m, args.frames, args.mode, items)
        if not kept:
            print(f"{m}: no cached embeddings — run `embed` first")
            continue
        X = np.stack([pool_frames(r["frame_emb"]) for r in rows])
        y = np.array([it.labels[target] for it in kept])

        enc = Encoder.load(m, device=args.device, fp16=not args.fp32)
        names, C = enc.class_embeddings(cfg["classes"])
        zs = np.array(names)[zero_shot(X, C)]
        pr = probe_cv(X, y)
        y_idx = np.array([names.index(v) for v in y])
        tip_idx, chosen = tip_adapter_cv(X, y_idx, C)
        tip = np.array(names)[tip_idx]
        labels = sorted(set(y))

        dec = np.array([float(r["decode_ms"]) for r in rows])
        encm = np.array([float(r["encode_ms"]) for r in rows])
        summary[m] = {
            "image_params_m": round(enc.image_params_m, 1),
            "zero_shot": report(y, zs, labels),
            "linear_probe_cv": report(y, pr, labels),
            "tip_adapter_cv": {**report(y, tip, labels), "chosen_alpha_beta": chosen},
            "tip_minus_zero_shot_macro_f1": paired_bootstrap_diff(y, zs, tip, macro_f1),
            "latency_ms": {
                "decode_p50": float(np.median(dec)), "decode_p95": float(np.percentile(dec, 95)),
                "encode_p50": float(np.median(encm)), "encode_p95": float(np.percentile(encm, 95)),
            },
        }
        del enc

    out = Path(args.out) / target / f"n{args.frames}_{args.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    _print_table(summary)
    print(f"\nwrote {out}")


def _print_table(summary: dict) -> None:
    hdr = (f"{'model':<16}{'params':>8}{'ZS acc':>8}{'ZS F1':>7}{'LP acc':>8}{'LP F1':>7}"
           f"{'Tip acc':>8}{'Tip F1':>7}{'dF1 [95% CI]':>22}{'enc ms':>8}{'dec ms':>8}{'n':>4}")
    print(hdr + "\n" + "-" * len(hdr))
    for m, s in summary.items():
        z, p, t, lat = s["zero_shot"], s["linear_probe_cv"], s["tip_adapter_cv"], s["latency_ms"]
        d = s["tip_minus_zero_shot_macro_f1"]
        dtxt = f"{d['mean']:+.3f} [{d['ci95'][0]:+.2f},{d['ci95'][1]:+.2f}]"
        print(f"{m:<16}{s['image_params_m']:>7.1f}M{z['accuracy']:>8.3f}{z['macro_f1']:>7.3f}"
              f"{p['accuracy']:>8.3f}{p['macro_f1']:>7.3f}{t['accuracy']:>8.3f}{t['macro_f1']:>7.3f}{dtxt:>22}"
              f"{lat['encode_p50']:>8.1f}{lat['decode_p50']:>8.0f}{z['n']:>4}")


def cmd_sheets(args) -> None:
    from vclf.frames import contact_sheet, sample_frames

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for it in _items(args):
        p = out / f"{it.video_id}.jpg"
        if not p.exists():
            contact_sheet(sample_frames(it.path, n=args.frames, mode="keyframe")).save(p, quality=80)
    print(f"contact sheets in {out}")


def cmd_predict(args) -> None:
    from vclf.frames import sample_frames
    from vclf.models import Encoder

    cfg = yaml.safe_load(Path(args.prompts).read_text())
    enc = Encoder.load(args.model, device=args.device, fp16=not args.fp32)
    names, C = enc.class_embeddings(cfg["classes"])
    for v in args.videos:
        s = sample_frames(v, n=args.frames, mode=args.mode)
        emb, _ = enc.encode_images(s.frames)
        sims = (pool_frames(emb) @ C.T)
        order = np.argsort(-sims)
        print(f"{v}: " + ", ".join(f"{names[i]} {sims[i]:.3f}" for i in order[:3]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/videomme")
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--labels-csv", default=None, help="optional CSV video_id,<label cols> (e.g. hand labels)")
    ap.add_argument("--fp32", action="store_true", help="disable fp16 on GPU")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if usable)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def frame_args(p):
        p.add_argument("--frames", type=int, default=8)
        p.add_argument("--mode", choices=["keyframe", "exact"], default="keyframe")

    p = sub.add_parser("embed", help="decode + embed + cache")
    p.add_argument("--models", default="all")
    frame_args(p)
    p.set_defaults(fn=cmd_embed)

    p = sub.add_parser("eval", help="zero-shot + linear-probe benchmark")
    p.add_argument("--models", default="all")
    p.add_argument("--prompts", default="configs/domain_prompts.yaml")
    p.add_argument("--out", default="results")
    frame_args(p)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("sheets", help="contact sheets for manual labelling")
    p.add_argument("--out", default="results/sheets")
    p.add_argument("--frames", type=int, default=8)
    p.set_defaults(fn=cmd_sheets)

    p = sub.add_parser("predict", help="classify video files (zero-shot)")
    p.add_argument("videos", nargs="+")
    p.add_argument("--model", default="mobileclip2-s2", choices=list(REGISTRY))
    p.add_argument("--prompts", default="configs/domain_prompts.yaml")
    frame_args(p)
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
