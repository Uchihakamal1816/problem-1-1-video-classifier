"""Video classifier for chunking: sparse frames -> frozen PE-Core-B/16 -> chunking class.

  python src/main.py embed                      # decode 8 keyframes/video, embed, cache
  python src/main.py prompt-eval                # score the class prompts on the DEV split
  python src/main.py predict video.mp4 ...      # class + chunking strategy for new videos
  python src/main.py sheets                     # ID-stamped contact sheets for labelling
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from vclf.data import available, load_videomme  # noqa: E402
from vclf.embed import embed_videos, load_cached  # noqa: E402
from vclf.evaluate import l2norm, pool_frames  # noqa: E402
from vclf.models import MODEL, load_encoder  # noqa: E402


def class_prompts(cfg: dict) -> dict[str, list[str]]:
    return {c: spec["prompts"] for c, spec in cfg["classes"].items()}


def _items(args):
    items = available(load_videomme(args.data))
    if not items:
        sys.exit(f"no videos under {args.data}/videos - run scripts/download_data.py first")
    return items


def cmd_embed(args) -> None:
    items = _items(args)
    enc = load_encoder(MODEL, device=args.device)
    print(f"loaded {MODEL}: image tower {enc.image_params_m:.1f}M params")
    embed_videos(items, [enc], Path(args.cache), args.frames, args.mode)


def cmd_prompt_eval(args) -> None:
    """Zero-shot accuracy of the class prompts on DEV; --final scores the TEST split (once)."""
    from vclf.prompt_eval import append_log, prompts_hash, score
    from vclf.prompt_eval import test_already_run as already_tested

    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    names = list(cfg["classes"])
    lab = {r["video_id"]: r["label"] for r in csv.DictReader(open(args.labels))}
    split = {r["video_id"]: r["split"] for r in csv.DictReader(open(args.split))}
    which = "test" if args.final else "dev"
    log = Path(args.log)
    if args.final and already_tested(log) and not args.allow_retest:
        sys.exit(f"test split was already scored (see {log}); re-scoring it would turn it into a dev set")
    items = [it for it in _items(args) if split.get(it.video_id) == which and it.video_id in lab]
    kept, rows = load_cached(Path(args.cache), MODEL, args.frames, args.mode, items)
    X = l2norm(np.stack([pool_frames(r["frame_emb"]) for r in rows]))
    y = np.array([names.index(lab[k.video_id]) for k in kept])
    _, C = load_encoder(MODEL, device=args.device).class_embeddings(class_prompts(cfg))
    res = score(y, (X @ C.T).argmax(1), names)
    h = prompts_hash(cfg["classes"])
    n = append_log(log, {"split": which, "prompts": h, "model": MODEL, "note": args.note,
                         **{k: res[k] for k in ("n", "accuracy", "macro_f1")}})
    print(f"[{which.upper()} | run #{n} in log | prompts {h}] n={res['n']}  "
          f"accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}")
    print("  per class:", "  ".join(f"{c} {v}" for c, v in res["per_class_correct"].items()))
    print("  confusions:", "; ".join(res["top_confusions"]) or "none")


def cmd_predict(args) -> None:
    from vclf.frames import sample_frames

    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    enc = load_encoder(MODEL, device=args.device)
    names, C = enc.class_embeddings(class_prompts(cfg))
    for v in args.videos:
        emb, _ = enc.encode_images(sample_frames(v, n=args.frames, mode=args.mode).frames)
        sims = pool_frames(emb) @ C.T
        prob = np.exp(100 * (sims - sims.max()))
        prob /= prob.sum()
        order = np.argsort(-prob)
        top = names[order[0]]
        print(f"{v}: {top} (p={prob[order[0]]:.2f}); next: "
              + ", ".join(f"{names[i]} {prob[i]:.2f}" for i in order[1:3]))
        print(f"  chunking strategy: {cfg['classes'][top]['strategy']}")


def cmd_sheets(args) -> None:
    from vclf.frames import contact_sheet, sample_frames

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for it in _items(args):
        p = out / f"{it.video_id}.jpg"
        if not p.exists():
            contact_sheet(sample_frames(it.path, n=args.frames, mode="keyframe"), title=it.video_id).save(p, quality=80)
    print(f"contact sheets in {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/videomme")
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if usable)")
    ap.add_argument("--chunk-config", default="configs/chunking_classes.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def frame_args(p):
        p.add_argument("--frames", type=int, default=8)
        p.add_argument("--mode", choices=["keyframe", "exact"], default="keyframe")

    p = sub.add_parser("embed", help="decode + embed + cache")
    frame_args(p)
    p.set_defaults(fn=cmd_embed)

    p = sub.add_parser("prompt-eval", help="score class prompts on dev (--final: test, once)")
    p.add_argument("--labels", default="labels/chunking_labels.csv")
    p.add_argument("--split", default="labels/split.csv")
    p.add_argument("--log", default="results/prompt_eval/log.jsonl")
    p.add_argument("--note", default="")
    p.add_argument("--final", action="store_true", help="score the held-out TEST split (do this once)")
    p.add_argument("--allow-retest", action="store_true")
    frame_args(p)
    p.set_defaults(fn=cmd_prompt_eval)

    p = sub.add_parser("predict", help="chunking class + strategy for video files")
    p.add_argument("videos", nargs="+")
    frame_args(p)
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("sheets", help="ID-stamped contact sheets for manual labelling")
    p.add_argument("--out", default="labels/sheets")
    p.add_argument("--frames", type=int, default=8)
    p.set_defaults(fn=cmd_sheets)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
