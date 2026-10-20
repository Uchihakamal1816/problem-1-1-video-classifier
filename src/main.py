"""Video classifier for chunking: sparse frames -> frozen PE-Core-B/16 -> chunking class.

  python src/main.py embed                      # decode 8 keyframes/video, embed, cache
  python src/main.py prompt-eval                # score the class prompts on the DEV split
  python src/main.py eval                       # zero-shot + probe on all 90 videos, dev/test
  python src/main.py gallery                    # 2 frames + ground truth + predictions per video
  python src/main.py predict video.mp4 ...      # class + chunking strategy for new videos (--chunks: the chunks)
  python src/main.py chunk-eval                 # run every class's chunker (VAD etc.) over the 90 videos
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
from vclf.taxonomy import group_prompts, major_of  # noqa: E402


def class_prompts(cfg: dict) -> dict[str, list[str]]:
    """Prompt groups (one per class, or one per subtype for classes that define subtypes)."""
    return group_prompts(cfg["classes"])[0]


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
    res = score(y, major_of(X @ C.T, group_prompts(cfg["classes"])[1]), names)
    h = prompts_hash(cfg["classes"])
    n = append_log(log, {"split": which, "prompts": h, "model": MODEL, "note": args.note,
                         **{k: res[k] for k in ("n", "accuracy", "macro_f1")}})
    print(f"[{which.upper()} | run #{n} in log | prompts {h}] n={res['n']}  "
          f"accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}")
    print("  per class:", "  ".join(f"{c} {v}" for c, v in res["per_class_correct"].items()))
    print("  confusions:", "; ".join(res["top_confusions"]) or "none")


def _chunk_data(args):
    """Cached PE-Core-B embeddings + labels + split + class vectors for the 90 labelled videos."""
    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    names = list(cfg["classes"])
    lab = {r["video_id"]: r["label"] for r in csv.DictReader(open(args.labels))}
    split = {r["video_id"]: r["split"] for r in csv.DictReader(open(args.split))}
    items = [it for it in _items(args) if it.video_id in lab]
    kept, rows = load_cached(Path(args.cache), MODEL, args.frames, args.mode, items)
    ids = [k.video_id for k in kept]
    X = np.stack([pool_frames(r["frame_emb"]) for r in rows])
    y = np.array([names.index(lab[v]) for v in ids])
    _, C = load_encoder(MODEL, device=args.device).class_embeddings(class_prompts(cfg))
    return {"cfg": cfg, "names": names, "ids": ids, "X": X, "y": y, "C": C,
            "g2m": group_prompts(cfg["classes"])[1],
            "split": np.array([split[v] for v in ids]),
            "paths": {k.video_id: k.path for k in kept}}


def cmd_eval(args) -> None:
    """PE-Core-B/16 zero-shot (class prompts) and linear probe, scored on the chunking labels."""
    import json

    from vclf.evaluate import cv_folds, probe_cv, probe_fit_predict, report

    d = _chunk_data(args)
    names, X, y, C, ids, split = d["names"], d["X"], d["y"], d["C"], d["ids"], d["split"]
    sims = l2norm(X) @ l2norm(C).T
    zs = major_of(sims, d["g2m"])
    prob = np.exp(100 * (sims - sims.max(1, keepdims=True)))
    zs_conf = (prob / prob.sum(1, keepdims=True)).max(1)
    k = cv_folds(y)
    probe = probe_cv(X, y)                                    # every video predicted without being trained on
    dev, test = split == "dev", split == "test"
    probe_test = probe_fit_predict(X[dev], y[dev], X[test])   # fit on the 60 dev videos only

    labels = sorted(set(y.tolist()))
    runs = {
        "zero_shot_all": (y, zs), "zero_shot_dev": (y[dev], zs[dev]), "zero_shot_test": (y[test], zs[test]),
        "probe_cv_all": (y, probe), "probe_dev_to_test": (y[test], probe_test),
    }
    metrics = {key: report(yt, yp, labels) for key, (yt, yp) in runs.items()}
    metrics["probe_cv_folds"] = k
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    probe_on_test = {v: names[p] for v, p in zip(np.array(ids)[test], probe_test)}
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "split", "ground_truth", "zero_shot", "zero_shot_confidence",
                    "probe_cv", "probe_fit_on_dev(test only)"])
        for i, v in enumerate(ids):
            w.writerow([v, split[i], names[y[i]], names[zs[i]], f"{zs_conf[i]:.3f}", names[probe[i]],
                        probe_on_test.get(v, "")])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    _write_results_md(Path(args.results_md), names, labels, y, zs, probe, metrics, k, args.labels, args.out)
    for key in runs:
        m = metrics[key]
        print(f"{key:<20} n={m['n']:<3} accuracy {m['accuracy']:.3f} [{m['accuracy_ci95'][0]:.2f},{m['accuracy_ci95'][1]:.2f}]"
              f"   macro-F1 {m['macro_f1']:.3f} [{m['macro_f1_ci95'][0]:.2f},{m['macro_f1_ci95'][1]:.2f}]")
    print(f"wrote {out / 'predictions.csv'}, {out / 'metrics.json'}, {args.results_md}")


def _write_results_md(path: Path, names, labels, y, zs, probe, m, k, labels_path, out_dir) -> None:
    import json

    log = [json.loads(l) for l in open('results/prompt_eval/log.jsonl')] if Path('results/prompt_eval/log.jsonl').exists() else []
    n_dev = sum(e.get('split') == 'dev' for e in log)
    n_test = sum(e.get('split') == 'test' for e in log)
    smallest = names[int(np.bincount(y).argmin())]

    def row(title, key):
        r = m[key]
        return (f"| {title} | {r['n']} | {r['accuracy']:.3f} [{r['accuracy_ci95'][0]:.2f}, {r['accuracy_ci95'][1]:.2f}] "
                f"| {r['macro_f1']:.3f} [{r['macro_f1_ci95'][0]:.2f}, {r['macro_f1_ci95'][1]:.2f}] |")

    lines = [
        f"# Results: PE-Core-B/16, {len(names)} chunking classes (generated by `python src/main.py eval`)", "",
        "Encoder: frozen PE-Core-B/16 on 8 keyframes per video, frame embeddings averaged. "
        f"Ground truth: `{labels_path}` (rules in `docs/labelling_guide.md`).", "",
        "| Evaluation | Videos | Accuracy [95% CI] | Macro-F1 [95% CI] |", "|---|---|---|---|",
        row("Zero-shot (class prompts), all videos", "zero_shot_all"),
        row("Zero-shot, dev split", "zero_shot_dev"),
        row("Zero-shot, test split", "zero_shot_test"),
        row(f"Probe, {k}-fold cross-validation, all videos", "probe_cv_all"),
        row("Probe fitted on dev (60), scored on test", "probe_dev_to_test"), "",
        "## Per class (all 90 videos): correct / total", "",
        "| Class | Videos | Zero-shot | Probe (CV) |", "|---|---|---|---|",
    ]
    for i in labels:
        mask = y == i
        lines.append(f"| {names[i]} | {int(mask.sum())} | {int((zs[mask] == i).sum())} | {int((probe[mask] == i).sum())} |")
    lines += ["", "## Reading these numbers", "",
              f"- **Probe folds:** `probe_cv` uses {k} folds here, because the smallest class (`{smallest}`) has {int(np.bincount(y).min())} videos.",
              f"- **Prompts were tuned on the dev split** ({n_dev} logged dev scorings in `results/prompt_eval/log.jsonl`), so zero-shot "
              f"dev/all-video scores are optimistic. **The test split was scored {n_test} times in total** (the log lists each; the class grouping was "
              "chosen on dev only, after the test had already been seen under the 8-class labels), so it is not a pristine hold-out.",
              "- **Ground truth was assigned by an AI assistant from 8-frame contact sheets, following written rules; "
              "no human has validated it yet.** Scores measure agreement with those labels.",
              f"- Every prediction is listed in `{out_dir}/predictions.csv`; see `docs/GALLERY.md` (8-class run) for a visual check."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def cmd_gallery(args) -> None:
    """Two frames per video next to the ground-truth class and both predictions."""
    from vclf.frames import sample_frames
    from vclf.gallery import Row, render_pages

    pred = list(csv.DictReader(open(Path(args.out_eval) / "predictions.csv")))
    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    order = {c: i for i, c in enumerate(cfg["classes"])}
    pred.sort(key=lambda r: (order[r["ground_truth"]], r["video_id"]))
    items = {it.video_id: it for it in _items(args)}
    rows = []
    for r in pred:
        fr = sample_frames(items[r["video_id"]].path, n=args.frames, mode=args.mode).frames
        rows.append(Row(r["video_id"], r["split"].upper(), r["ground_truth"], r["zero_shot"], r["probe_cv"],
                        [fr[2], fr[5]]))
    out = Path(args.gallery_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("page_*.jpg"):
        old.unlink()
    pages = render_pages(rows, per_page=args.per_page, title="PE-Core-B/16 chunking classes")
    for i, page in enumerate(pages, 1):
        page.save(out / f"page_{i:02d}.jpg", quality=85)
    zs = sum(r.zero_shot == r.truth for r in rows)
    pr = sum(r.probe == r.truth for r in rows)
    md = ["# Gallery: two frames, ground truth, prediction", "",
          f"{len(rows)} videos, grouped by ground-truth class. Green box = prediction matches the ground truth, red = wrong. "
          f"Zero-shot correct {zs}/{len(rows)}, probe (cross-validated) correct {pr}/{len(rows)}. "
          "`[TEST]` marks videos in the held-out test split.", ""]
    md += [f"![page {i}](gallery/page_{i:02d}.jpg)" for i in range(1, len(pages) + 1)]
    Path(args.gallery_md).write_text("\n".join(md) + "\n")
    print(f"{len(pages)} pages in {out}; index {args.gallery_md}")


def _embed_fn_for(enc):
    """video path -> embed_fn(times) for the embedding-drift chunker (batched, low memory)."""
    from vclf.frames import sample_frames

    def for_path(path):
        def embed(times):
            out = []
            for i in range(0, len(times), 32):
                out.append(enc.encode_images(sample_frames(path, mode="keyframe", times=times[i : i + 32]).frames)[0])
            return l2norm(np.concatenate(out))
        return embed
    return for_path


def _print_chunks(plan) -> None:
    for n in plan.notes:
        print(f"  {n}")
    print(f"  {len(plan.chunks)} chunks ({plan.used}); first 8:")
    for c in plan.chunks[:8]:
        print(f"    {c.start:7.1f} - {c.end:7.1f} s  ({c.length:4.1f} s, {c.n_frames:2d} frames, ends: {c.reason})")


def cmd_chunk_eval(args) -> None:
    from vclf.chunk_eval import run

    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    lab = {r["video_id"]: r["label"] for r in csv.DictReader(open(args.labels))}
    items = sorted([it for it in _items(args) if it.video_id in lab and (not args.classes or lab[it.video_id] in args.classes)], key=lambda it: it.video_id)
    enc = load_encoder(MODEL, device=args.device) if args.with_encoder else None
    summary = run(items, lab, cfg, Path(args.cache), Path(args.out), _embed_fn_for(enc) if enc else None)
    print(f"{'class':<20}{'videos':>7}{'chunks/vid':>11}{'median s':>9}{'forced':>8}{'fallback':>9}{'cut-in-speech':>14}{'fixed same len':>15}{'speech ratio':>13}")
    for c, d in summary.items():
        print(f"{c:<20}{d['videos']:>7}{d['chunks_per_video']:>11}{d['median_chunk_s']:>9}{d['forced_cut_share']:>8}"
              f"{d['fallback_videos']:>9}{str(d['cut_in_speech']):>14}{str(d['same_length_fixed_cut_in_speech']):>15}{d['speech_ratio_mean']:>13}")


def cmd_predict(args) -> None:
    from vclf.frames import sample_frames

    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    enc = load_encoder(MODEL, device=args.device)
    gnames, C = enc.class_embeddings(class_prompts(cfg))
    majors = list(cfg["classes"])
    g2m = group_prompts(cfg["classes"])[1]
    for v in args.videos:
        emb, _ = enc.encode_images(sample_frames(v, n=args.frames, mode=args.mode).frames)
        sims = pool_frames(emb) @ C.T
        prob = np.exp(100 * (sims - sims.max()))
        prob /= prob.sum()
        order = np.argsort(-prob)
        top = majors[g2m[order[0]]]
        print(f"{v}: {top} (best match: {gnames[order[0]]}, p={prob[order[0]]:.2f}); next: "
              + ", ".join(f"{gnames[i]} {prob[i]:.2f}" for i in order[1:3]))
        strat = cfg["classes"][top]["strategy"]
        if isinstance(strat, dict):
            print(f"  chunking strategy: {strat.get('type', '')} - {strat.get('description', '')}")
        else:
            print(f"  chunking strategy: {strat}")
        if args.chunks:
            if not isinstance(strat, dict):
                major_cfg = yaml.safe_load(Path("configs/chunking_major.yaml").read_text())
                strat = major_cfg["classes"].get(top, {}).get("strategy")
            if isinstance(strat, dict):
                from vclf.chunking import plan_chunks

                _print_chunks(plan_chunks(v, strat, embed_fn=_embed_fn_for(enc)(v)))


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

    p = sub.add_parser("eval", help="zero-shot + probe on all 90 videos, dev/test")
    p.add_argument("--labels", default="labels/chunking_labels.csv")
    p.add_argument("--split", default="labels/split.csv")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--results-md", default="docs/RESULTS.md")
    frame_args(p)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("gallery", help="2 frames + ground truth + predictions per video (needs eval first)")
    p.add_argument("--out-eval", default="results/eval")
    p.add_argument("--gallery-dir", default="docs/gallery")
    p.add_argument("--gallery-md", default="docs/GALLERY.md")
    p.add_argument("--per-page", type=int, default=15)
    frame_args(p)
    p.set_defaults(fn=cmd_gallery)

    p = sub.add_parser("predict", help="chunking class + strategy for video files")
    p.add_argument("videos", nargs="+")
    p.add_argument("--chunks", action="store_true", help="also print the chunks (VAD / cuts / drift per the class strategy)")
    frame_args(p)
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("chunk-eval", help="run each class's chunker on the labelled videos; writes results/chunking")
    p.add_argument("--labels", default="labels/chunking_labels_major.csv")
    p.add_argument("--out", default="results/chunking")
    p.add_argument("--classes", nargs="*", help="only these major classes (default: all)")
    p.add_argument("--with-encoder", action="store_true", help="also run the embedding-drift chunker (loads PE-Core-B)")
    p.set_defaults(fn=cmd_chunk_eval)

    p = sub.add_parser("sheets", help="ID-stamped contact sheets for manual labelling")
    p.add_argument("--out", default="labels/sheets")
    p.add_argument("--frames", type=int, default=8)
    p.set_defaults(fn=cmd_sheets)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
