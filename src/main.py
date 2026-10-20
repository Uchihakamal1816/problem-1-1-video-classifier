"""Video classifier CLI: sparse frames -> frozen CLIP-family encoder -> class.

  python src/main.py embed   --models all --frames 8      # decode + embed + cache
  python src/main.py eval    --models all --frames 8      # zero-shot + linear probe
  python src/main.py sheets  --out results/sheets          # contact sheets for hand labelling
  python src/main.py predict video.mp4   # default model: pe-core-b16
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
from vclf.models import ALL_MODELS, REGISTRY  # noqa: E402


def class_prompts(cfg: dict) -> dict[str, list[str]]:
    """Class -> prompt list, for both config styles: `name: [prompts]` (domain) and
    `name: {strategy, prompts}` (chunking)."""
    return {c: (v["prompts"] if isinstance(v, dict) else v) for c, v in cfg["classes"].items()}


def _models(arg: str) -> list[str]:
    # "all" = the five lightweight encoders benchmarked by default; larger ones by name
    names = [m for m in REGISTRY if m != "pe-core-l14"] if arg == "all" else arg.split(",")
    unknown = [m for m in names if m not in ALL_MODELS]
    if unknown:
        sys.exit(f"unknown model(s) {unknown}; choose from {ALL_MODELS}")
    return names


def _items(args):
    items = available(load_videomme(args.data, args.labels_csv))
    if not items:
        sys.exit(f"no videos found under {args.data}/videos — run scripts/download_data.py first")
    return items


def cmd_embed(args) -> None:
    from vclf.models import load_encoder

    items = _items(args)
    encs = [load_encoder(m, device=args.device, fp16=not args.fp32) for m in _models(args.models)]
    for e in encs:
        print(f"loaded {e.name}: image tower {e.image_params_m:.1f}M params")
    embed_videos(items, encs, Path(args.cache), args.frames, args.mode)


def cmd_eval(args) -> None:
    from vclf.models import load_encoder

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

        enc = load_encoder(m, device=args.device, fp16=not args.fp32)
        names, C = enc.class_embeddings(class_prompts(cfg))
        zs = np.array(names)[zero_shot(X, C)]
        pr = probe_cv(X, y)
        labels = sorted(set(y))

        dec = np.array([float(r["decode_ms"]) for r in rows])
        encm = np.array([float(r["encode_ms"]) for r in rows])
        summary[m] = {
            "image_params_m": round(enc.image_params_m, 1),
            "zero_shot": report(y, zs, labels),
            "linear_probe_cv": report(y, pr, labels),
            "latency_ms": {
                "decode_p50": float(np.median(dec)), "decode_p95": float(np.percentile(dec, 95)),
                "encode_p50": float(np.median(encm)), "encode_p95": float(np.percentile(encm, 95)),
            },
        }
        if args.tip:  # optional add-on (Claude's): zero-shot + few-shot Tip-Adapter fusion
            y_idx = np.array([names.index(v) for v in y])
            tip_idx, chosen = tip_adapter_cv(X, y_idx, C)
            tip = np.array(names)[tip_idx]
            summary[m]["tip_adapter_cv"] = {**report(y, tip, labels), "chosen_alpha_beta": chosen}
            summary[m]["tip_minus_zero_shot_macro_f1"] = paired_bootstrap_diff(y, zs, tip, macro_f1)
        del enc

    out = Path(args.out) / target / f"n{args.frames}_{args.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    _print_table(summary)
    print(f"\nwrote {out}")


def _print_table(summary: dict) -> None:
    hdr = (f"{'model':<16}{'params':>8}{'ZS acc':>8}{'ZS F1':>7}{'ZS F1 95% CI':>15}{'LP acc':>8}{'LP F1':>7}"
           f"{'enc ms':>8}{'dec ms':>8}{'n':>4}")
    print(hdr + "\n" + "-" * len(hdr))
    for m, s in summary.items():
        z, p, lat = s["zero_shot"], s["linear_probe_cv"], s["latency_ms"]
        ci = f"[{z['macro_f1_ci95'][0]:.2f},{z['macro_f1_ci95'][1]:.2f}]"
        print(f"{m:<16}{s['image_params_m']:>7.1f}M{z['accuracy']:>8.3f}{z['macro_f1']:>7.3f}{ci:>15}"
              f"{p['accuracy']:>8.3f}{p['macro_f1']:>7.3f}{lat['encode_p50']:>8.1f}{lat['decode_p50']:>8.0f}{z['n']:>4}")
        if "tip_adapter_cv" in s:
            t, d = s["tip_adapter_cv"], s["tip_minus_zero_shot_macro_f1"]
            print(f"{'  +Tip (add-on)':<24}{t['accuracy']:>8.3f}{t['macro_f1']:>7.3f}"
                  f"   dF1 vs ZS {d['mean']:+.3f} [{d['ci95'][0]:+.2f},{d['ci95'][1]:+.2f}]")


def cmd_features(args) -> None:
    """Method 2 inputs: stage A (packet features) and stage C (S3D motion) per video."""
    from vclf.meta_features import extract_meta
    from vclf.motion import MotionEncoder

    cache = Path(args.cache)
    (cache / "meta").mkdir(parents=True, exist_ok=True)
    (cache / "s3d").mkdir(parents=True, exist_ok=True)
    items = _items(args)
    motion = None
    for i, it in enumerate(items, 1):
        pa, pc = cache / "meta" / f"{it.video_id}.npz", cache / "s3d" / f"{it.video_id}.npz"
        if not pa.exists():
            f, ms = extract_meta(it.path)
            np.savez(pa, x=f, ms=ms)
        if not pc.exists():
            motion = motion or MotionEncoder(device=args.device)
            f, dms, ems = motion.encode(it.path)
            np.savez(pc, x=f, decode_ms=dms, encode_ms=ems)
        print(f"[{i}/{len(items)}] {it.video_id}")


def cmd_cascade(args) -> None:
    """Compare Method 1 (frozen CLIP frames, zero-shot / probe) against
    Method 2 (multimodal late fusion + confidence cascade)."""
    from vclf.cascade import oof_stage_probs, pareto, run_cascade, single
    from vclf.models import load_encoder

    cfg = yaml.safe_load(Path(args.prompts).read_text())
    target, drop = cfg["target"], set(cfg.get("drop", []))
    cache = Path(args.cache)
    items = [it for it in _items(args) if it.labels.get(target) and it.labels[target] not in drop]
    kept, rows = load_cached(cache, args.clip_model, args.frames, args.mode, items)
    keep = [(it, r) for it, r in zip(kept, rows)
            if (cache / "meta" / f"{it.video_id}.npz").exists() and (cache / "s3d" / f"{it.video_id}.npz").exists()]
    kept, rows = [k for k, _ in keep], [r for _, r in keep]
    za = [np.load(cache / "meta" / f"{it.video_id}.npz") for it in kept]
    zc = [np.load(cache / "s3d" / f"{it.video_id}.npz") for it in kept]

    enc = load_encoder(args.clip_model, device=args.device)
    names, C = enc.class_embeddings(class_prompts(cfg))
    y = np.array([names.index(it.labels[target]) for it in kept])
    XA = np.stack([z["x"] for z in za])
    XB = np.stack([pool_frames(r["frame_emb"]) for r in rows])
    XC = np.stack([z["x"] for z in zc])
    cost = {
        "A": float(np.median([z["ms"] for z in za])),
        "B": float(np.median([float(r["decode_ms"]) + float(r["encode_ms"]) for r in rows])),
        "C": float(np.median([float(z["decode_ms"]) + float(z["encode_ms"]) for z in zc])),
    }
    print(f"n={len(y)} videos, CLIP model={args.clip_model}, stage cost ms (median): {cost}")

    # ---- Method 1 (yours): frozen CLIP frames -> zero-shot / linear probe ----------
    zs = zero_shot(XB, C)
    lp = np.array([names.index(v) for v in probe_cv(XB, np.array(names)[y])])
    m1 = {
        "zero_shot": {"macro_f1": macro_f1(y, zs), "accuracy": float((zs == y).mean()), "cost_ms": cost["B"]},
        "linear_probe_cv": {"macro_f1": macro_f1(y, lp), "accuracy": float((lp == y).mean()), "cost_ms": cost["B"]},
    }

    # ---- Method 2 (Claude's): late fusion + cascade --------------------------------
    P = oof_stage_probs(XA, XB, XC, y, C, repeats=args.repeats, b_head=args.b_head)
    m2_single = {
        "A_packets_only": {**single(P.A, y), "cost_ms": cost["A"]},
        f"B_clip_{args.b_head}_only": {**single(P.B, y), "cost_ms": cost["B"]},
        "C_s3d_only": {**single(P.C, y), "cost_ms": cost["C"]},
    }
    grid = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    points = [run_cascade(P, y, cost, t1, t2) for t1 in grid for t2 in grid]
    full = run_cascade(P, y, cost, 1.01, 1.01)
    import collections

    weighted = {**single(P.W, y), "cost_ms": cost["A"] + cost["B"] + cost["C"],
                "chosen_wA_wC": collections.Counter(map(str, P.weights)).most_common()}
    front = pareto(points)

    # Paired test on the same videos: Method 1 zero-shot vs Method 2 full fusion
    # (fused probs averaged over CV repeats, then argmax).
    from vclf.cascade import fuse

    fused = np.mean([fuse(P.A[r], P.B[r], P.C[r]) for r in range(P.A.shape[0])], axis=0).argmax(1)
    tip_only = P.B.mean(0).argmax(1)
    wfused = P.W.mean(0).argmax(1)
    paired = {
        "fusion_ABC_minus_zero_shot": paired_bootstrap_diff(y, zs, fused, macro_f1),
        f"clip_{args.b_head}_minus_zero_shot": paired_bootstrap_diff(y, zs, tip_only, macro_f1),
        f"fusion_ABC_minus_clip_{args.b_head}": paired_bootstrap_diff(y, tip_only, fused, macro_f1),
        "weighted_fusion_minus_zero_shot": paired_bootstrap_diff(y, zs, wfused, macro_f1),
        "weighted_fusion_minus_linear_probe": paired_bootstrap_diff(y, lp, wfused, macro_f1),
    }

    out = Path(args.out) / "method_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": int(len(y)), "clip_model": args.clip_model, "stage_cost_ms": cost,
                               "method1_yours": m1, "method2_claude_cascade": {**m2_single, "full_fusion_ABC": full, "weighted_fusion_ABC": weighted, "pareto": front},
                               "b_head": args.b_head,
                               "paired_macro_f1_diff": paired}, indent=2))

    print("\n=== METHOD 1 (yours): sparse frames -> frozen CLIP ===")
    for k, v in m1.items():
        print(f"  {k:<28} macroF1 {v['macro_f1']:.3f}  acc {v['accuracy']:.3f}  cost {v['cost_ms']:.0f} ms")
    print("\n=== METHOD 2 (Claude's): multimodal late fusion + cascade ===")
    for k, v in m2_single.items():
        print(f"  {k:<28} macroF1 {v['macro_f1']:.3f}±{v['macro_f1_sd']:.3f}  acc {v['accuracy']:.3f}  cost {v['cost_ms']:.0f} ms")
    print(f"  {'full fusion A+B+C':<28} macroF1 {full['macro_f1']:.3f}±{full['macro_f1_sd']:.3f}  acc {full['accuracy']:.3f}  cost {full['mean_cost_ms']:.0f} ms")
    print(f"  {'weighted fusion A+B+C':<28} macroF1 {weighted['macro_f1']:.3f}±{weighted['macro_f1_sd']:.3f}  acc {weighted['accuracy']:.3f}  cost {weighted['cost_ms']:.0f} ms  weights(wA,wC) {weighted['chosen_wA_wC'][:3]}")
    print("  cascade Pareto front (tau1, tau2 -> exit fractions A/B/C):")
    for p in front:
        print(f"    tau=({p['tau1']:.2f},{p['tau2']:.2f})  macroF1 {p['macro_f1']:.3f}  acc {p['accuracy']:.3f}  cost {p['mean_cost_ms']:.0f} ms  exits {p['exit_frac']}")
    print("\n=== Paired bootstrap, macro-F1 difference on the same videos ===")
    for k, d in paired.items():
        print(f"  {k:<32} {d['mean']:+.3f}  95% CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]  P(better)={d['p_b_better']:.2f}")
    print("  NOTE: cascade thresholds above are swept on the same OOF predictions -> optimistic; full fusion has no tuned thresholds.")
    print(f"\nwrote {out}")


def cmd_probe(args) -> None:
    """Compare probing strategies on identical folds (nested CV), per model or model combo."""
    import torch
    from threadpoolctl import threadpool_limits

    from vclf.evaluate import l2norm
    from vclf.models import load_encoder
    from vclf.probes import HEADS, Data, needs, run_heads

    threadpool_limits(args.threads)  # keep the machine responsive during long CV runs
    torch.set_num_threads(args.threads)

    cfg = yaml.safe_load(Path(args.prompts).read_text())
    target, drop = cfg["target"], set(cfg.get("drop", []))
    items = [it for it in _items(args) if it.labels.get(target) and it.labels[target] not in drop]
    cache: dict[str, tuple] = {}

    def model_data(m):
        if m not in cache:
            kept, rows = load_cached(Path(args.cache), m, args.frames, args.mode, items)
            enc = load_encoder(m, device=args.device)
            names, C = enc.class_embeddings(class_prompts(cfg))
            del enc
            torch.cuda.empty_cache()
            ids = [it.video_id for it in kept]
            X = np.stack([pool_frames(r["frame_emb"]) for r in rows])
            cache[m] = (ids, names, X, [r["frame_emb"] for r in rows], X @ C.T,
                        {it.video_id: it.labels[target] for it in kept})
        return cache[m]

    results = {}
    for spec in args.models.split(","):
        parts = [model_data(m) for m in spec.split("+")]
        common = sorted(set.intersection(*[set(p[0]) for p in parts]))
        idx = [[p[0].index(v) for v in common] for p in parts]
        names = parts[0][1]
        X = l2norm(np.concatenate([l2norm(p[2][ix]) for p, ix in zip(parts, idx)], axis=1))
        zs = np.mean([p[4][ix] for p, ix in zip(parts, idx)], axis=0)
        frames = [parts[0][3][i] for i in idx[0]] if len(parts) == 1 else None
        y = np.array([names.index(parts[0][5][v]) for v in common])
        d = Data(X=X, y=y, frames=frames, zs_logits=zs)
        wanted = args.heads.split(",") if args.heads else list(HEADS)
        heads = [h for h in wanted if needs(h, d)]
        if "lr_c1" not in heads:
            heads.insert(0, "lr_c1")  # baseline for the paired comparison
        print(f"\n>>> {spec}: n={len(y)} dim={X.shape[1]} heads={heads}", flush=True)
        preds = run_heads(d, heads, repeats=args.repeats, log=lambda m: print(m, flush=True))
        base = preds["lr_c1"]
        res = {}
        for h, pr in preds.items():
            r = report(y, pr, list(range(len(names))))
            res[h] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "macro_f1_ci95": r["macro_f1_ci95"],
                      "minus_lr_c1": paired_bootstrap_diff(y, base, pr, macro_f1)}
        results[spec] = res
        print(f"\n=== {spec}  (n={len(y)}) ===")
        print(f"  {'head':<12}{'acc':>7}{'macroF1':>9}  {'dF1 vs lr_c1 [95% CI]':<28}{'P(better)':>10}")
        for h, r in res.items():
            dd = r["minus_lr_c1"]
            print(f"  {h:<12}{r['accuracy']:>7.3f}{r['macro_f1']:>9.3f}  {dd['mean']:+.3f} [{dd['ci95'][0]:+.3f}, {dd['ci95'][1]:+.3f}]   {dd['p_b_better']:>8.2f}")
    out = Path(args.out) / "probes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


def cmd_annotate(args) -> None:
    """Draft chunking-class labels (zero-shot, two encoders) or validate a human-edited draft."""
    import torch

    from vclf.annotate import carry_over_labels, draft_rows, validate, write_csv
    from vclf.evaluate import l2norm
    from vclf.frames import contact_sheet, sample_frames
    from vclf.models import load_encoder

    out = Path(args.out)
    draft_path = out / "chunking_draft.csv"
    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    class_names = list(cfg["classes"])
    prompts = class_prompts(cfg)

    if args.validate:
        print(json.dumps(validate(draft_path, class_names), indent=2))
        return

    items = [it for it in _items(args)]
    domains = {it.video_id: it.labels.get("domain", "") for it in items}
    ids = [it.video_id for it in items]
    per_X, per_C = {}, {}
    for m in args.models.split(","):
        kept, rows = load_cached(Path(args.cache), m, args.frames, args.mode, items)
        assert [k.video_id for k in kept] == ids, f"{m}: cache incomplete"
        enc = load_encoder(m, device=args.device)
        _, C = enc.class_embeddings(prompts)
        per_C[m] = C
        per_X[m] = l2norm(np.stack([pool_frames(r["frame_emb"]) for r in rows]))
        del enc
        torch.cuda.empty_cache()
        print(f"scored with {m}", flush=True)

    rows = draft_rows(ids, domains, per_X, per_C, class_names, args.min_conf, args.min_margin)
    kept = carry_over_labels(rows, draft_path)
    write_csv(rows, draft_path)
    print(f"kept {kept} existing final_label(s)")
    flagged = sum(1 for r in rows if r["flag"])
    print(f"wrote {draft_path}: {len(rows)} videos, {flagged} flagged for review")
    from collections import Counter
    print("draft label counts:", dict(Counter(r["draft_label"] for r in rows).most_common()))

    if not args.no_sheets:
        sheets = out / "sheets"
        sheets.mkdir(parents=True, exist_ok=True)
        for it in items:
            p = sheets / f"{it.video_id}.jpg"
            if not p.exists():
                contact_sheet(sample_frames(it.path, n=args.frames, mode="keyframe")).save(p, quality=80)
        print(f"contact sheets in {sheets}")


def cmd_teach(args) -> None:
    """Teacher VLM (Qwen3-VL-4B, 4-bit) labels every video's chunking class. Resumable:
    videos already in the output CSV are skipped."""
    import csv

    from vclf.frames import sample_frames
    from vclf.teacher import Teacher, build_prompt, parse_label

    classes = yaml.safe_load(Path(args.chunk_config).read_text())["classes"]
    names = list(classes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as f:
            done = {r["video_id"] for r in csv.DictReader(f)}
    items = [it for it in _items(args) if it.video_id not in done]
    print(f"{len(done)} already labelled, {len(items)} to go", flush=True)
    if not items:
        return
    teacher, prompt = Teacher(device=args.device), build_prompt(classes)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["video_id", "label", "reason", "ms"])
        for i, it in enumerate(items, 1):
            reply, ms = teacher.label(sample_frames(it.path, n=args.frames, mode=args.mode).frames, prompt)
            label, reason = parse_label(reply, names)
            w.writerow([it.video_id, label or "", reason, round(ms)])
            f.flush()
            print(f"[{i}/{len(items)}] {it.video_id} -> {label} ({ms:.0f} ms)", flush=True)


def cmd_student(args) -> None:
    """Chunking-class student: frozen frame embedding + side signals, nested-CV comparison."""
    import csv

    from threadpoolctl import threadpool_limits

    from vclf.evaluate import l2norm
    from vclf.models import load_encoder
    from vclf.speech import speech_features
    from vclf.student import fused_cv

    threadpool_limits(args.threads)
    classes = yaml.safe_load(Path(args.chunk_config).read_text())["classes"]
    names = list(classes)
    with open(args.labels) as f:
        lab = {r["video_id"]: r["label"] for r in csv.DictReader(f) if r["label"] in names}
    cache = Path(args.cache)
    items = [it for it in _items(args) if it.video_id in lab]
    kept, rows = load_cached(cache, args.clip_model, args.frames, args.mode, items)
    ids = [it.video_id for it in kept]
    y = np.array([names.index(lab[v]) for v in ids])
    X_clip = l2norm(np.stack([pool_frames(r["frame_emb"]) for r in rows]))
    dur = {v: float(r["duration"]) for v, r in zip(ids, rows)}
    blocks_all = {
        "clip": X_clip,
        "speech": np.stack([speech_features(Path(args.data) / "subtitles" / f"{v}.srt", dur[v]) for v in ids]),
        "packets": np.stack([np.load(cache / "meta" / f"{v}.npz")["x"] for v in ids]),
        "motion": np.stack([np.load(cache / "s3d" / f"{v}.npz")["x"] for v in ids]),
    }
    cost = {
        "clip": float(np.median([float(r["decode_ms"]) + float(r["encode_ms"]) for r in rows])),
        "speech": 1.0,
        "packets": float(np.median([float(np.load(cache / "meta" / f"{v}.npz")["ms"]) for v in ids])),
        "motion": float(np.median([float(np.load(cache / "s3d" / f"{v}.npz")["decode_ms"]) + float(np.load(cache / "s3d" / f"{v}.npz")["encode_ms"]) for v in ids])),
    }
    print(f"n={len(y)} videos, {len(set(y))} classes present, labels={args.labels}", flush=True)

    enc = load_encoder(args.clip_model, device=args.device)
    _, C = enc.class_embeddings({c: spec["prompts"] for c, spec in classes.items()})
    del enc
    zs = zero_shot(X_clip, C)
    blocks_all["zs"] = X_clip @ C.T  # learned recalibration of the zero-shot scores
    cost["zs"] = 0.0
    results = {"zero_shot_clip": {"pred": zs, "cost_ms": cost["clip"], "weights": None}}
    for combo in args.sets.split(";"):
        bl = {b: blocks_all[b] for b in combo.split("+")}
        pred, chosen = fused_cv(bl, y, len(names), repeats=args.repeats)
        # zs is derived from the clip embedding, so a zs-anchored model still pays the clip cost
        results[combo] = {"pred": pred, "cost_ms": sum(cost[b] for b in bl) + (cost["clip"] if "zs" in bl and "clip" not in bl else 0),
                          "weights": chosen}
        print(f"  done {combo}", flush=True)

    base = results["clip"]["pred"] if "clip" in results else zs
    summary = {}
    print(f"\n{'model':<34}{'acc':>7}{'macroF1':>9}{'  dF1 vs clip [95% CI]':<26}{'ms':>7}  typical weights")
    for k, v in results.items():
        r = report(y, v["pred"], list(range(len(names))))
        d = paired_bootstrap_diff(y, base, v["pred"], macro_f1)
        w = ""
        if v["weights"]:
            import collections
            w = str(collections.Counter(tuple(sorted(x.items())) for x in v["weights"]).most_common(1)[0][0])
        summary[k] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "macro_f1_ci95": r["macro_f1_ci95"],
                      "minus_clip": d, "cost_ms": v["cost_ms"], "per_class_f1": r["per_class_f1"]}
        print(f"{k:<34}{r['accuracy']:>7.3f}{r['macro_f1']:>9.3f}  {d['mean']:+.3f} [{d['ci95'][0]:+.2f},{d['ci95'][1]:+.2f}]   {v['cost_ms']:>6.0f}  {w}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"labels": args.labels, "n": int(len(y)), "classes": names, "results": summary}, indent=2))
    print(f"\nwrote {out}")


def cmd_agree(args) -> None:
    """Inter-annotator agreement (Cohen's kappa) and consensus labels for training."""
    import csv

    from vclf.agreement import consensus, disagreement_matrix, pairwise, read_labels

    classes = list(yaml.safe_load(Path(args.chunk_config).read_text())["classes"])
    ann = Path(args.annotations)
    claude = read_labels(ann / "labels_claude.csv")
    teacher = read_labels(ann / "teacher_labels.csv")
    draft = read_labels(ann / "chunking_draft.csv", col="draft_label")
    human = read_labels(ann / "labels_human.csv")  # your checks: video_id,label (optional)
    sources = {"claude": claude, "teacher_qwen3vl4b": teacher, "embedding_draft": draft}
    if human:
        sources["human"] = human
    rows = pairwise(sources)
    print(f"{'pair':<40}{'n':>4}{'agree':>8}{'kappa':>8}")
    for r in rows:
        print(f"{r['pair']:<40}{r['n']:>4}{r['agreement']:>8.3f}{r['cohen_kappa']:>8.3f}")

    m = disagreement_matrix(claude, teacher, classes)
    print("\nclaude (rows) vs teacher (cols):")
    print(" " * 20 + "".join(f"{c[:6]:>7}" for c in classes))
    for c, row in zip(classes, m):
        print(f"{c:<20}" + "".join(f"{x:>7}" for x in row))

    cons = consensus(claude, teacher, human)
    out = ann / "labels_consensus.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "label", "source"])
        w.writeheader()
        w.writerows(cons)
    import collections
    print("\nconsensus sources:", dict(collections.Counter(r["source"] for r in cons)))
    (ann / "agreement.json").write_text(json.dumps({"pairwise": rows, "claude_vs_teacher": m.tolist(), "classes": classes}, indent=2))
    print(f"wrote {out} and {ann / 'agreement.json'}")


def cmd_prompt_eval(args) -> None:
    """Score the chunking prompts (zero-shot PE-Core) on the dev split; --final scores test once."""
    import csv

    from vclf.evaluate import l2norm
    from vclf.models import load_encoder
    from vclf.prompt_eval import append_log, prompts_hash, score, test_already_run

    cfg = yaml.safe_load(Path(args.chunk_config).read_text())
    names = list(cfg["classes"])
    with open(args.labels) as f:
        lab = {r["video_id"]: r["label"] for r in csv.DictReader(f)}
    with open(args.split) as f:
        split = {r["video_id"]: r["split"] for r in csv.DictReader(f)}
    which = "test" if args.final else "dev"
    log = Path(args.log)
    if args.final and test_already_run(log) and not args.allow_retest:
        sys.exit(f"test split was already scored (see {log}); re-scoring it would turn it into a dev set")
    items = [it for it in _items(args) if split.get(it.video_id) == which and it.video_id in lab]
    kept, rows = load_cached(Path(args.cache), args.model, args.frames, args.mode, items)
    X = l2norm(np.stack([pool_frames(r["frame_emb"]) for r in rows]))
    y = np.array([names.index(lab[k.video_id]) for k in kept])
    enc = load_encoder(args.model, device=args.device)
    _, C = enc.class_embeddings(class_prompts(cfg))
    pred = (X @ C.T).argmax(1)
    res = score(y, pred, names)
    n = append_log(log, {"split": which, "prompts": prompts_hash(cfg["classes"]), "config": args.chunk_config,
                         "model": args.model, "note": args.note, **{k: res[k] for k in ("n", "accuracy", "macro_f1")}})
    print(f"[{which.upper()} | run #{n} in log | prompts {prompts_hash(cfg['classes'])}] "
          f"n={res['n']}  accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}")
    print("  per class:", "  ".join(f"{c} {v}" for c, v in res["per_class_correct"].items()))
    print("  confusions:", "; ".join(res["top_confusions"]) or "none")


def cmd_sheets(args) -> None:
    from vclf.frames import contact_sheet, sample_frames

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for it in _items(args):
        p = out / f"{it.video_id}.jpg"
        if not p.exists():
            contact_sheet(sample_frames(it.path, n=args.frames, mode="keyframe"), title=it.video_id).save(p, quality=80)
    print(f"contact sheets in {out}")


def cmd_predict(args) -> None:
    from vclf.frames import sample_frames
    from vclf.models import load_encoder

    cfg = yaml.safe_load(Path(args.prompts).read_text())
    enc = load_encoder(args.model, device=args.device, fp16=not args.fp32)
    names, C = enc.class_embeddings(class_prompts(cfg))
    strategies = {c: v.get("strategy", "") for c, v in cfg["classes"].items() if isinstance(v, dict)}
    for v in args.videos:
        s = sample_frames(v, n=args.frames, mode=args.mode)
        emb, _ = enc.encode_images(s.frames)
        sims = pool_frames(emb) @ C.T
        prob = np.exp(100 * (sims - sims.max()))
        prob /= prob.sum()
        order = np.argsort(-prob)
        top = names[order[0]]
        print(f"{v}: {top} (p={prob[order[0]]:.2f}); next: "
              + ", ".join(f"{names[i]} {prob[i]:.2f}" for i in order[1:3]))
        if top in strategies:
            print(f"  chunking strategy: {strategies[top]}")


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
    p.add_argument("--tip", action="store_true", help="also run the Tip-Adapter add-on (not part of the main method)")
    frame_args(p)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("features", help="Method 2: extract packet (A) + S3D motion (C) features")
    p.set_defaults(fn=cmd_features)

    p = sub.add_parser("cascade", help="compare Method 1 (CLIP) vs Method 2 (multimodal cascade)")
    p.add_argument("--clip-model", default="pe-core-b16", choices=ALL_MODELS)
    p.add_argument("--prompts", default="configs/domain_prompts.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--b-head", choices=["tip", "probe"], default="tip", help="stage-B head on CLIP features")
    frame_args(p)
    p.set_defaults(fn=cmd_cascade)

    p = sub.add_parser("probe", help="compare probing strategies (nested CV, same folds)")
    p.add_argument("--models", default="pe-core-b16", help="comma list; join encoders with + to concatenate")
    p.add_argument("--prompts", default="configs/domain_prompts.yaml")
    p.add_argument("--out", default="results/probes")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--heads", default=None, help="comma list of heads (default: all applicable)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for BLAS/torch")
    frame_args(p)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("annotate", help="draft chunking-class labels; --validate scores your edits")
    p.add_argument("--models", default="pe-core-b16,qwen3vl-emb-2b", help="two encoders vote")
    p.add_argument("--chunk-config", default="configs/chunking_classes.yaml")
    p.add_argument("--out", default="results/annotations")
    p.add_argument("--min-conf", type=float, default=0.5)
    p.add_argument("--min-margin", type=float, default=0.15)
    p.add_argument("--no-sheets", action="store_true")
    p.add_argument("--validate", action="store_true", help="score final_label column of the draft")
    frame_args(p)
    p.set_defaults(fn=cmd_annotate)

    p = sub.add_parser("teach", help="teacher VLM labels chunking classes (offline, resumable)")
    p.add_argument("--chunk-config", default="configs/chunking_classes.yaml")
    p.add_argument("--out", default="results/annotations/teacher_labels.csv")
    frame_args(p)
    p.set_defaults(fn=cmd_teach)

    p = sub.add_parser("student", help="chunking-class student: embedding + speech/packets/motion (nested CV)")
    p.add_argument("--labels", default="results/annotations/labels_claude.csv", help="CSV video_id,label")
    p.add_argument("--chunk-config", default="configs/chunking_classes.yaml")
    p.add_argument("--clip-model", default="pe-core-b16", choices=ALL_MODELS)
    p.add_argument("--sets", default="clip;clip+speech;clip+packets;clip+motion;clip+speech+packets;zs;zs+speech;zs+speech+clip")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/student/student.json")
    frame_args(p)
    p.set_defaults(fn=cmd_student)

    p = sub.add_parser("agree", help="annotator agreement (kappa) + consensus labels")
    p.add_argument("--annotations", default="results/annotations")
    p.add_argument("--chunk-config", default="configs/chunking_classes.yaml")
    p.set_defaults(fn=cmd_agree)

    p = sub.add_parser("prompt-eval", help="score chunking prompts on dev split (--final: test, once)")
    p.add_argument("--chunk-config", default="configs/chunking_classes.yaml")
    p.add_argument("--labels", default="results/annotations/labels_rules_v2.csv")
    p.add_argument("--split", default="results/annotations/split.csv")
    p.add_argument("--model", default="pe-core-b16", choices=ALL_MODELS)
    p.add_argument("--log", default="results/prompt_eval/log.jsonl")
    p.add_argument("--note", default="")
    p.add_argument("--final", action="store_true", help="score the held-out TEST split (do this once)")
    p.add_argument("--allow-retest", action="store_true")
    frame_args(p)
    p.set_defaults(fn=cmd_prompt_eval)

    p = sub.add_parser("sheets", help="contact sheets for manual labelling")
    p.add_argument("--out", default="results/sheets")
    p.add_argument("--frames", type=int, default=8)
    p.set_defaults(fn=cmd_sheets)

    p = sub.add_parser("predict", help="classify video files (zero-shot)")
    p.add_argument("videos", nargs="+")
    p.add_argument("--model", default="pe-core-b16", choices=ALL_MODELS)
    p.add_argument("--prompts", default="configs/chunking_classes.yaml")
    frame_args(p)
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
