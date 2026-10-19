"""Video-level labels for the VideoMME sample.

The QA file has 3 rows per video; we collapse it to one row per video.
Targets:
  - "domain"        : VideoMME's 6 top-level domains (always available)
  - "sub_category"  : VideoMME's finer topic labels
  - any column of a user CSV (video_id,<label>) passed via labels_csv,
    e.g. hand-labelled chunking classes.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VideoItem:
    video_id: str
    path: Path
    labels: dict[str, str] = field(default_factory=dict)


def load_videomme(root: str | Path, labels_csv: str | Path | None = None) -> list[VideoItem]:
    root = Path(root)
    items: dict[str, VideoItem] = {}
    with (root / "qa" / "test.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            vid = row["video_id"]
            if vid not in items:
                items[vid] = VideoItem(
                    video_id=vid,
                    path=root / "videos" / f"{vid}.mp4",
                    labels={k: row[k] for k in ("domain", "sub_category", "duration")},
                )
    if labels_csv:
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                vid = row.pop("video_id")
                if vid in items:
                    items[vid].labels.update({k: v for k, v in row.items() if v})
    return sorted(items.values(), key=lambda x: x.video_id)


def available(items: list[VideoItem]) -> list[VideoItem]:
    """Videos whose file is fully downloaded (lets us run while the download is in progress)."""
    return [it for it in items if it.path.exists()]
