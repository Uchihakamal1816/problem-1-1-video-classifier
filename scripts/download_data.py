"""Download the VideoMME 10% sample from Hugging Face and verify SHA-256 checksums.

Usage: python scripts/download_data.py [--out data/videomme] [--skip-verify]
Idempotent: files already present are not re-downloaded.
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

# Fail fast on a dead connection instead of hanging forever; we retry below.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from huggingface_hub import snapshot_download  # noqa: E402

REPO_ID = "aintropy-ai/video-mme-sample10"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(root: Path) -> int:
    bad = 0
    for line in (root / "checksums.sha256").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*").strip()
        f = root / name
        if not f.exists():
            print(f"MISSING  {name}")
            bad += 1
        elif sha256(f) != digest:
            print(f"BAD      {name}")
            bad += 1
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/videomme")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--retries", type=int, default=10)
    args = ap.parse_args()

    # Partial files are resumed on each retry, so a flaky connection only costs time.
    for attempt in range(1, args.retries + 1):
        try:
            root = Path(snapshot_download(REPO_ID, repo_type="dataset", local_dir=args.out))
            break
        except Exception as exc:
            if attempt == args.retries:
                raise
            wait = min(60, 5 * attempt)
            print(f"download attempt {attempt} failed ({type(exc).__name__}: {exc}); retrying in {wait}s")
            time.sleep(wait)
    print(f"Downloaded to {root}")
    if args.skip_verify:
        return
    bad = verify(root)
    if bad:
        sys.exit(f"{bad} file(s) failed checksum verification")
    print("All checksums OK")


if __name__ == "__main__":
    main()
