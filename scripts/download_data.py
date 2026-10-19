"""Download the VideoMME 10% sample from Hugging Face and verify SHA-256 checksums.

Usage: python scripts/download_data.py [--out data/videomme] [--skip-verify]
Idempotent: files already present are not re-downloaded.
"""
import argparse
import hashlib
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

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
    args = ap.parse_args()

    root = Path(snapshot_download(REPO_ID, repo_type="dataset", local_dir=args.out))
    print(f"Downloaded to {root}")
    if args.skip_verify:
        return
    bad = verify(root)
    if bad:
        sys.exit(f"{bad} file(s) failed checksum verification")
    print("All checksums OK")


if __name__ == "__main__":
    main()
