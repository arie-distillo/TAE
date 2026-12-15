#!/usr/bin/env python3
"""
deploy/prefetch_models.py — download the local models into <repo>/.hf at build time.

Run by the Railway build (railway.json buildCommand) and by the fallback Dockerfile.
At runtime config.py sees <repo>/.hf and points Hugging Face at it, offline, so the
container never downloads weights and starts the same way on every host.

The model IDs come from config.py (OD_MODEL_ID, LOCAL_VLM_MODEL), so they cannot
drift from what the app loads.  CLIP is not fetched: only anomaly missions load it,
and it downloads itself on first use.

Exits non-zero on any failure, so a broken download fails the build instead of
deploying a container that would try to fetch models at startup.

    python deploy/prefetch_models.py            # both models
    python deploy/prefetch_models.py --no-vlm   # detector only (TRACK_VLM_BACKEND=remote/off)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_DIR = ROOT / ".hf"

# Must be set before huggingface_hub is imported.
os.environ["HF_HOME"] = str(HF_DIR)
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
sys.path.insert(0, str(ROOT / "src"))


def _size_gb(path: Path) -> float:
    # the HF cache holds each file once under blobs/; snapshots/ are symlinks to them
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink()) / 1e9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-vlm", action="store_true", help="skip the local VLM")
    args = ap.parse_args()

    from config import settings
    from huggingface_hub import snapshot_download

    models = [settings.OD_MODEL_ID]
    if not args.no_vlm:
        models.append(settings.LOCAL_VLM_MODEL)

    HF_DIR.mkdir(parents=True, exist_ok=True)
    for model_id in models:
        t0 = time.perf_counter()
        try:
            snapshot_download(model_id, allow_patterns=[
                "*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja",
                "tokenizer*", "merges*", "vocab*"])
        except Exception as exc:                     # network, auth, disk
            print(f"prefetch: {model_id} FAILED: {exc}", file=sys.stderr)
            return 1
        print(f"prefetch: {model_id} in {time.perf_counter() - t0:.0f} s")

    print(f"prefetch: {HF_DIR} holds {_size_gb(HF_DIR):.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
