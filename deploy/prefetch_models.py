#!/usr/bin/env python3
"""
deploy/prefetch_models.py — download the local models into <repo>/.hf at build time.

Run as the Railway build command and by the fallback Dockerfile.
At runtime config.py sees <repo>/.hf and points Hugging Face at it, offline, so the
container never downloads weights and starts the same way on every host.

The model IDs come from config.py (OD_MODEL_ID, LOCAL_VLM_MODEL), so they cannot
drift from what the app loads.  CLIP is not fetched: only anomaly missions load it,
and it downloads itself on first use.

A model stored as one weights file larger than --shard-gb (Qwen3-VL-2B: 4.25 GB) is
re-sharded into <repo>/.hf/sharded/<org>--<name>/ (files of at most --shard-gb plus an
index), and the original file is removed from the cache.  ai/detectors.hf_load loads
that copy.  Reason: safetensors maps each file as one private mapping, and Railway's VM
runtime starts the guest with ~3.9 GB of RAM (growing on demand); the kernel refuses a
single private mapping larger than RAM + swap at that moment (ENOMEM, measured).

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


def reshard(model_id: str, snapshot: Path, shard_gb: float) -> Path | None:
    """Split a single-file safetensors checkpoint into shards of at most shard_gb.
    Returns the new folder, or None when the model needs no re-sharding."""
    import json
    import shutil
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights = snapshot / "model.safetensors"
    limit = int(shard_gb * 1e9)
    if not weights.exists() or weights.stat().st_size <= limit:
        return None
    out = HF_DIR / "sharded" / model_id.replace("/", "--")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in snapshot.iterdir():                                 # config, tokenizer, processor ...
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy2(f.resolve(), out / f.name)

    with safe_open(str(weights), framework="pt") as h:
        meta = h.metadata() or {"format": "pt"}
        keys = list(h.keys())
        groups, cur, size = [], [], 0
        for k in keys:                                           # group keys by byte size, in file order
            sl = h.get_slice(k)
            n = 1
            for d in sl.get_shape():
                n *= d
            nbytes = n * {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4,
                          "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}.get(sl.get_dtype(), 4)
            if cur and size + nbytes > limit:
                groups.append(cur)
                cur, size = [], 0
            cur.append(k)
            size += nbytes
        if cur:
            groups.append(cur)
        index = {"metadata": {"total_size": 0}, "weight_map": {}}
        for i, group in enumerate(groups, 1):
            name = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            tensors = {k: h.get_tensor(k).contiguous() for k in group}
            save_file(tensors, str(out / name), metadata=meta)
            index["metadata"]["total_size"] += sum(t.numel() * t.element_size() for t in tensors.values())
            index["weight_map"].update({k: name for k in group})
            del tensors
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    blob = weights.resolve()                                    # drop the 4 GB original from the image
    weights.unlink()
    if blob != weights and blob.exists():
        blob.unlink()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-vlm", action="store_true", help="skip the local VLM")
    ap.add_argument("--shard-gb", type=float, default=1.0,
                    help="re-shard single weight files larger than this (GB); 0 = never")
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
            snap = snapshot_download(model_id, allow_patterns=[
                "*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja",
                "tokenizer*", "merges*", "vocab*"])
        except Exception as exc:                     # network, auth, disk
            print(f"prefetch: {model_id} FAILED: {exc}", file=sys.stderr)
            return 1
        print(f"prefetch: {model_id} in {time.perf_counter() - t0:.0f} s")
        if args.shard_gb > 0:
            try:
                out = reshard(model_id, Path(snap), args.shard_gb)
            except Exception as exc:
                print(f"prefetch: re-sharding {model_id} FAILED: {exc}", file=sys.stderr)
                return 1
            if out is not None:
                n = len(list(out.glob("model-*.safetensors")))
                print(f"prefetch: {model_id} re-sharded into {n} files of <= {args.shard_gb:g} GB: {out}")

    print(f"prefetch: {HF_DIR} holds {_size_gb(HF_DIR):.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
