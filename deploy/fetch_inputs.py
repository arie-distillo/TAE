#!/usr/bin/env python3
"""
deploy/fetch_inputs.py — download input videos onto the deployed TAE's volume.

A deployed TAE reads files only from its own disk, so test clips are fetched into
$DATA_DIR/input/ (default /data/input) at container start, before the app.  Files that
are already there with a plausible size are skipped, so restarts cost nothing.

    TAE_INPUT_FILES="name.mp4=gdrive:<file id>;other.mov=https://host/path.mov"

Small sidecars kept in the repo under deploy/inputs/ (e.g. <stem>.camera.json, the
camera of a cropped clip) are copied next to the videos on every start, so a fix in the
repo reaches the volume.

A gdrive: source must be readable by link ("Anyone with the link: Viewer").  The script
never fails the start: errors are logged and the app starts anyway.

Railway start command:  python deploy/fetch_inputs.py; cd src && python main.py
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

GDRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
CHUNK = 4 << 20


def parse(spec: str) -> list[tuple[str, str]]:
    """'a.mp4=gdrive:ID;b.mov=https://...' -> [(name, url), ...]; bad entries are skipped."""
    out = []
    for item in (spec or "").split(";"):
        name, sep, src = item.strip().partition("=")
        name, src = name.strip(), src.strip()
        if not sep or not name or not src or "/" in name or "\\" in name or name.startswith("."):
            if item.strip():
                print(f"fetch_inputs: skipping malformed entry {item.strip()!r}")
            continue
        if src.startswith("gdrive:"):
            src = GDRIVE_URL.format(id=src[len("gdrive:"):])
        out.append((name, src))
    return out


def fetch(name: str, url: str, dest_dir: Path) -> bool:
    dest = dest_dir / name
    if dest.is_file() and dest.stat().st_size > 1 << 20:
        print(f"fetch_inputs: {name} already present ({dest.stat().st_size / 1e6:.0f} MB)")
        return True
    tmp = dest.with_name(dest.name + ".part")
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tae-fetch-inputs"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ctype = r.headers.get("Content-Type", "")
            if ctype.startswith("text/html"):
                # Drive answers a private (or quota-limited) file with a sign-in / warning page
                print(f"fetch_inputs: {name}: got an HTML page, not the file "
                      f"(is it shared 'Anyone with the link'?)")
                return False
            with open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, CHUNK)
        tmp.replace(dest)
    except Exception as exc:                              # network, HTTP error, disk
        print(f"fetch_inputs: {name} FAILED: {exc}")
        tmp.unlink(missing_ok=True)
        return False
    size = dest.stat().st_size
    print(f"fetch_inputs: {name} {size / 1e6:.0f} MB in {time.perf_counter() - t0:.0f} s")
    return True


REPO_INPUTS = Path(__file__).resolve().parent / "inputs"


def copy_sidecars(dest_dir: Path, src_dir: Path = REPO_INPUTS) -> int:
    """Copy deploy/inputs/*.json next to the videos (overwriting: the repo is the source)."""
    n = 0
    for f in sorted(src_dir.glob("*.json")) if src_dir.is_dir() else []:
        try:
            shutil.copyfile(f, dest_dir / f.name)
            n += 1
        except OSError as exc:
            print(f"fetch_inputs: sidecar {f.name} FAILED: {exc}")
    if n:
        print(f"fetch_inputs: {n} sidecar(s) copied to {dest_dir}")
    return n


def main() -> int:
    files = parse(os.environ.get("TAE_INPUT_FILES", ""))
    dest_dir = Path(os.environ.get("TAE_INPUT_DIR")
                    or Path(os.environ.get("DATA_DIR", "data")) / "input")
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"fetch_inputs: cannot create {dest_dir}: {exc}")
        return 0
    copy_sidecars(dest_dir)
    if not files:
        return 0
    ok = sum(fetch(n, u, dest_dir) for n, u in files)
    print(f"fetch_inputs: {ok}/{len(files)} file(s) in {dest_dir}")
    return 0                                              # never block the app's start


if __name__ == "__main__":
    sys.exit(main())
