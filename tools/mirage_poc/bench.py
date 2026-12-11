"""
tools/mirage_poc/bench.py — time detector backends on this machine, nothing else running.

    python tools/mirage_poc/bench.py --frames-dir out/activetrack/frames --classes car yolox:models/yolox_tiny.onnx yoloe:models/yoloe26n_car.onnx

Reports ms per 640 px tile and per whole frame (median of the timed calls, after warm-up).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mirage_poc as mp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backends", nargs="+")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n", type=int, default=10, help="frames to time")
    a = ap.parse_args()
    classes = mp.parse_classes(a.classes)
    frames = mp.list_frames(Path(a.frames_dir))
    frames = frames[:: max(1, len(frames) // a.n)][: a.n]
    imgs = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in frames]
    tiles = [np.ascontiguousarray(mp._centre_tile(f, 640)[..., ::-1]) for f in frames]
    print("| Backend | ms per 640 tile | ms per whole frame |\n|---|---|---|")
    for spec in a.backends:
        model = mp.load_model(a.threads, spec, classes)
        out = []
        for batch in (tiles, imgs):
            for x in batch[:2]:
                model.describe(x, sections=["objects"], fields=["bbox", "score"])
            t = []
            for x in batch:
                t0 = time.perf_counter()
                model.describe(x, sections=["objects"], fields=["bbox", "score"])
                t.append((time.perf_counter() - t0) * 1000)
            out.append(np.median(t))
        print(f"| {spec} | {out[0]:.0f} | {out[1]:.0f} |", flush=True)


if __name__ == "__main__":
    main()
