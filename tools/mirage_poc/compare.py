"""
tools/mirage_poc/compare.py — score several harness runs against one labels file.

    python tools/mirage_poc/compare.py --labels labels.json --classes "car:truck|bus" RUN_DIR [RUN_DIR ...]

Each RUN_DIR is the --out folder of a `mirage_poc.py run` (it must hold detections.json and
run.json).  Detections are kept at a low score on purpose; this script sweeps the score
threshold and reports the best-F1 point and the fixed 0.25 point for every run and tile size.
Note: the best-F1 threshold is chosen on the same frames it is scored on, so it is optimistic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mirage_poc as mp  # noqa: E402


def prf(dets, ref, classes, thr, iou, stage):
    tot = {"tp": 0, "fp": 0, "fn": 0}
    for r in mp.score([d for d in dets if d["score"] >= thr], ref, classes, iou, stage).values():
        for k in tot:
            tot[k] += r[k]
    p = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else 0.0
    r = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--stage", default="name only", choices=list(mp.STAGES))
    ap.add_argument("--out", help="also write the table to this markdown file")
    a = ap.parse_args()
    classes = mp.parse_classes(a.classes)
    ref = mp.load_labels(Path(a.labels), classes)
    L = ["| Run | Tile px | Best F1 | at score | Precision | Recall | TP / FP / FN | P / R at 0.25 | ms/tile | tiles/frame |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for run in a.runs:
        run = Path(run)
        dets = json.loads((run / "detections.json").read_text(encoding="utf-8"))
        stats = json.loads((run / "run.json").read_text(encoding="utf-8"))["stats"]
        frames = {d["frame"] for d in dets} | set()
        sub = {k: v for k, v in ref.items()} if not frames else ref
        for s in stats:
            d = [x for x in dets if x["tile_size"] == s["tile_size"]]
            best = max(((prf(d, sub, classes, t, a.iou, a.stage), t) for t in np.arange(0.05, 0.95, 0.05)),
                       key=lambda x: (x[0][2], -x[1]))
            (p, r, f, tot), thr = best
            p25, r25, _, _ = prf(d, sub, classes, 0.25, a.iou, a.stage)
            L.append(f"| {run.name} | {s['tile_size']} | {f:.2f} | {thr:.2f} | {p:.0%} | {r:.0%} | "
                     f"{tot['tp']} / {tot['fp']} / {tot['fn']} | {p25:.0%} / {r25:.0%} | "
                     f"{np.median(s['ms'].get('describe', [0])):.0f} | {np.median(s['tiles_per_frame']):.0f} |")
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
