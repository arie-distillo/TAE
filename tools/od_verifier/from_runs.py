#!/usr/bin/env python
"""
from_runs.py — build a verifier dataset from local detector runs and ground-truth labels.

record.py builds datasets from Grounding DINO candidates with the remote VLM as the
reference.  This one uses what the local-detector work already has: detections from
tools/mirage_poc (e.g. OmDet-Turbo on whole frames) and hand or generator labels.
The reference verdict of each candidate is "matches a labelled object" (IoU >= 0.5),
so evaluate.py then measures a verifier against ground truth, not against Qwen.

    python tools/od_verifier/from_runs.py --frames out/activetrack/frames \
        --run out/od_compare/runs/omdet --labels out/od_compare/labels.json \
        --classes car --tile-size 1458 --query-id activetrack --out tools/od_verifier/data/omdet

Run once per clip with the same --out to put several clips in one dataset.

Candidates are the run's detections at --tile-size with score >= --min-score, after
keeping the top-scoring class where boxes overlap.  Boxes that overlap a labelled
object without matching it (part of an object, two objects in one box) are skipped:
they have no clear verdict.  A low --min-score (default 0.10)
keeps the detector's doubtful boxes, which are what a verifier has to sort out.
--max-pos / --max-neg cap the count per clip (evenly spaced over the clip).

Each candidate stores a window of the frame around it (--window px) as its tile.
The label of the matched object (e.g. "yellow car") goes to teacher_label, which
colour_report.py uses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from odv.dataset import Candidate, Dataset   # noqa: E402


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def top_class(dets: list[dict], thr: float = 0.5) -> list[dict]:
    keep: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(iou(d["bbox"], k["bbox"]) < thr for k in keep):
            keep.append(d)
    return keep


def spaced(items: list, n: int) -> list:
    if n <= 0 or len(items) <= n:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, n).astype(int)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="directory with the run's frames")
    ap.add_argument("--run", required=True, help="mirage_poc run directory (detections.json)")
    ap.add_argument("--labels", required=True, help="labels JSON {frame: [{label, bbox}]}")
    ap.add_argument("--classes", required=True, help="comma-separated target classes, e.g. 'cow,horse'")
    ap.add_argument("--tile-size", type=int, required=True, help="which input of the run (whole frame = its width)")
    ap.add_argument("--query-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.10)
    ap.add_argument("--max-pos", type=int, default=40)
    ap.add_argument("--max-neg", type=int, default=40)
    ap.add_argument("--window", type=int, default=480, help="side of the stored frame window, px")
    ap.add_argument("--min-side", type=int, default=6, help="skip boxes thinner than this, px")
    a = ap.parse_args(argv)

    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    dets = [d for d in json.loads((Path(a.run) / "detections.json").read_text(encoding="utf-8"))
            if d["tile_size"] == a.tile_size and d["score"] >= a.min_score]
    by_frame: dict[str, list] = {}
    for d in dets:
        by_frame.setdefault(d["frame"], []).append(d)

    pos, neg, skipped = [], [], 0
    for frame in sorted(labels):
        refs = labels[frame]
        for d in top_class(by_frame.get(frame, [])):
            b = d["bbox"]
            if min(b[2] - b[0], b[3] - b[1]) < a.min_side:
                continue
            m = [r for r in refs if iou(b, r["bbox"]) >= 0.5]
            if m:
                pos.append((frame, d, m[0]["label"]))
            elif any(iou(b, r["bbox"]) > 0 for r in refs):
                skipped += 1           # part of an object, or two objects in one box: no clear verdict
            else:
                neg.append((frame, d, ""))
    pos, neg = spaced(pos, a.max_pos), spaced(neg, a.max_neg)

    ds = Dataset.load(a.out) if (Path(a.out) / "candidates.jsonl").exists() else Dataset(a.out)
    ds.tiles_dir.mkdir(parents=True, exist_ok=True)
    have = {c.id for c in ds.candidates}
    new: list[Candidate] = []
    for k, (frame, d, ref_label) in enumerate(sorted(pos + neg, key=lambda t: (t[0], -t[1]["score"]))):
        cid = f"{a.query_id}_{Path(frame).stem}_{k:04d}"
        if cid in have:
            continue
        img = cv2.imread(str(Path(a.frames) / frame))
        if img is None:
            raise FileNotFoundError(Path(a.frames) / frame)
        H, W = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        side = min(max(a.window, 2 * max(x2 - x1, y2 - y1)), W, H)
        wx = int(min(max(0, (x1 + x2) / 2 - side / 2), W - side))
        wy = int(min(max(0, (y1 + y2) / 2 - side / 2), H - side))
        tile_rel = f"tiles/{cid}.jpg"
        cv2.imwrite(str(ds.root / tile_rel), img[wy:wy + side, wx:wx + side], [cv2.IMWRITE_JPEG_QUALITY, 95])
        new.append(Candidate(
            id=cid, frame=f"{a.query_id}/{frame}", tile=tile_rel, tile_x=wx, tile_y=wy, tile_w=side, tile_h=side,
            bbox=[x1 - wx, y1 - wy, x2 - wx, y2 - wy], label=d["class"], det_conf=float(d["score"]),
            query_id=a.query_id, teacher=bool(ref_label), teacher_conf=1.0, teacher_label=ref_label,
            teacher_reason="ground truth (IoU >= 0.5)",
        ))
    ds.append(new)
    ds.queries[a.query_id] = {"object_classes": classes, "canonical_label": classes[0] if len(classes) == 1 else "",
                              "source": str(a.run)}
    ds.meta.setdefault("reference", "ground-truth labels, not a remote VLM")
    ds.meta.setdefault("clips", {})[a.query_id] = {"run": str(a.run), "labels": str(a.labels),
                                                    "positives": len(pos), "negatives": len(neg),
                                                    "min_score": a.min_score}
    ds.save_queries(); ds.save_meta()
    print(f"{a.query_id}: {len(pos)} positives, {len(neg)} negatives, {skipped} skipped as partial overlaps "
          f"-> {ds.root} ({len(ds.candidates)} in total)")


if __name__ == "__main__":
    main()
