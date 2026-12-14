#!/usr/bin/env python3
"""
vlm_dtype_check.py — compare LOCAL_VLM_DTYPE settings of the track VLM on a
labelled verifier dataset (tools/od_verifier record format).

For each dtype it loads the production LocalVLM, asks the production class
question about the production crop (tight20) of every candidate, and reports
accuracy against the reference labels at TRACK_VLM_THRESHOLD, seconds per crop,
process memory, and how far each candidate's P(yes) moves from the first dtype.

    python tools/vlm_dtype_check.py --data tools/od_verifier/data/omdet_wf --dtypes float32 bfloat16
    python tools/vlm_dtype_check.py --data ... --dtypes bfloat16 --limit 40 --query activetrack

Each dtype is loaded in its own process run in turn, so memory figures are not
mixed; results are written to <data>/eval/vlm_dtype_<dtype>.jsonl and reused
by later runs (delete the file to re-measure).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def candidates(data: Path, query: str | None, limit: int | None):
    queries = json.loads((data / "queries.json").read_text(encoding="utf-8"))
    rows = []
    for line in (data / "candidates.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("teacher_valid") is False or r.get("teacher") is None:
            continue
        if query and r["query_id"] != query:
            continue
        r["classes"] = queries.get(r["query_id"], {}).get("object_classes") or [r.get("label")]
        rows.append(r)
    if limit and len(rows) > limit:              # spread over the whole set
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def run_one(data: Path, dtype: str, rows: list, threads: int | None) -> Path:
    """Score rows with one dtype (in this process); returns the results file."""
    import cv2
    import psutil
    from ai.track_vlm import LocalVLM, class_question, crop_box

    out = data / "eval" / f"vlm_dtype_{dtype}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]
    if not todo:
        return out
    vlm = LocalVLM(dtype=dtype, threads=threads)
    t0 = time.perf_counter()
    vlm.load()
    load_s = time.perf_counter() - t0
    proc = psutil.Process()
    print(f"[{dtype}] loaded as {vlm.mode} in {load_s:.0f} s, "
          f"rss {proc.memory_info().rss / 2**20:.0f} MB; {len(todo)} crop(s)", flush=True)
    with out.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            img = cv2.imread(str(data / r["tile"]))
            crop = crop_box(img, r["bbox"])
            t = time.perf_counter()
            p = vlm.p_yes(crop, class_question(r["classes"]))
            s = time.perf_counter() - t
            rec = {"id": r["id"], "query": r["query_id"], "teacher": bool(r["teacher"]),
                   "p": round(p, 4), "s": round(s, 2),
                   "rss_mb": round(proc.memory_info().rss / 2**20), "load_s": round(load_s, 1)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[{dtype}] {i}/{len(todo)}  {s:.1f} s/crop", flush=True)
    return out


def report(data: Path, dtypes: list, rows: list, threshold: float):
    ids = [r["id"] for r in rows]
    res = {}
    for dt in dtypes:
        f = data / "eval" / f"vlm_dtype_{dt}.jsonl"
        recs = {}
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                recs[r["id"]] = r
        res[dt] = recs
    ids = [i for i in ids if all(i in res[dt] for dt in dtypes)]
    if not ids:
        print("nothing to compare")
        return
    ref = dtypes[0]
    print(f"\n{len(ids)} crop(s), threshold {threshold}, P(yes) differences against {ref}\n")
    print(f"{'dtype':10s} {'correct':>9s} {'targets kept':>13s} {'non-targets rejected':>21s} "
          f"{'s/crop':>7s} {'rss MB':>7s} {'|ΔP| mean':>10s} {'|ΔP| max':>9s} {'flips':>6s}")
    for dt in dtypes:
        R = [res[dt][i] for i in ids]
        pos = [r for r in R if r["teacher"]]
        neg = [r for r in R if not r["teacher"]]
        ok = sum((r["p"] >= threshold) == r["teacher"] for r in R)
        kept = sum(r["p"] >= threshold for r in pos)
        rej = sum(r["p"] < threshold for r in neg)
        secs = sorted(r["s"] for r in R)
        med = secs[len(secs) // 2]
        rss = max(r["rss_mb"] for r in R)
        d = [abs(res[dt][i]["p"] - res[ref][i]["p"]) for i in ids]
        flips = sum((res[dt][i]["p"] >= threshold) != (res[ref][i]["p"] >= threshold) for i in ids)
        print(f"{dt:10s} {ok:4d}/{len(R):<4d} {kept:8d}/{len(pos):<4d} {rej:15d}/{len(neg):<5d} "
              f"{med:7.1f} {rss:7d} {sum(d) / len(d):10.3f} {max(d):9.3f} {flips:6d}")
    print("\ns/crop is the median; correct/kept/rejected are against the dataset's reference labels.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dtypes", nargs="+", default=["float32", "bfloat16"])
    ap.add_argument("--query", default=None, help="only this query_id")
    ap.add_argument("--limit", type=int, default=None, help="at most this many crops")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--_one", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    rows = candidates(a.data, a.query, a.limit)
    if a._one:
        run_one(a.data, a._one, rows, a.threads)
        return
    for dt in a.dtypes:            # one process per dtype: clean memory figures
        cmd = [sys.executable, __file__, "--data", str(a.data), "--_one", dt]
        for k in ("query", "limit", "threads"):
            if getattr(a, k) is not None:
                cmd += [f"--{k}", str(getattr(a, k))]
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
    from config import settings
    report(a.data, a.dtypes, rows,
           a.threshold if a.threshold is not None else settings.TRACK_VLM_THRESHOLD)


if __name__ == "__main__":
    main()
