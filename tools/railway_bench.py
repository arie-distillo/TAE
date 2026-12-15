#!/usr/bin/env python3
"""
tools/railway_bench.py — what a Railway host gives TAE, before TAE is deployed there.

Reports, in one run:
  • the host: CPU model, native bfloat16 (AMX / AVX512-BF16), cgroup CPU and memory limits;
  • the build: ffmpeg and exiftool present, model weights baked in (<repo>/.hf), offline mode;
  • OmDet-Turbo: load time, then whole-frame detector calls at each thread count (median, p90);
  • Qwen3-VL-2B: load time, then class questions (P(yes), the track check) per dtype;
  • memory: process RSS after each model and the cgroup's peak (what the OOM killer sees).

Timings do not depend on picture content at a fixed size (the detector resizes every
frame to its input size; the VLM sees a fixed-size crop), so a generated frame is used
unless --image gives a real one.  Accuracy is not measured here: for that, copy the
od_verifier set to the host and run tools/vlm_dtype_check.py.

float32 is tried only when the memory limit leaves room for it (~11 GB with the
detector loaded); otherwise it is reported as skipped, with the reason.

On Railway this runs as the temporary `tae-bench` service (start command
    python tools/railway_bench.py --repeat 10; sleep infinity).
Locally:
    python tools/railway_bench.py --repeat 3
    python tools/railway_bench.py --image frame.jpg --od-threads 4,8 --dtypes bfloat16,float32

Output: a readable summary, then one line  RAILWAY_BENCH {json}  for collecting runs;
also saved to $DATA_DIR/bench/ when that folder can be written.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2                                   # noqa: E402
import numpy as np                           # noqa: E402

from config import settings                  # noqa: E402  (sets HF_HOME when .hf is baked in)
from core.host import host_report, host_summary   # noqa: E402

CLASSES = ["car", "truck", "person"]
QUESTION = "Target: car. Is the object at the centre of the image a match? Answer Yes or No."
FP32_NEED_GB = 11.0          # VLM float32 (~8.5) + detector (~1) + runtime (~1.5)


# ── helpers ──────────────────────────────────────────────────────────────────

def _rss_gb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1e6, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)


def _cgroup_peak_gb() -> float | None:
    for p in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            return round(int(Path(p).read_text().strip()) / 1e9, 2)
        except (OSError, ValueError):
            continue
    return None


def _stats(times_s: list[float]) -> dict:
    t = sorted(times_s)
    p90 = t[min(len(t) - 1, int(round(0.9 * (len(t) - 1))))]
    return {"n": len(t), "median_s": round(statistics.median(t), 3),
            "p90_s": round(p90, 3), "min_s": round(t[0], 3), "max_s": round(t[-1], 3)}


def _tool_version(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
        return out.strip().splitlines()[0] if out.strip() else "present"
    except Exception:                                    # noqa: BLE001
        return "present (version check failed)"


def _dir_gb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*")
                     if f.is_file() and not f.is_symlink()) / 1e9, 2)   # snapshots/ are symlinks


def synthetic_frame(w: int = 1458, h: int = 820, seed: int = 0) -> tuple[np.ndarray, list]:
    """Textured ground with a road and a few car-sized blocks; returns (frame, car boxes)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(110, 18, (h // 8, w // 8, 3)).clip(0, 255).astype(np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    img[:, :, 1] = cv2.add(img[:, :, 1], 25)                     # greenish field
    cv2.rectangle(img, (0, h // 2 - 60), (w, h // 2 + 60), (90, 90, 95), -1)   # road
    boxes = []
    for i, colour in enumerate([(235, 235, 235), (40, 40, 45), (30, 30, 170), (160, 120, 40)]):
        x, y = 200 + i * 300, h // 2 - 25 + (i % 2) * 20
        cv2.rectangle(img, (x + 4, y + 6), (x + 94, y + 46), (50, 50, 50), -1)   # shadow
        cv2.rectangle(img, (x, y), (x + 90, y + 40), colour, -1)
        cv2.rectangle(img, (x + 25, y + 6), (x + 60, y + 34), [c // 2 + 40 for c in colour], -1)
        boxes.append((x, y, x + 90, y + 40))
    return img, boxes


def crop_around(img: np.ndarray, box, pad: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    m = int(round(pad * max(x2 - x1, y2 - y1)))
    h, w = img.shape[:2]
    return img[max(0, y1 - m):min(h, y2 + m), max(0, x1 - m):min(w, x2 + m)].copy()


# ── stages ───────────────────────────────────────────────────────────────────

def bench_build() -> dict:
    hf = Path(os.environ.get("HF_HOME", ""))
    baked = ROOT / ".hf"
    return {
        "ffmpeg":           _tool_version(["ffmpeg", "-version"]),
        "exiftool":         _tool_version(["exiftool", "-ver"]),
        "hf_home":          str(hf) if str(hf) else None,
        "hf_offline":       os.environ.get("HF_HUB_OFFLINE"),
        "weights_baked":    baked.is_dir(),
        "weights_baked_gb": _dir_gb(baked) if baked.is_dir() else 0.0,
        "python":           sys.version.split()[0],
    }


def bench_detector(frame: np.ndarray, threads_list: list[int], repeat: int) -> dict:
    from ai.detectors import OmDetTurboDetector
    out: dict = {"model": settings.OD_MODEL_ID, "frame": f"{frame.shape[1]}x{frame.shape[0]}",
                 "num_queries": settings.OD_NUM_QUERIES, "runs": {}}
    det = OmDetTurboDetector(threads=threads_list[0])
    t0 = time.perf_counter()
    det.load()
    out["load_s"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    det.prepare(CLASSES)
    out["prepare_s"] = round(time.perf_counter() - t0, 1)
    for th in threads_list:
        det.threads = th
        det.detect(frame, CLASSES, settings.OD_CONFIDENCE)              # warm-up at this count
        times, n_boxes = [], 0
        for _ in range(repeat):
            t0 = time.perf_counter()
            n_boxes = len(det.detect(frame, CLASSES, settings.OD_CONFIDENCE))
            times.append(time.perf_counter() - t0)
        out["runs"][str(th)] = {**_stats(times), "boxes": n_boxes}
        print(f"  detector  {th:>2} threads: median {out['runs'][str(th)]['median_s']:.2f} s, "
              f"p90 {out['runs'][str(th)]['p90_s']:.2f} s")
    out["rss_gb"] = _rss_gb()
    return out


def bench_vlm(crops: list[np.ndarray], dtype: str, threads: int, repeat: int,
              mem_limit_gb: float | None) -> dict:
    from ai.track_vlm import LocalVLM, resolve_vlm_dtype
    resolved = resolve_vlm_dtype(dtype)
    if resolved == "float32":
        room = mem_limit_gb
        if room is None:                                     # no cgroup limit: use physical RAM
            try:
                room = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
            except (ValueError, OSError):
                room = None
        if room is not None and room < FP32_NEED_GB:
            return {"dtype": dtype, "skipped": f"float32 needs ~{FP32_NEED_GB:g} GB, "
                                               f"limit is {room:.1f} GB"}
    vlm = LocalVLM(dtype=dtype, threads=threads)
    t0 = time.perf_counter()
    vlm.load()
    out = {"model": settings.LOCAL_VLM_MODEL, "dtype": dtype, "resolved": vlm.mode,
           "threads": threads, "load_s": round(time.perf_counter() - t0, 1)}
    t0 = time.perf_counter()
    vlm.p_yes(crops[0], QUESTION)
    out["first_call_s"] = round(time.perf_counter() - t0, 2)
    times, answers = [], []
    for i in range(repeat):
        t0 = time.perf_counter()
        answers.append(round(vlm.p_yes(crops[i % len(crops)], QUESTION), 3))
        times.append(time.perf_counter() - t0)
    out.update(_stats(times))
    out["p_yes"] = answers[:len(crops)]
    out["rss_gb"] = _rss_gb()
    print(f"  VLM {vlm.mode:>8} {threads:>2} threads: median {out['median_s']:.2f} s, "
          f"p90 {out['p90_s']:.2f} s, load {out['load_s']:.0f} s, RSS {out['rss_gb']} GB")
    del vlm
    gc.collect()
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark TAE's local models on this host.")
    ap.add_argument("--repeat", type=int, default=10, help="timed calls per setting (default 10)")
    ap.add_argument("--image", help="a real frame to use instead of the generated one")
    ap.add_argument("--od-threads", default=None,
                    help="comma list of detector thread counts (default: 4 and OD_THREADS)")
    ap.add_argument("--vlm-threads", type=int, default=settings.LOCAL_VLM_THREADS)
    ap.add_argument("--dtypes", default="bfloat16,float32",
                    help="VLM dtypes to try, in order (float32 skipped when it cannot fit)")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--out", help="also write the JSON report here")
    args = ap.parse_args()

    report: dict = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "railway": {k: os.environ.get(k) for k in
                                ("RAILWAY_SERVICE_NAME", "RAILWAY_DEPLOYMENT_ID",
                                 "RAILWAY_REPLICA_REGION", "RAILWAY_GIT_COMMIT_SHA")
                                if os.environ.get(k)}}
    print(f"Host:  {host_summary()}")
    report["host"] = host_report()
    print(f"Memory policy: {report['host']['memory_policy']}")
    report["build"] = bench_build()
    b = report["build"]
    print(f"Build: ffmpeg={'yes' if b['ffmpeg'] else 'MISSING'}, "
          f"exiftool={'yes' if b['exiftool'] else 'MISSING'}, "
          f"weights baked={b['weights_baked']} ({b['weights_baked_gb']} GB), offline={b['hf_offline']}")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"cannot read {args.image}", file=sys.stderr)
            return 2
        _, boxes = synthetic_frame()
        h, w = frame.shape[:2]
        boxes = [(w // 2 - 60, h // 2 - 30, w // 2 + 60, h // 2 + 30)]   # centre crop
    else:
        frame, boxes = synthetic_frame()
    crops = [crop_around(frame, bx, settings.TRACK_VLM_CROP_PAD) for bx in boxes]

    default_th = sorted({4, int(settings.OD_THREADS)})
    threads = [int(t) for t in args.od_threads.split(",")] if args.od_threads else default_th
    print(f"Detector ({settings.OD_MODEL_ID}), {args.repeat} calls per setting:")
    try:
        report["detector"] = bench_detector(frame, threads, args.repeat)
    except Exception as exc:                                         # noqa: BLE001
        report["detector"] = {"error": repr(exc)}
        print(f"  detector FAILED: {exc!r}")

    report["vlm"] = []
    if not args.skip_vlm:
        print(f"VLM ({settings.LOCAL_VLM_MODEL}), {args.repeat} calls per dtype:")
        for dt in [d.strip() for d in args.dtypes.split(",") if d.strip()]:
            try:
                r = bench_vlm(crops, dt, args.vlm_threads, args.repeat,
                              report["host"]["cgroup_mem_gb"])
            except Exception as exc:                                  # noqa: BLE001
                r = {"dtype": dt, "error": repr(exc)}
                print(f"  VLM {dt} FAILED: {exc!r}")
            if "skipped" in r:
                print(f"  VLM {dt}: skipped ({r['skipped']})")
            report["vlm"].append(r)

    report["memory"] = {"rss_now_gb": _rss_gb(),
                        "rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
                        "cgroup_peak_gb": _cgroup_peak_gb(),
                        "cgroup_limit_gb": report["host"]["cgroup_mem_gb"]}
    m = report["memory"]
    print(f"Memory: process peak {m['rss_peak_gb']} GB, cgroup peak {m['cgroup_peak_gb']} GB, "
          f"limit {m['cgroup_limit_gb']} GB")

    line = json.dumps(report, separators=(",", ":"))
    print("RAILWAY_BENCH " + line, flush=True)

    targets = [Path(args.out)] if args.out else []
    data_dir = Path(settings.DATA_DIR)
    if data_dir.is_dir() and os.access(data_dir, os.W_OK):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        targets.append(data_dir / "bench" / f"bench_{stamp}.json")
    for t in targets:
        try:
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"saved {t}")
        except OSError as exc:
            print(f"could not save {t}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
