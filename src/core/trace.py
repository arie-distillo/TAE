"""
core/trace.py — structured per-frame trace of the object-detection pipeline.

Every step a sampled frame goes through is written as one JSON line to
<mission>/trace.jsonl, with timings, and each frame the detector processes gets
one summary line in the console (logger "TAE.Trace").  The per-step INFO lines
that used to fill the console are now DEBUG.

Events (field "ev"):
  run_start     a stream or upload started
  indexed       frame written to the index          frame, video_s, index_ms
  od_skipped    frame replaced by a newer one       frame, by
  od_done       detector finished a frame           frame, video_s, wait_s, detect_s, boxes,
                                                    kept, tracks, new_tracks, skipped_total
  vlm_queued    track queued for the VLM check      track, label, waiting
  vlm_done      VLM verdict                         track, label, status, p_yes, attrs, run_s, wait_s
  vlm_click     on-click description                det, run_s, text
  error         a step failed                       step, frame, error

Read it with e.g.  python -c "import pandas as pd; print(pd.read_json('trace.jsonl', lines=True))"
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("TAE.Trace")

_lock = threading.Lock()
_path: Path | None = None


def set_mission_root(root: Path | None) -> None:
    """Trace into <root>/trace.jsonl (None: tracing off)."""
    global _path
    with _lock:
        _path = (Path(root) / "trace.jsonl") if root else None


def mem() -> dict:
    """Process RSS and system free memory in MB (psutil, if installed).  The models
    take 8-10 GB in float32; when RAM runs short Windows pages them and every call
    slows down several times, so od_done / vlm_done carry these numbers."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"rss_mb": round(psutil.Process().memory_info().rss / 2**20),
                "avail_mb": round(vm.available / 2**20), "ram_mb": round(vm.total / 2**20)}
    except Exception:
        return {}


def event(ev: str, **fields) -> None:
    if ev in ("od_done", "vlm_done", "vlm_click", "run_start", "run_end"):
        fields.update(mem())
    rec = {"t": datetime.now().isoformat(timespec="milliseconds"), "ev": ev, **fields}
    with _lock:
        if _path is None:
            return
        try:
            _path.parent.mkdir(parents=True, exist_ok=True)
            with _path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.debug("trace write failed: %s", exc)


def frame_summary(frame: str, video_s: float | None, wait_s: float, detect_s: float,
                  boxes: int, kept: int, tracks: int, new_tracks: int,
                  skipped_total: int) -> None:
    """One console line per processed frame, plus the od_done event."""
    event("od_done", frame=frame, video_s=video_s, wait_s=round(wait_s, 2),
          detect_s=round(detect_s, 2), boxes=boxes, kept=kept, tracks=tracks,
          new_tracks=new_tracks, skipped_total=skipped_total)
    at = f"@{video_s:.1f}s" if video_s is not None else ""
    logger.info("frame %s %s | waited %.1f s | detector %.1f s: %d box(es), %d kept | "
                "tracks %d (+%d new) | frames skipped so far %d",
                frame, at, wait_s, detect_s, boxes, kept, tracks, new_tracks, skipped_total)


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def s(self) -> float:
        return time.perf_counter() - self.t0
