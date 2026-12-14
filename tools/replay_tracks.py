#!/usr/bin/env python3
"""
replay_tracks.py — re-run the tracker on a finished mission's detections.

The detector is the slow part of a run; the tracker is milliseconds.  This tool
rebuilds the detections a live run produced (from <mission>/detections/
detections.json), their frame times (from <mission>/trace.jsonl) and frame
footprints (from the mission's frame index), then runs track_stage() again with
the current code and settings.  Use it to compare tracker settings on real
data without re-running the video:

    python tools/replay_tracks.py data/cars_3898c2e3
    python tools/replay_tracks.py data/cars_3898c2e3 --assign greedy --no-appearance
    python tools/replay_tracks.py data/cars_3898c2e3 --compare

--compare runs the old behaviour (greedy, position only) and the current
settings side by side.  The detections are the ones of the last stream run in
the trace (or --run run_YYYYmmdd_HHMMSS).

Only committed tracks are in detections.json: detections of tracks the VLM
rejected are not replayed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai.detection_pipeline import Detection, track_stage   # noqa: E402
from ai.detection_pipeline import settings                  # noqa: E402  (the instance the tracker reads)
from core.app_state import _state                           # noqa: E402

_FP = ("fp_nw_lat", "fp_nw_lon", "fp_ne_lat", "fp_ne_lon",
       "fp_se_lat", "fp_se_lon", "fp_sw_lat", "fp_sw_lon")


def _name(p: str) -> str:
    return PureWindowsPath(p).name if "\\" in p else Path(p).name


def _run_of(p: str) -> str:
    parts = PureWindowsPath(p).parts if "\\" in p else Path(p).parts
    return next((x for x in parts if x.startswith("run_")), "")


def load_times(trace: Path, run: str) -> dict:
    """frame name → video time (ms) from the od_done events of one stream run."""
    runs, cur = [], None
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("ev") == "run_start":
            cur = {"frames_dir": ev.get("frames_dir", ""), "times": {}}
            runs.append(cur)
        elif ev.get("ev") in ("od_done", "indexed") and cur is not None \
                and ev.get("video_s") is not None:
            cur["times"][ev["frame"]] = float(ev["video_s"]) * 1000.0
    if not runs:
        sys.exit(f"no run_start in {trace}")
    for r in reversed(runs):
        if not run or _run_of(r["frames_dir"]) == run or r["frames_dir"].endswith(run):
            return r["times"]
    sys.exit(f"run {run} not found in {trace}")


def load_footprints(mission: Path) -> dict:
    """frame name → frame-row footprint from the mission's frame index (if any)."""
    try:
        import lancedb
        db = lancedb.connect(str(mission / "lancedb"))
        df = db.open_table("theater_index").to_pandas()
    except Exception as e:                      # no index → no size cue
        print(f"(no frame index: {e}; size cue off)")
        return {}
    out = {}
    for _, r in df.iterrows():
        if int(r["tile_x"]) == 0 and int(r["tile_y"]) == 0:
            out.setdefault(_name(str(r["parent_path"])), {k: float(r[k]) for k in _FP})
    return out


def load_detections(mission: Path, run: str):
    dj = json.loads((mission / "detections" / "detections.json").read_text(encoding="utf-8"))
    recs = list(dj.values()) if isinstance(dj, dict) else dj
    frames_root = mission / "uploads" / "live_frames"
    if not run:
        runs = {_run_of(r.get("parent_path", "")) for r in recs}
        run = sorted(x for x in runs if x)[-1] if any(runs) else ""
    fps = load_footprints(mission)
    dets, old = [], {}
    for rec in recs:
        for i, p in enumerate(rec.get("trajectory") or [rec]):
            name = p.get("source") or _name(rec["parent_path"])
            img = frames_root / run / name
            d = Detection(
                det_id=f"{rec.get('track_id')}_{i}",
                parent_path=str(img),
                tile_x=int(p.get("tile_x", 0)), tile_y=int(p.get("tile_y", 0)),
                tile_w=int(p.get("tile_w", 0)), tile_h=int(p.get("tile_h", 0)),
                bbox_tile=list(p["bbox"]), bbox_frame=list(p["bbox"]),
                label=rec.get("label", "object"), confidence=float(p.get("gdino_confidence", 0)),
                lat=float(p["lat"]), lon=float(p["lon"]), confirmed=True,
                canonical_label=rec.get("label", ""),
            )
            for k, v in fps.get(name, {}).items():
                setattr(d, k, v)
            old[id(d)] = rec.get("track_id")
            dets.append(d)
    return dets, old, run


def show(tracks, times, old, title):
    print(f"\n── {title}: {len(tracks)} track(s)")
    for t in sorted(tracks, key=lambda t: (times.get(_name(t.detections[0].parent_path), 0),
                                           t.track_id)):
        pts = ", ".join(
            f"{times.get(_name(d.parent_path), 0) / 1000:.0f}s"
            f"[{old.get(id(d), '?')[:4]}]" for d in t.detections)
        print(f"  {t.track_id}  {len(t.detections):2d} det  {t.speed_ms:4.1f} m/s  {pts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mission", type=Path)
    ap.add_argument("--run", default="")
    ap.add_argument("--assign", choices=("global", "greedy"))
    ap.add_argument("--no-appearance", action="store_true")
    ap.add_argument("--compare", action="store_true",
                    help="also run the old tracker (greedy, position only)")
    a = ap.parse_args()

    dets, old, run = load_detections(a.mission, a.run)
    times = load_times(a.mission / "trace.jsonl", run)
    _state["frame_timestamps"] = dict(times)
    missing = {_name(d.parent_path) for d in dets} - set(times)
    if missing:
        print(f"(no time for {sorted(missing)}; those frames sort first)")
    print(f"{a.mission.name} · {run} · {len(dets)} detection(s) · "
          "[xxxx] = the live run's track")

    if a.assign:
        settings.TRACK_ASSIGN = a.assign
    if a.no_appearance:
        settings.TRACK_APPEARANCE = False

    if a.compare:
        keep = (settings.TRACK_ASSIGN, settings.TRACK_APPEARANCE)
        settings.TRACK_ASSIGN, settings.TRACK_APPEARANCE = "greedy", False
        show(track_stage(list(dets)), times, old, "old: greedy, position only")
        settings.TRACK_ASSIGN, settings.TRACK_APPEARANCE = keep
    show(track_stage(list(dets)), times, old,
         f"{settings.TRACK_ASSIGN}, appearance {'on' if settings.TRACK_APPEARANCE else 'off'}")


if __name__ == "__main__":
    main()
