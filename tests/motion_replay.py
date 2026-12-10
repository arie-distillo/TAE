"""
motion_replay.py - run TAE's integrated motion worker on a video file.

Feeds every frame through the same code path the streaming worker uses
(GeoContext.geometry -> MotionProcessor.process_frame -> _track_to_dict),
without HLS, threads or the web app. Used as the baseline and
gate run for the drongo migration, on Linux and Windows alike.

Run from the TAE root:

    python tests/motion_replay.py run --video input/city1-25-40.mov --telemetry auto --out output/motion_replay/<platform>
    python tests/motion_replay.py check output/motion_replay/<platform>/city1-25-40_app
    python tests/motion_replay.py compare output/motion_replay/linux/city1-25-40_app output/motion_replay/windows/city1-25-40_app

--telemetry auto     : drongo's readers, SRT sidecar first, then embedded (what the app uses)
--telemetry embedded : DJI metadata embedded in the video only
--telemetry none     : no telemetry (no geo-positions, no world-fixed test)

Outputs per run (<out>/<clip>_<telemetry>/):
    summary.json        counts by status, stats(), timing, versions
    motion.mp4          annotated video, as the Monitor panel shows it (MOTION_SAVE_VIDEO)
    motion_tracks.json  every confirmed track (all statuses), _track_to_dict format
    fixtures.json       per-track observation histories for WF replay (step 1 gate)
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _geo_context(video: Path, mode: str):
    from core.georef import GeoContext
    if mode == "none":
        return None
    if mode == "embedded":
        from drongo import DjiEmbeddedReader
        return GeoContext(DjiEmbeddedReader().read(video, None), source="embedded")
    ctx = GeoContext.from_video(video)
    if ctx is None:
        raise SystemExit(f"no telemetry for {video}")
    return ctx


def cmd_run(a) -> None:
    import cv2
    import numpy as np
    from core.motion_worker import MotionProcessor
    from core.motion_shim import _cfg_from_settings, _track_to_dict
    from config import settings

    video = Path(a.video)
    out = Path(a.out) / f"{video.stem}_{a.telemetry}"
    out.mkdir(parents=True, exist_ok=True)

    geo = _geo_context(video, a.telemetry)
    cfg = _cfg_from_settings()
    det_scale = cfg.PROCESS_SCALE
    mode = getattr(settings, "MOTION_MODE", "mog2")
    proc = MotionProcessor(cfg)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None                       # annotated video
    hits: dict[int, list] = {}          # track_id -> [(frame_idx, ms, cx, cy)]
    poses: list = []                    # per frame: the pose the worker used (after refinement)
    t0 = time.time()
    i = 0
    while True:
        if a.max_frames and i >= a.max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame_h, frame_w = frame.shape[:2]
        ms = int(i * 1000 / fps)                       # as motion_shim: frame index / fps
        geom = geo.geometry(ms, frame.shape[1], frame.shape[0]) if geo is not None else None
        before = {t.track_id: t.hit_count for t in proc._tracker._tracks}
        annotated, _ = proc.process_frame(frame=frame, geom=geom, frame_idx=i, frame_ms=ms,
                           det_scale=det_scale, mode=mode,
                           pose_is_measured=geo is not None and geo.pose_is_measured)
        if getattr(settings, "MOTION_SAVE_VIDEO", True) and not a.no_video:
            if writer is None:
                hh, ww = annotated.shape[:2]
                writer = cv2.VideoWriter(str(out / "motion.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ww, hh))
            writer.write(annotated)
        g = proc.last_geom
        poses.append(None if g is None else [i, ms, g.pose.gimbal_yaw_deg, g.pose.gimbal_pitch_deg,
                                             g.pose.gimbal_roll_deg, *[float(x) for x in g.camera_enu_m]])
        for t in proc._tracker._tracks:
            if t.hit_count != before.get(t.track_id, 0):
                hits.setdefault(t.track_id, []).append((i, ms, round(t.cx, 2), round(t.cy, 2)))
        i += 1
        if i % 25 == 0:
            el = time.time() - t0
            print(f"  frame {i}/{n_total}  {el / i:.2f} s/frame", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.time() - t0

    tracks = proc.all_tracks_ever()
    by_status: dict[str, int] = {}
    for t in tracks:
        by_status[t.wf_status] = by_status.get(t.wf_status, 0) + 1
    summary = {
        "video": video.name, "telemetry": a.telemetry,
        "telemetry_source": None if geo is None else geo.source,
        "telemetry_samples": 0 if geo is None else len(geo.track),
        "camera": None if geo is None else {"name": geo.camera.name, "hfov_deg": round(geo.camera.hfov_deg, 2)},
        "frames": i, "fps": fps, "seconds": round(elapsed, 1),
        "det_scale": det_scale, "mode": mode,
        "confirmed": len(tracks), "by_wf_status": by_status,
        "shown_on_map": sum(1 for t in tracks if t.wf_status == "clear"),
        "stats": proc.stats(),
        "versions": {"python": platform.python_version(), "opencv": cv2.__version__,
                     "numpy": np.__version__, "platform": platform.platform()},
    }
    tdicts = []
    for t in tracks:
        d = _track_to_dict(t)
        d.update(confirm_frame_idx=t.confirm_frame_idx, wf_best_h_m=round(t.wf_best_h_m, 2),
                 last_wf_test_n=t.last_wf_test_n, cam_baseline_m=round(t.cam_baseline_m, 3))
        tdicts.append(d)
    fixtures = {
        "video": video.name, "telemetry": a.telemetry,
        "wf_threshold_m": cfg.WF_THRESHOLD_M,
        "frame_size": [int(frame_w), int(frame_h)] if i else None,
        "local_frame_origin": None if geo is None else [geo.frame.ref_lat_deg, geo.frame.ref_lon_deg],
        "camera": None if geo is None else {"sensor_w_mm": geo.camera.sensor_w_mm, "focal_mm": geo.camera.focal_mm},
        "frames": poses,   # [frame_idx, ms, yaw, pitch, roll, E, N, z]
        "tracks": [{"track_id": t.track_id, "wf_status": t.wf_status,
                    "wf_variance_m": t.wf_variance_m, "wf_best_h_m": t.wf_best_h_m,
                    "hits": hits.get(t.track_id, []),
                    "res_chi": [round(float(c), 3) for c in t.res_chi], "res_locked": t.res_locked,
                    "suppressed_by": t.suppressed_by,
                    "geo_history": t.geo_history, "camera_history": t.camera_history}
                   for t in tracks],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "motion_tracks.json").write_text(json.dumps(tdicts, indent=1), encoding="utf-8")
    (out / "fixtures.json").write_text(json.dumps(fixtures), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("frames", "seconds", "confirmed",
                                               "by_wf_status", "shown_on_map")}))
    print("written:", out)


def _replay_status(trk: dict, thr: float) -> tuple[str, float]:
    """Re-run the worker's WF schedule on the saved histories."""
    from types import SimpleNamespace
    from core.motion import (WF_MAX_EVALS, WF_MIN_SAMPLES, WF_RETEST_EVERY,
                             world_fixed_variance_test)
    geo = [tuple(g) for g in trk["geo_history"]]
    cam = [tuple(c) for c in trk["camera_history"]]
    sticky_n = WF_MIN_SAMPLES + (WF_MAX_EVALS - 1) * WF_RETEST_EVERY
    status, last_n, var = "pending", -1, -1.0
    for n in range(WF_MIN_SAMPLES, len(geo) + 1):
        if status == "world_fixed" and last_n >= sticky_n:
            break
        if not (n == WF_MIN_SAMPLES or (n - WF_MIN_SAMPLES) % WF_RETEST_EVERY == 0):
            continue
        t = SimpleNamespace(geo_history=geo[:n], camera_history=cam[:n], cam_baseline_m=0.0)
        var, _ = world_fixed_variance_test(t)
        last_n = n
        status = "world_fixed" if var < thr else "clear"
    return status, var


def cmd_check(a) -> None:
    fx = json.loads((Path(a.run_dir) / "fixtures.json").read_text(encoding="utf-8"))
    bad = []
    for trk in fx["tracks"]:
        st, var = _replay_status(trk, fx["wf_threshold_m"])
        if st != trk["wf_status"]:
            bad.append((trk["track_id"], trk["wf_status"], st, round(var, 3)))
    print(f"{len(fx['tracks'])} tracks replayed, {len(bad)} mismatches")
    for b in bad[:20]:
        print("  T%d live=%s replay=%s var=%s" % b)
    sys.exit(1 if bad else 0)


def cmd_compare(a) -> None:
    A, B = (json.loads((Path(d) / "motion_tracks.json").read_text(encoding="utf-8")) for d in (a.a, a.b))
    sA, sB = (json.loads((Path(d) / "summary.json").read_text(encoding="utf-8")) for d in (a.a, a.b))
    for k in ("frames", "confirmed", "by_wf_status", "shown_on_map"):
        print(f"{k:14s} A={sA[k]}  B={sB[k]}")
    print("versions A:", sA["versions"]["opencv"], sA["versions"]["platform"])
    print("versions B:", sB["versions"]["opencv"], sB["versions"]["platform"])

    def key(d):
        p = d["trajectory"][0] if d["trajectory"] else {"lat": 0, "lon": 0}
        return d["confirm_frame_idx"], p["lat"], p["lon"]
    unmatched_b = list(B)
    pairs, only_a = [], []
    for d in A:
        fa, la, lo = key(d)
        best, bd = None, 1e9
        for e in unmatched_b:
            fb, lb, ob = key(e)
            dist = math.hypot((la - lb) * 111320, (lo - ob) * 94000) + 5 * abs(fa - fb)
            if dist < bd:
                best, bd = e, dist
        if best is not None and bd < 30:
            pairs.append((d, best)); unmatched_b.remove(best)
        else:
            only_a.append(d)
    diff = [(d, e) for d, e in pairs if d["wf_status"] != e["wf_status"]]
    print(f"matched {len(pairs)}, only in A {len(only_a)}, only in B {len(unmatched_b)}, "
          f"status differs in {len(diff)}")
    for d, e in diff[:20]:
        print(f"  T{d['track_id']}/T{e['track_id']}: {d['wf_status']} vs {e['wf_status']}  "
              f"hits {d['hit_count']}/{e['hit_count']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--video", required=True)
    r.add_argument("--telemetry", choices=["auto", "embedded", "none"], default="auto")
    r.add_argument("--out", required=True); r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--no-video", action="store_true", help="do not write motion.mp4 (MOTION_SAVE_VIDEO)")
    c = sp.add_parser("check"); c.add_argument("run_dir")
    m = sp.add_parser("compare"); m.add_argument("a"); m.add_argument("b")
    a = ap.parse_args()
    {"run": cmd_run, "check": cmd_check, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
