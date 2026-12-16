"""
motion_replay.py - run TAE's integrated motion worker on a video file.

Feeds every frame through the same code path the streaming worker uses
(GeoContext.geometry -> MotionProcessor.process_frame -> _track_to_dict),
without HLS, threads or the web app. Used as the baseline and
gate run for the drongo migration, on Linux and Windows alike.

Run from the TAE root:

    python tests/motion_replay.py run --video input/city1-25-40.mov --telemetry auto --out output/motion_replay/<platform>
    python tests/motion_replay.py gate output/motion_replay/<platform>/*_auto   (pass/fail, tests/motion_gate.json)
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
import glob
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
    if a.fps is not None:
        cfg.PROCESS_FPS = a.fps
    det_scale = cfg.PROCESS_SCALE
    mode = getattr(settings, "MOTION_MODE", "mog2")
    proc = MotionProcessor(cfg)
    checker = None
    if a.static_check:                     # appearance check, synchronous (core/static_check.py)
        from ai.track_vlm import LocalVLM
        from core.static_check import StaticChecker
        vlm = LocalVLM(); vlm.load()
        from config import settings as _s
        checker = StaticChecker(vlm, p_static=_s.MOTION_STATIC_P, debug_dir=out / "static")
        proc.static_checker = checker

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
        if not proc.wants_frame(ms):                   # MOTION_PROCESS_FPS, as the app
            i += 1
            continue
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

    if checker is not None:
        checker.apply(proc.all_tracks_ever())    # verdicts for the last frames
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
        "static_check": None if checker is None else {str(k): v for k, v in sorted(checker.results.items())},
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


def cmd_gate(a) -> None:
    """Pass/fail against tests/motion_gate.json: the listed targets are shown as
    movers in enough of their frames, and the number of shown movers is capped."""
    gate = json.loads((Path(__file__).with_name("motion_gate.json")).read_text(encoding="utf-8"))
    r = float(gate["radius_px"])
    failed = 0
    run_dirs = []
    for arg in a.run_dirs:            # Windows shells do not expand wildcards: do it here
        run_dirs += sorted(glob.glob(arg)) if any(c in arg for c in "*?[") else [arg]
    if not run_dirs:
        raise SystemExit(f"no run folders match {a.run_dirs}")
    for run_dir in run_dirs:
        d = Path(run_dir)
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        clip = Path(summary["video"]).stem
        spec = gate["clips"].get(clip)
        if spec is None:
            print(f"{clip}: no gate entry, skipped")
            continue
        tracks = json.loads((d / "fixtures.json").read_text(encoding="utf-8"))["tracks"]
        shown = {}
        for t in tracks:
            if t["wf_status"] == "clear":
                for q in t["hits"]:
                    shown.setdefault(int(q[0]), []).append((q[2], q[3]))
        lines, ok = [], True
        n_shown = summary["shown_on_map"]
        if n_shown > spec["max_shown"]:
            ok = False
        lines.append(f"shown movers {n_shown} (max {spec['max_shown']})")
        for name, tgt in spec["targets"].items():
            pos = [p for p in tgt["positions"] if p[0] < summary["frames"]]
            df = int(gate.get("frame_tolerance", 3))      # frames skipped by MOTION_PROCESS_FPS
            hit = sum(1 for f, x, y in pos
                      if any(math.hypot(x - u, y - v) <= r
                             for k in range(int(f) - df, int(f) + df + 1) for u, v in shown.get(k, [])))
            frac = hit / len(pos) if pos else 0.0
            ok &= frac >= tgt["min_shown"]
            lines.append(f"{name} shown in {frac:.0%} of its frames (min {tgt['min_shown']:.0%})")
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {clip}: " + "; ".join(lines))
    sys.exit(1 if failed else 0)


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
    r.add_argument("--fps", type=float, default=None, help="override MOTION_PROCESS_FPS (0 = every frame)")
    r.add_argument("--static-check", action="store_true",
                   help="run the VLM static-scene check on movers (local VLM, synchronous)")
    g = sp.add_parser("gate", help="pass/fail against tests/motion_gate.json")
    g.add_argument("run_dirs", nargs="+", help="run output folders, e.g. output/motion_replay/x/city1-25-40_auto")
    m = sp.add_parser("compare"); m.add_argument("a"); m.add_argument("b")
    a = ap.parse_args()
    {"run": cmd_run, "gate": cmd_gate, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
