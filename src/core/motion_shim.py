"""
core/motion_shim.py — TAE Adapter for MotionDetectionWorker
============================================================
Keeps all TAE-specific concerns (threading, HLS segment watching, _state
updates, JPEG encoding, map persistence) in one place, delegating every
byte of detection logic to MotionProcessor from core.motion_worker.

This file is the ONLY point of coupling between TAE infrastructure and the
motion detection stack.  core/motion.py and core/motion_worker.py remain
identical to the standalone tools and are never touched for TAE integration.

Integration steps
-----------------
1. Copy core/motion.py        — direct drop-in (no changes)
2. Copy core/motion_worker.py — direct drop-in (no changes)
3. Copy core/motion_shim.py   — this file (new)
4. Update src/config.py       — add MOTION_* settings (see motion_config.py)
5. Update main.py line 46:
       from core.motion_worker import MotionDetectionWorker   # old
       from core.motion_shim   import MotionDetectionWorker   # new
   That is the only change required in any existing TAE file.

Public interface of MotionDetectionWorker is identical to the old version:
    __init__()
    start(paths, segments_dir, get_geo, analyst)
    stop()
    frames_processed  (property)
"""

from __future__ import annotations

import sys, importlib
_cm = importlib.import_module('core.motion')
sys.modules.setdefault('motion', _cm)

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from config import settings, MissionPaths
from core.app_state import _state
from core.motion_worker import MotionProcessor
from core.georef import GeoContext

logger = logging.getLogger("TAE.MotionWorker")

# ── TAE-side tunables (not in MotionConfig — specific to the streaming harness)
POLL_INTERVAL_S = 1.0   # seconds between segment-dir polls
SEGMENT_IDLE_S = 8.0          # last segment counts as complete after this long unchanged
PERSIST_EVERY_N = 30    # write motion_tracks.json + rebuild map every N frames
MONITOR_MAX_W   = 960   # max width for Monitor panel JPEG


import types

def _cfg_from_settings() -> types.SimpleNamespace:
    """
    Map TAE's MOTION_* settings to the attribute names MotionProcessor expects.
    Returns a SimpleNamespace that duck-types as a MotionConfig.
    """
    s = settings
    cfg = types.SimpleNamespace()
    cfg.MIN_OBJECT_M       = getattr(s, "MOTION_MIN_OBJECT_M",        0.2)
    cfg.MAX_OBJECT_M       = getattr(s, "MOTION_MAX_OBJECT_M",       50.0)
    cfg.ISOLATION_RADIUS_M = getattr(s, "MOTION_ISOLATION_RADIUS_M",  0.0)
    cfg.MAX_RANGE_M        = getattr(s, "MOTION_MAX_RANGE_M",          0.0)
    cfg.PERSIST_FRAMES     = getattr(s, "MOTION_PERSIST_FRAMES",       16)
    cfg.PROCESS_SCALE      = getattr(s, "MOTION_PROCESS_SCALE",        0.5)
    cfg.MIN_CONFIDENCE     = getattr(s, "MOTION_MIN_CONFIDENCE",       0.70)
    cfg.VLM_ENABLED        = getattr(s, "MOTION_VLM_ENABLED",         False)
    cfg.MAX_SCENE_SPEED    = getattr(s, "MOTION_MAX_SCENE_SPEED",      15.0)
    cfg.PERSIST_SPEED_STEP = getattr(s, "MOTION_PERSIST_SPEED_STEP",   5.0)
    cfg.ATTITUDE_REFINE    = getattr(s, "MOTION_ATTITUDE_REFINE",      True)
    cfg.MIN_BLOB_AREA_PX   = getattr(s, "MOTION_MIN_BLOB_AREA_PX",    10.0)
    cfg.TERRAIN            = getattr(s, "MOTION_TERRAIN",           "urban")
    cfg.TERRAIN_RELIEF_M   = getattr(s, "MOTION_TERRAIN_RELIEF_M",   300.0)
    cfg.WF_H_MIN_M         = getattr(s, "MOTION_WF_H_MIN_M",          None)
    cfg.WF_H_MAX_M         = getattr(s, "MOTION_WF_H_MAX_M",          None)
    cfg.WF_CLEARANCE_M     = getattr(s, "MOTION_WF_CLEARANCE_M",      10.0)
    cfg.WF_P               = getattr(s, "MOTION_WF_P",                0.99)
    cfg.MIN_TARGET_SPEED_MS = getattr(s, "MOTION_MIN_TARGET_SPEED_MS", 1.0)
    cfg.CENTROID_SIGMA_PX  = getattr(s, "MOTION_CENTROID_SIGMA_PX",    2.0)
    cfg.POSE_JITTER_DEG    = getattr(s, "MOTION_POSE_JITTER_DEG",     0.01)
    cfg.POSE_JITTER_POS_M  = getattr(s, "MOTION_POSE_JITTER_POS_M",    0.1)
    cfg.DIFF_GAP_MAX_S     = getattr(s, "MOTION_DIFF_GAP_MAX_S",       0.5)
    cfg.DIFF_MIN_PX        = getattr(s, "MOTION_DIFF_MIN_PX",          3.0)
    cfg.DIFF_DOUBLE        = getattr(s, "MOTION_DIFF_DOUBLE",         True)
    cfg.DIFF_OBJECT_M      = getattr(s, "MOTION_DIFF_OBJECT_M",        4.0)
    cfg.DIFF_LARGE_OBJECT_PX = getattr(s, "MOTION_DIFF_LARGE_OBJECT_PX", 24.0)
    cfg.DIFF_THRESHOLD     = getattr(s, "MOTION_DIFF_THRESHOLD",        25)
    cfg.DIFF_NOISE_K       = getattr(s, "MOTION_DIFF_NOISE_K",         4.0)
    cfg.BLOB_MERGE_M       = getattr(s, "MOTION_BLOB_MERGE_M",         1.5)
    cfg.VEGETATION_GATE    = getattr(s, "MOTION_VEGETATION_GATE",     True)
    cfg.VEGETATION_EXG     = getattr(s, "MOTION_VEGETATION_EXG",      0.08)
    cfg.VEGETATION_MAX_FRAC = getattr(s, "MOTION_VEGETATION_MAX_FRAC", 0.8)
    cfg.PROCESS_FPS        = getattr(s, "MOTION_PROCESS_FPS",          0.0)
    cfg.RESIDUAL_TEST      = getattr(s, "MOTION_RESIDUAL_TEST",       True)
    cfg.RES_GAP_MAX        = getattr(s, "MOTION_RES_GAP_MAX",            4)
    cfg.RES_PARALLAX_MAX_PX = getattr(s, "MOTION_RES_PARALLAX_MAX_PX", 3.0)
    cfg.RES_KAPPA          = getattr(s, "MOTION_RES_KAPPA",            0.1)
    cfg.RES_STATIC         = getattr(s, "MOTION_RES_STATIC",           1.5)
    cfg.RES_LOCK           = getattr(s, "MOTION_RES_LOCK",             0.0)
    cfg.RES_WINDOW         = getattr(s, "MOTION_RES_WINDOW",            15)
    cfg.RES_MIN_SAMPLES    = getattr(s, "MOTION_RES_MIN_SAMPLES",       10)
    cfg.RES_H_HINT_M       = getattr(s, "MOTION_RES_H_HINT_M",        30.0)
    cfg.ATTITUDE_TAU_S     = getattr(s, "MOTION_ATTITUDE_TAU_S",       5.0)
    return cfg

# ── MotionTrack serialization for _state storage ─────────────────────────────
def _track_to_dict(t) -> dict:
    # Full trajectory — all geo_history points, not just last 50.
    # The bird's flight path spans 200+ frames; truncating to 50 shows only
    # its final hover cluster and makes it invisible on the map.
    # height-corrected using wf_best_h_m:
    h_best = t.wf_best_h_m
    n = len(t.geo_history)
    cams = t.camera_history[-n:] if len(t.camera_history) >= n else None

    if h_best >= 0 and cams and len(cams) == n:
        trajectory = []
        for (glat, glon), (clat, clon, calt) in zip(t.geo_history, cams):
            if calt > 0:
                frac = (calt - h_best) / calt   # = (alt-h)/alt
                wlat = clat + (glat - clat) * frac
                wlon = clon + (glon - clon) * frac
            else:
                wlat, wlon = glat, glon
            trajectory.append({"lat": wlat, "lon": wlon})
    else:
        trajectory = [{"lat": lat, "lon": lon} for lat, lon in t.geo_history]

    # Confidence-based map color (mirrors old variance_to_color behaviour).
    # conf=1.00 → #00cc44 green  (genuine mover — bird)
    # conf≥0.60 → #ffaa00 amber  (probable mover)
    # conf<0.60 → #ff6600 orange (borderline / FP — needs VLM to confirm)
    conf = t.confidence
    if t.wf_status == "unverifiable":
        map_color = "#7a7aff"           # unverifiable (no telemetry to test it); hidden with MOTION_SHOW_UNVERIFIED=False
    elif conf >= 0.85:
        map_color = "#00cc44"
    elif conf >= 0.60:
        map_color = "#ffaa00"
    else:
        map_color = "#ff6600"

    return {
            "track_id":      t.track_id,
            "hit_count":     t.hit_count,
            "suppressed":    t.suppressed,
            "suppressed_by": t.suppressed_by,
            "wf_status":     t.wf_status,
            "static_p":      round(getattr(t, "static_p", -1.0), 3),
            "confidence":    round(t.confidence, 3),
            "wf_variance_m": round(t.wf_variance_m, 4) if t.wf_variance_m >= 0 else None,
            "wf_chi2":       round(t.wf_chi2, 2) if t.wf_chi2 >= 0 else None,
            "res_chi2_median": round(float(np.median(t.res_chi)), 2) if t.res_chi else None,
            "res_locked":    t.res_locked,
            "wf_best_h_m":   round(t.wf_best_h_m, 1) if t.wf_best_h_m > -1e6 else None,
            "map_color":     map_color,
            "trajectory":    trajectory,
        }

class MotionDetectionWorker:
    """
    Processes HLS video segments at full frame rate for Pipeline 1.

    Lifecycle (identical to the old implementation — main.py is unchanged):
        1. Instantiate once at module level.
        2. Call start(paths, segments_dir, get_geo, analyst); get_geo() returns the
           mission's GeoContext (drongo geometry) or None when there is no telemetry.
        3. Worker polls segments_dir; processes each completed segment via
           MotionProcessor (core.motion_worker).
        4. Call stop() when the stream ends.
    """

    def __init__(self) -> None:
        self._thread:         Optional[threading.Thread] = None
        self._running:        bool = False
        self._paths:          Optional[MissionPaths] = None
        self._segments_dir:   Optional[Path] = None
        self._get_geo: Optional[Callable[[], Optional[GeoContext]]] = None
        self._processor:      Optional[MotionProcessor] = None
        self._frames_processed: int = 0
        self._segment_base_ms:  int = 0
        self._done_segs: set[str] = set()      # segment names already processed (this stream)
        # det_scale and mode stored so _process_segment can pass them through
        self._det_scale: float = 0.5
        self._mode:      str   = "mog2"
        self._video_writer = None

    # ── Public interface (unchanged from old MotionDetectionWorker) ───────────

    def start(
        self,
        paths:          MissionPaths,
        segments_dir:   Path,
        get_geo:        Optional[Callable[[], Optional[GeoContext]]] = None,
        analyst         = None,              # kept for API compatibility; unused
        source_is_file: Optional[Callable[[], bool]] = None,
        on_segment_done: Optional[Callable[[Path], None]] = None,
    ) -> None:
        if self._running:
            self.stop()

        self._paths          = paths
        self._segments_dir   = segments_dir
        self._get_geo       = get_geo
        self._is_file       = source_is_file
        self._on_segment_done = on_segment_done
        self._frames_processed = 0
        self._segment_base_ms  = 0
        self._done_segs        = set()
        self._logged_state: dict = {}   # track_id -> (confirmed, wf_status) last logged

        cfg = _cfg_from_settings()
        self._det_scale = cfg.PROCESS_SCALE   # detect == annotate scale in streaming
        self._mode      = getattr(settings, "MOTION_MODE", "mog2")
        self._video_writer = None             # annotated video (MOTION_SAVE_VIDEO), opened on the first frame

        self._processor = MotionProcessor(cfg)
        if self.make_static_checker is not None:      # core/static_check.py, set by main
            self._processor.static_checker = self.make_static_checker()

        # Reset _state motion keys
        _state["motion_tracks"]      = {}
        _state["motion_frame_count"] = 0
        _state["motion_last_frame"]  = None
        _state["motion_enabled"]     = True

        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="motion-detect",
        )
        self._thread.start()
        logger.info("MotionDetectionWorker started (segments_dir=%s)", segments_dir)

    def _write_video(self, annotated, fps: float) -> None:
        """Append one annotated frame to motion_tracks/motion_annotated.mp4."""
        if not getattr(settings, "MOTION_SAVE_VIDEO", True) or self._paths is None:
            return
        if not self._source_is_file() and not getattr(settings, "MOTION_SAVE_VIDEO_LIVE", False):
            return                       # a live stream has no end: off unless asked for
        if self._video_writer is None:
            out = Path(self._paths.motion_tracks) / "motion_annotated.mp4"
            h, w = annotated.shape[:2]
            self._video_writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self._video_writer.isOpened():
                logger.warning("MotionWorker: cannot write %s", out)
                self._video_writer = False
            else:
                logger.info("MotionWorker: writing annotated video %s", out)
        if self._video_writer:
            self._video_writer.write(annotated)

    def _source_is_file(self) -> bool:
        try:
            return bool(self._is_file()) if self._is_file else True
        except Exception:
            return True

    def stop(self) -> None:
        """Stop the worker and save its tracks into its own mission folder.  Call it
        before another mission is activated: the save reads the shared state.  A
        second call does nothing (it must not write another mission's tracks)."""
        was_running = self._running
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        self._thread = None
        # Final save before clearing — captures any tracks not yet persisted
        if was_running and self._frames_processed > 0:
            self._persist_and_rebuild()
        if self._video_writer:
            self._video_writer.release()
        self._video_writer = None
        _state["motion_enabled"] = False
        if was_running:
            logger.info(
                "MotionDetectionWorker stopped (%d frames processed)",
                self._frames_processed,
            )
        self._paths = None

    @property
    def active(self) -> bool:
        return bool(self._running)

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    def backlog(self) -> int:
        """Segments of the current stream not yet processed (the one being processed
        included); 0 when the worker is not running.  Lets the UI keep "Analysing…"
        until motion detection has caught up with the end of the source."""
        if not self._running or not self._segments_dir or not self._segments_dir.exists():
            return 0
        names = {p.name for p in self._segments_dir.glob("*.mp4")}
        return len(names - set(self._done_segs))

    # ── Segment watcher loop (identical logic to old implementation) ──────────

    make_static_checker: Optional[Callable[[], object]] = None

    def _publish_tracks(self) -> None:
        shown = [t for t in self._processor.all_tracks_ever()
                 if t.confirmed and (t.wf_status == "clear" or (
                     t.wf_status == "unverifiable"
                     and getattr(settings, "MOTION_SHOW_UNVERIFIED", True)))]
        _state["motion_tracks"] = {t.track_id: _track_to_dict(t) for t in shown}

    def _apply_static_verdicts(self) -> None:
        """Verdicts that arrive after the last frame (core/static_check.py)."""
        chk = getattr(self._processor, "static_checker", None) if self._processor else None
        if chk is None or not chk.has_verdicts():
            return
        if chk.apply(self._processor.all_tracks_ever()):
            self._publish_tracks()
            self._persist_and_rebuild()
            _state["_stream_updates_pending"] = True

    def _loop(self) -> None:
        processed_segments = self._done_segs

        while self._running:
            time.sleep(POLL_INTERVAL_S)
            self._apply_static_verdicts()
            if not self._segments_dir or not self._segments_dir.exists():
                continue

            segs = sorted(self._segments_dir.glob("*.mp4"))
            # A segment is complete when a newer one exists, or when it has not
            # changed for a segment's length (the last one of a file).
            ready = segs[:-1]
            if segs and time.time() - segs[-1].stat().st_mtime > SEGMENT_IDLE_S:
                ready = segs

            for seg_path in ready:
                if seg_path.name in processed_segments:
                    continue
                try:
                    self._process_segment(seg_path)
                except Exception as exc:
                    logger.error("MotionWorker segment error %s: %s",
                                 seg_path.name, exc, exc_info=True)
                processed_segments.add(seg_path.name)
                if self._on_segment_done:
                    self._on_segment_done(seg_path)       # the stream deletes it when all readers are done
                # Persist after every segment so short videos don't lose tracks
                self._persist_and_rebuild()

        # Final flush: captures tracks confirmed in the last partial segment
        self._persist_and_rebuild()
        logger.debug("MotionWorker: loop exited")

    # ── Segment processing ────────────────────────────────────────────────────

    def _process_segment(self, seg_path: Path) -> None:
        """Process every frame of one completed HLS segment."""
        geo = self._get_geo() if self._get_geo else None

        # ── Telemetry diagnostic ──────────────────────────────────────────────────
        if geo is None:
            logger.warning("MotionWorker: %s — no telemetry: no geo-positions, WF filter disabled",
                           seg_path.name)
        elif not geo.pose_is_measured:
            logger.warning("MotionWorker: %s — assumed fixed pose (%s): WF filter disabled",
                           seg_path.name, geo.source)
        else:
            logger.info("MotionWorker: %s — telemetry %s, %d samples",
                        seg_path.name, geo.source, len(geo.track))
            
        cap = cv2.VideoCapture(str(seg_path))
        if not cap.isOpened():
            logger.warning("MotionWorker: cannot open %s", seg_path.name)
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        logger.info("MotionWorker: processing %s (%.0f fps)",
                    seg_path.name, src_fps)
        
        # For a continuous RTSP stream, HLS segments are temporally contiguous:
        # last frame of seg N and first frame of seg N+1 are a normal consecutive
        # frame pair. MOG2 must carry over — resetting it here caused a ~5s cold-start
        # relearning period per segment boundary where movers were missed and their
        # tracks fragmented (the bird appeared as T1042 instead of T999, with 70 hits
        # instead of 238). prev_gray also carries over so H estimation is correct.
        # True stream restarts are handled by creating a fresh MotionProcessor in start().

        frame_local_idx = 0

        while self._running:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            video_abs_ms = self._segment_base_ms + int(
                frame_local_idx * 1000 / src_fps
            )
            if not self._processor.wants_frame(video_abs_ms):    # MOTION_PROCESS_FPS
                frame_local_idx += 1
                continue
            h_px, w_px = frame_bgr.shape[:2]
            geom = geo.geometry(video_abs_ms, w_px, h_px) if geo is not None else None

            try:
                annotated, tracks = self._processor.process_frame(
                    frame          = frame_bgr,
                    geom           = geom,
                    pose_is_measured = geo is not None and geo.pose_is_measured,
                    frame_idx      = self._frames_processed,
                    frame_ms       = video_abs_ms,
                    det_scale      = self._det_scale,
                    mode           = self._mode,
                )

                for t in self._processor.all_tracks_ever():
                    state = (t.confirmed, t.wf_status)
                    if self._logged_state.get(t.track_id) != state:   # log changes only
                        self._logged_state[t.track_id] = state
                        logger.info(
                            "TRACK_STATE | T%d | confirmed=%s | wf_status=%s | "
                            "wf_var=%.3f | cam_baseline=%.3f | hit=%d | n_obs=%d",
                            t.track_id, t.confirmed, t.wf_status,
                            t.wf_variance_m if t.wf_variance_m >= 0 else -1,
                            t.cam_baseline_m, t.hit_count,
                            len(t.geo_history),
                        )

                # ── Update _state ─────────────────────────────────────────────
                self._publish_tracks()
                _state["motion_last_frame"]  = self._encode_monitor(annotated)
                self._write_video(annotated, src_fps)
                self._frames_processed      += 1
                _state["motion_frame_count"] = self._frames_processed

                logger.debug(
                    "MotionWorker #%d: %d confirmed  %d visible",
                    self._frames_processed,
                    self._processor.stats()["confirmed_tracks"],
                    self._processor.stats()["visible_movers"],
                )

                if self._frames_processed % PERSIST_EVERY_N == 0:
                    self._persist_and_rebuild()

            except Exception as exc:
                logger.error("MotionWorker frame error: %s", exc, exc_info=True)

            frame_local_idx += 1

        cap.release()
        self._segment_base_ms += int(frame_local_idx * 1000 / src_fps)
        self._persist_and_rebuild()          # the segment's last frames reach the map now
        logger.info(
            "MotionWorker: %s done  %d frames  %d confirmed track(s)",
            seg_path.name, frame_local_idx,
            self._processor.stats()["confirmed_tracks"],
        )

    # ── Monitor JPEG encoding ─────────────────────────────────────────────────

    def _encode_monitor(self, frame_bgr) -> Optional[bytes]:
        """
        Resize annotated frame to MONITOR_MAX_W and encode as JPEG.
        The annotated frame from MotionProcessor is already at proc_scale
        (typically 960×540 for 4K input at scale=0.5).
        """
        h, w = frame_bgr.shape[:2]
        if w > MONITOR_MAX_W:
            scale  = MONITOR_MAX_W / w
            out    = cv2.resize(
                frame_bgr,
                (MONITOR_MAX_W, int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            out = frame_bgr

        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None


    # ── Persistence ───────────────────────────────────────────────────────────
    # also signals the streaming poll so the client refreshes the map
    # derives map centre from track geo-history before rebuilding
    def _persist_and_rebuild(self) -> None:
        try:
            from core.services import _save_motion_tracks, _build_map
            if self._paths and hasattr(self._paths, "motion_tracks"):
                _save_motion_tracks(self._paths.motion_tracks)

            # Re-centre map on actual track positions rather than the default
            # [32.08, 34.78]. Collect all geo_history points from confirmed tracks.
            all_pts = []
            for t in (self._processor.all_tracks_ever() if self._processor else []):
                all_pts.extend(t.geo_history)
            if all_pts:
                import statistics as _st
                _state["map_center"] = [
                    _st.median(p[0] for p in all_pts),
                    _st.median(p[1] for p in all_pts),
                ]
                _state["map_zoom"] = 17   # street-level — appropriate for motion tracks

            _build_map()
            _state["_stream_updates_pending"] = True
        except Exception as exc:
            logger.warning("MotionWorker: persist/rebuild failed: %s", exc)
        
