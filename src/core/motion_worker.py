"""
motion_worker.py — Stateful Per-Frame Motion Processor

Computer vision (homography, foreground, blobs, tracking) lives here and in
core.motion. Geometry does not: every frame comes with a drongo FrameGeometry
from the mission's core.georef.GeoContext, and every pixel <-> ground question
is put to it. The camera position is the telemetry's (GPS fixes, interpolated),
in the same local frame as the ground points it is compared with.

See stats() for diagnostic counters.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from collections import deque
from drongo import FrameGeometry, apply_h, relative_homography

from core.attitude import AttitudeRefiner
from core import motion_geo
from core import residual_motion
from drongo import PoseSigma

from core.motion import (
    MOG2_HISTORY, MOG2_VAR_THRESHOLD, MORPH_KSIZE,
    WF_MIN_SAMPLES, WF_RETEST_EVERY, WF_MAX_EVALS,
    MAX_EXTRA_PERSIST, MATCH_DIST_M,
    VLM_SNAPSHOT_INTERVAL, VLM_SNAP_LONG_EDGE, MATCH_DIST_PX_FALLBACK,
    estimate_homography, warp_frame,
    foreground_mog2, foreground_diff, foreground_flow,
    detect_blobs, apply_isolation_gate, clean_mask,
    world_fixed_variance_test, _wf_update_confidence,
    MotionTrack, MotionTracker,
    annotate, DEFAULT_MIN_CONFIDENCE,
    vlm_classify_visible_movers, _HAS_OPENAI,
)

logger = logging.getLogger(__name__)



def scaled_geometry(geom: FrameGeometry, w: int, h: int) -> FrameGeometry:
    """The same camera and pose for an image resized to w x h."""
    if geom.img_size == (w, h):
        return geom
    return FrameGeometry(geom.pose, geom.intrinsics.scaled(w, h), geom.frame, geom.ground,
                         R_world_from_cam=geom.R_world_from_cam, camera_enu_m=geom.camera_enu_m,
                         min_depression_deg=geom.min_depression_deg, max_range_m=geom.max_range_m)


def merge_blobs(blobs: list[dict], gap_px: float) -> list[dict]:
    """Join blobs whose boxes are within gap_px of each other: a slow or uniform
    object leaves several pieces in the difference (front, back, edges), and each
    would start its own track."""
    n = len(blobs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    box = np.array([b["bbox"] for b in blobs], float)          # x, y, w, h
    x0, y0, x1, y1 = box[:, 0], box[:, 1], box[:, 0] + box[:, 2], box[:, 1] + box[:, 3]
    for i in range(n):
        dx = np.maximum(0, np.maximum(x0[i] - x1, x0 - x1[i]))
        dy = np.maximum(0, np.maximum(y0[i] - y1, y0 - y1[i]))
        for j in np.nonzero((dx <= gap_px) & (dy <= gap_px))[0]:
            if j > i:
                parent[find(int(j))] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    if len(groups) == n:
        return blobs
    out = []
    for idx in groups.values():
        if len(idx) == 1:
            out.append(blobs[idx[0]])
            continue
        a = np.array([blobs[i]["area"] for i in idx], float)
        cx = float(np.dot(a, [blobs[i]["cx"] for i in idx]) / a.sum())
        cy = float(np.dot(a, [blobs[i]["cy"] for i in idx]) / a.sum())
        bx0, by0 = int(x0[idx].min()), int(y0[idx].min())
        bx1, by1 = int(x1[idx].max()), int(y1[idx].max())
        m = dict(blobs[idx[0]])
        m.update(cx=cx, cy=cy, bbox=(bx0, by0, bx1 - bx0, by1 - by0), area=float(a.sum()))
        out.append(m)
    return out


class MotionProcessor:
    """
    Stateful per-frame motion detection processor.

    reset_segment() resets only the foreground model. There is no geometric
    state to carry across segments: the camera position of every frame comes
    from telemetry through its FrameGeometry.
    """

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._tracker = MotionTracker(persist=cfg.PERSIST_FRAMES,
                                      match_dist_px=MATCH_DIST_PX_FALLBACK)
        self._mog2:      Optional[cv2.BackgroundSubtractorMOG2] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_geom_det: Optional[FrameGeometry] = None
        self.last_geom: Optional[FrameGeometry] = None
        # earlier frames for differencing over a longer gap: (gray, H from the frame before)
        gap_cap = 2 * int(math.ceil(float(getattr(cfg, "DIFF_GAP_MAX_S", 0.5)) * 30)) + 1
        self._hist: deque = deque(maxlen=gap_cap)
        self._last_ms: Optional[int] = None
        self._dt_s: float = 1 / 30
        self._gaps: list[int] = []
        # gimbal angles refined from the image (DJI stores them in 0.1 deg steps)
        self._attitude = (AttitudeRefiner(tau_s=getattr(cfg, "ATTITUDE_TAU_S", 5.0))
                          if getattr(cfg, "ATTITUDE_REFINE", True) else None)
        # residual motion under each blob vs parallax of static objects (plane + parallax)
        self._residual = (residual_motion.ResidualMotion(
                              gap_max=int(getattr(cfg, "RES_GAP_MAX", 4)),
                              parallax_max_px=float(getattr(cfg, "RES_PARALLAX_MAX_PX", 3.0)),
                              kappa=float(getattr(cfg, "RES_KAPPA", 0.1)))
                          if getattr(cfg, "RESIDUAL_TEST", True) else None)

        self._warp_failures = 0
        self._warp_from_telemetry = 0
        self._h_disagreement_px: list[float] = []
        self._raw_blobs = 0
        self._gated_blobs = 0
        self._isolation_filtered = 0
        self._vegetation_filtered = 0
        self._range_suppressed = 0
        self._obs_off_ground = 0
        self._seen_track_ids: set = set()
        self._vlm_snapshots: list[tuple] = []
        self._vlm_suppressed = 0
        self._proc_count = 0
        self._frame_times: list[float] = []
        self._t_last: float = time.time()

    def reset_segment(self) -> None:
        """Call at a stream restart: resets the foreground model only."""
        self._mog2      = None
        self._prev_gray = None
        self._prev_geom_det = None
        self._hist.clear()
        self._last_ms = None
        if self._attitude is not None:
            self._attitude.reset()
        if self._residual is not None:
            self._residual.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        geom: Optional[FrameGeometry],
        frame_idx: int,
        frame_ms: int,
        det_scale: float = 0.5,
        mode: str = "mog2",
        isolation_radius_m: float = 0.0,
        max_range_m: float = 0.0,
        min_displacement_m: float = 0.0,
        flow_threshold_px: float = 2.0,
        vlm_classify: bool = False,
        vlm_api_key: str = "",
        crops_dir: Optional[Path] = None,
        pose_is_measured: bool = True,
    ) -> tuple[np.ndarray, list]:
        """geom: drongo geometry of this frame at full resolution, or None
        (no telemetry: no metric gates, no geo-positions, no world-fixed test).
        pose_is_measured=False (an assumed, fixed pose): positions are kept for
        display but the world-fixed test is not run; tracks become 'unverifiable'."""
        cfg = self._cfg
        self._proc_count += 1
        full_h, full_w = frame.shape[:2]

        det_w = max(1, int(full_w * det_scale))
        det_h = max(1, int(full_h * det_scale))
        det_to_full = 1.0 / det_scale

        proc_scale = getattr(cfg, "PROCESS_SCALE", 0.5)
        proc_w = max(1, int(full_w * proc_scale))
        proc_h = max(1, int(full_h * proc_scale))
        ann_scale = det_scale / proc_scale
        morph_k = max(1, int(MORPH_KSIZE * det_scale / 0.5))

        # ── Geometry at detection resolution ────────────────────────────────
        geom_det = scaled_geometry(geom, det_w, det_h) if geom is not None else None
        alt_m = float(geom.camera_enu_m[2]) if geom is not None else 0.0
        gsd_m = 0.0                                  # reference GSD: centre of the visible ground
        sky_row = 0
        if geom_det is not None:
            clip = geom_det.clip_row_px()
            sky_row = det_h if clip is None else int(math.ceil(clip))
            if clip is not None:
                g = float(geom_det.gsd_m_per_px([[det_w / 2, (clip + det_h) / 2]])[0])
                gsd_m = g if math.isfinite(g) and g > 0 else 0.0
        gsd_cm = gsd_m * 100.0

        self._tracker.match_dist_px = (max(20.0, MATCH_DIST_M / gsd_m) if gsd_m > 0
                                       else float(MATCH_DIST_PX_FALLBACK))
        isolation_radius_px = isolation_radius_m / gsd_m if isolation_radius_m > 0 and gsd_m > 0 else 0.0

        detect = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
        gray   = cv2.cvtColor(detect, cv2.COLOR_BGR2GRAY)
        small  = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA) if det_w != proc_w else detect

        fg_mask    = None
        warp_ok    = False
        n_inliers  = 0
        scene_speed = 0.0
        H = None

        if self._prev_gray is not None:
            H, n_inliers = estimate_homography(self._prev_gray, gray, sky_row=min(sky_row, det_h - 1))
        if geom_det is not None:
            if self._attitude is not None and pose_is_measured:
                H_raw = (relative_homography(self._prev_geom_det, geom_det)
                         if self._prev_geom_det is not None else None)
                geom_det = self._attitude.refine(geom_det, H, frame_ms)
                geom = scaled_geometry(geom_det, full_w, full_h)
            else:
                H_raw = None
        if self._residual is not None:
            self._residual.push(gray, geom_det if pose_is_measured else None)
        if self._prev_gray is not None:
            H_tel = None
            if geom_det is not None and self._prev_geom_det is not None:
                H_tel = relative_homography(self._prev_geom_det, geom_det)
            if H is not None and H_tel is not None:
                # telemetry health: how far the measured and the telemetry-predicted
                # ground motion disagree, on a grid over the visible ground
                gy, gx = np.mgrid[sky_row:det_h:max(1, det_h // 8), 0:det_w:max(1, det_w // 8)]
                pts = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
                if len(pts):
                    # raw telemetry (before refinement) vs the measured motion
                    H_cmp = H_raw if H_raw is not None else H_tel
                    d = np.linalg.norm(apply_h(H, pts) - apply_h(H_cmp, pts), axis=1)
                    self._h_disagreement_px.append(float(np.median(d)))
            if H is None and H_tel is not None:
                H = H_tel                              # KLT failed: warp by telemetry, not left unwarped
                self._warp_from_telemetry += 1
            if H is not None:
                warp_ok = True
                scene_speed = math.hypot(float(H[0, 2]), float(H[1, 2]))
                warped_prev = warp_frame(self._prev_gray, H, (det_h, det_w))
            else:
                warped_prev = self._prev_gray
                self._warp_failures += 1

            # difference over a gap long enough for a slow target to show (None: one frame)
            gap_diff = (self._gap_difference(gray, H, gsd_m, frame_ms)
                        if warp_ok and mode in ("mog2", "diff") else None)

            if mode == "mog2":
                if self._mog2 is None:
                    self._mog2 = cv2.createBackgroundSubtractorMOG2(
                        history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD,
                        detectShadows=False)
                fg_mask = foreground_mog2(self._mog2, warped_prev, gray)
            elif mode == "flow":
                fg_mask = foreground_flow(self._prev_gray, gray, H=H if warp_ok else None,
                                          threshold_px=flow_threshold_px)
            else:
                fg_mask = foreground_diff(warped_prev, gray)
            if gap_diff is not None and fg_mask is not None:
                # Only near candidates: the one-frame mask or a live track (confirmed or
                # not) marks where something may move; there the gap difference fills in
                # a slow, uniform target. Elsewhere it would add the parallax of every
                # tall structure over the longer baseline. Thresholded, not MOG2: MOG2
                # learns a target that stays at one image position (a followed car).
                fg_mask = cv2.bitwise_or(fg_mask, cv2.bitwise_and(
                    self._threshold_diff(gap_diff), self._candidate_roi(fg_mask, gsd_m)))

        speed_excess      = max(0.0, scene_speed - cfg.MAX_SCENE_SPEED)
        extra_persist     = min(int(speed_excess / cfg.PERSIST_SPEED_STEP), MAX_EXTRA_PERSIST)
        effective_persist = cfg.PERSIST_FRAMES + extra_persist
        min_disp_px = min_displacement_m / gsd_m if min_displacement_m > 0 and gsd_m > 0 else 0.0
        fg_fraction = float(np.count_nonzero(fg_mask)) / fg_mask.size if fg_mask is not None else 0.0

        tracks: list = []
        if fg_mask is not None:
            min_px = float(getattr(cfg, "MIN_BLOB_AREA_PX", 10.0)) * (det_scale / 0.5) ** 2
            blobs, n_raw = detect_blobs(fg_mask, min_px, float("inf"), morph_k=morph_k)
            merge_m = float(getattr(cfg, "BLOB_MERGE_M", 1.5))
            if merge_m > 0 and gsd_m > 0 and len(blobs) > 1:
                blobs = merge_blobs(blobs, merge_m / gsd_m)
            blobs = self._size_gate(blobs, geom_det, gsd_m)
            if getattr(cfg, "VEGETATION_GATE", True) and blobs:
                n_before = len(blobs)
                blobs = self._vegetation_gate(blobs, detect, clean_mask(fg_mask, ksize=morph_k))
                self._vegetation_filtered += n_before - len(blobs)
            self._raw_blobs += n_raw
            if isolation_radius_px > 0:
                n_before = len(blobs)
                blobs = apply_isolation_gate(blobs, isolation_radius_px)
                self._isolation_filtered += n_before - len(blobs)
            self._gated_blobs += len(blobs)
            tracks = self._tracker.update(blobs, frame_idx,
                                          effective_persist=effective_persist,
                                          min_displacement_px=min_disp_px)
            for t in self._tracker.confirmed:
                if t.track_id not in self._seen_track_ids:
                    self._seen_track_ids.add(t.track_id)
                    logger.debug("  ✓ T%d confirmed frame=%d alt=%.0fm gsd=%.1fcm hits=%d",
                                 t.track_id, frame_idx, alt_m, gsd_cm, t.hit_count)
                    t.confirm_frame_idx = frame_idx
                    if t.bbox:
                        x, y, w, h = t.bbox
                        t.confirm_bbox_full = (int(x*det_to_full), int(y*det_to_full),
                                               int(w*det_to_full), int(h*det_to_full))
                    if crops_dir and t.bbox:
                        x, y, w, h = t.bbox
                        fx=int(x*det_to_full); fy=int(y*det_to_full)
                        fw=int(w*det_to_full); fh=int(h*det_to_full)
                        crop = frame[max(0,fy):min(full_h,fy+fh), max(0,fx):min(full_w,fx+fw)]
                        if crop.size > 0:
                            cv2.imwrite(str(crops_dir/f"T{t.track_id:04d}_f{frame_idx:05d}.jpg"), crop)
            if vlm_classify and self._proc_count % VLM_SNAPSHOT_INTERVAL == 0:
                snap_scale = min(1.0, VLM_SNAP_LONG_EDGE / max(full_w, full_h))
                sh = int(full_h * snap_scale); sw = int(full_w * snap_scale)
                self._vlm_snapshots.append((frame_idx,
                    cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)))
        else:
            self._tracker.update([], frame_idx)

        # ── Geo observations: ground point (h = 0) and camera, both from drongo ──
        fixed_point = getattr(cfg, "WF_METHOD", "fixed_point") == "fixed_point"
        if geom is not None and tracks:
            C = geom.camera_enu_m
            cam_lat, cam_lon = geom.frame.to_wgs84([C[:2]])[0]
            pose_sigma = PoseSigma(pos_m=getattr(cfg, "POSE_JITTER_POS_M", 0.1),
                                   yaw_deg=getattr(cfg, "POSE_JITTER_DEG", 0.01),
                                   pitch_deg=getattr(cfg, "POSE_JITTER_DEG", 0.01),
                                   roll_deg=getattr(cfg, "POSE_JITTER_DEG", 0.01))
            for track in tracks:
                if len(track.geo_history) + track.off_ground >= track.hit_count:
                    continue                                   # one observation per hit
                uv = np.array([[track.cx * det_to_full, track.cy * det_to_full]])
                lat_g, lon_g = geom.pixel_to_lat_lon(uv)[0]
                if not (math.isfinite(lat_g) and math.isfinite(lon_g)):
                    self._obs_off_ground += 1                  # at or above the horizon
                    track.off_ground += 1
                    continue
                if max_range_m > 0 and float(geom.ground_range_m(uv)[0]) > max_range_m:
                    if not track.suppressed:
                        track.suppressed = True
                        track.suppressed_by = "range"
                        self._range_suppressed += 1
                    continue
                track.geo_history.append((float(lat_g), float(lon_g)))
                track.camera_history.append((float(cam_lat), float(cam_lon), float(C[2])))
                if fixed_point:
                    o = motion_geo.observe(geom, uv[0], getattr(cfg, "CENTROID_SIGMA_PX", 2.0), pose_sigma)
                    if o is not None:
                        track.obs.append(o)

        # ── World-fixed test ────────────────────────────────────────────────
        _wf_thr = cfg.WF_THRESHOLD_M
        # world_fixed becomes permanent after WF_MAX_EVALS evaluations (8, 23, 38 obs by default)
        sticky_n = WF_MIN_SAMPLES + (WF_MAX_EVALS - 1) * WF_RETEST_EVERY
        if fixed_point:
            # chi-square fixed-point test on camera rays (core/motion_geo.py)
            for track in tracks:
                if not pose_is_measured or geom is None:
                    if track.confirmed and track.wf_status == "pending":
                        track.wf_status = "unverifiable"       # camera motion unknown
                    continue
                if track.confirmed and track.wf_status == "pending" and track.off_ground > max(len(track.obs), 8):
                    track.wf_status = "unlocatable"            # looks above the horizon
                    continue
                n_obs = len(track.obs)
                if n_obs < WF_MIN_SAMPLES or track.last_wf_test_n == n_obs:
                    continue
                if not (n_obs == WF_MIN_SAMPLES or (n_obs - WF_MIN_SAMPLES) % WF_RETEST_EVERY == 0):
                    continue
                track.last_wf_test_n = n_obs
                motion_geo.classify(track, cfg)
        for track in ([] if fixed_point else tracks):        # legacy: world_fixed_variance_test
            if not pose_is_measured or geom is None:
                if track.confirmed and track.wf_status == "pending":
                    track.wf_status = "unverifiable"           # camera motion unknown
                continue
            if track.wf_status == "world_fixed" and track.last_wf_test_n >= sticky_n:
                continue
            n_obs = len(track.geo_history)
            if n_obs < WF_MIN_SAMPLES:
                continue
            if not (n_obs == WF_MIN_SAMPLES or
                    (n_obs - WF_MIN_SAMPLES) % WF_RETEST_EVERY == 0):
                continue
            if track.last_wf_test_n == n_obs:
                continue                                       # no new observation since

            min_var, best_h = world_fixed_variance_test(track)
            track.wf_variance_m = min_var
            track.wf_best_h_m   = best_h
            track.last_wf_test_n = n_obs

            if min_var < _wf_thr:
                was = track.suppressed
                track.suppressed    = True
                track.suppressed_by = "world_fixed"
                track.wf_status     = "world_fixed"
                if not was:
                    logger.debug("  ○ T%d world-fixed var=%.3fm h=%.0fm baseline=%.2fm",
                                 track.track_id, min_var, best_h, track.cam_baseline_m)
            else:
                track.wf_status = "clear"
                if track.suppressed_by == "world_fixed":   # re-evaluation reversed the verdict
                    track.suppressed    = False
                    track.suppressed_by = ""
                _wf_update_confidence(track, min_var, _wf_thr)

        # ── Residual-motion test (after the fixed-point test, can only make movers static) ──
        if self._residual is not None and geom_det is not None and pose_is_measured:
            h_hint_default = float(getattr(cfg, "RES_H_HINT_M", 30.0))
            # only tracks the fixed-point test leaves as movers (or that this test made static)
            todo = [t for t in tracks
                    if t.miss_count == 0 and t.hit_count >= 2
                    and (t.wf_status in ("clear", "pending") or t.suppressed_by == "parallax")]
            pts = [(np.array([t.cx, t.cy], float),
                    t.wf_best_h_m if t.wf_best_h_m > -1e5 and t.wf_chi2 >= 0 else h_hint_default) for t in todo]
            for track, m in zip(todo, self._residual.measure_many(pts)):
                if m is not None:
                    track.res_chi.append(m[0])
                if track.confirmed:
                    residual_motion.decide(track, cfg)

        if isolation_radius_px > 0:
            active_conf = [t for t in tracks if t.confirmed and t.wf_status == "clear"]
            for t in active_conf:
                t.is_isolated = not any(
                    other.track_id != t.track_id and
                    math.hypot(t.cx - other.cx, t.cy - other.cy) <= isolation_radius_px
                    for other in active_conf)

        _now = time.time()
        self._frame_times.append(_now - self._t_last)
        self._t_last = _now
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        live_fps = 1.0 / (sum(self._frame_times) / len(self._frame_times)) if self._frame_times else 0.0

        min_conf = getattr(cfg, "MIN_CONFIDENCE", DEFAULT_MIN_CONFIDENCE)
        annotated = annotate(
            small, tracks, ann_scale,
            frame_idx, frame_ms, alt_m, gsd_cm,
            n_inliers, mode, warp_ok,
            scene_speed, fg_fraction, effective_persist,
            isolation_radius_px=isolation_radius_px,
            live_fps=live_fps,
            wf_threshold=cfg.WF_THRESHOLD_M,
            min_confidence=min_conf,
        )
        self._prev_gray = gray
        self._prev_geom_det = geom_det
        self._hist.append((gray, H if warp_ok else None))
        if self._last_ms is not None and frame_ms > self._last_ms:
            self._dt_s = 0.9 * self._dt_s + 0.1 * (frame_ms - self._last_ms) / 1000.0
        self._last_ms = frame_ms
        self.last_geom = geom                  # full-resolution geometry used for this frame
        return annotated, tracks

    def _diff_gap(self, gsd_m: float) -> int:
        """Frames to difference over: enough for a target at the minimum speed to move
        DIFF_MIN_PX pixels at the reference GSD, at most DIFF_GAP_MAX_S. Only when a
        target spans many pixels (DIFF_OBJECT_M / GSD >= DIFF_LARGE_OBJECT_PX): a small
        target changes its whole footprint even with a sub-pixel shift, while a large
        uniform one changes only at its edges. Far-away scenes keep one frame and
        avoid the extra parallax of a long gap. One frame without geometry."""
        cfg = self._cfg
        gap_max = int(round(float(getattr(cfg, "DIFF_GAP_MAX_S", 0.5)) / max(self._dt_s, 1e-3)))
        if gsd_m <= 0 or gap_max <= 1:
            return 1
        if float(getattr(cfg, "DIFF_OBJECT_M", 4.0)) / gsd_m < float(getattr(cfg, "DIFF_LARGE_OBJECT_PX", 12.0)):
            return 1
        v = float(getattr(cfg, "MIN_TARGET_SPEED_MS", 1.0)) * self._dt_s       # metres per frame
        k = int(math.ceil(float(getattr(cfg, "DIFF_MIN_PX", 3.0)) * gsd_m / max(v, 1e-6)))
        return max(1, min(k, gap_max))

    def _candidate_roi(self, mask: np.ndarray, gsd_m: float) -> np.ndarray:
        """Where the gap difference may add foreground: the one-frame mask and the
        boxes of live tracks, grown by about one target length."""
        pad = int(np.clip(float(getattr(self._cfg, "DIFF_OBJECT_M", 4.0)) / max(gsd_m, 1e-6), 3, 80))
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pad + 1, 2 * pad + 1))
        roi = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), k)
        h, w = mask.shape
        for t in self._tracker._tracks:
            if t.alive:
                x, y, bw, bh = (int(v) for v in t.bbox)
                cv2.rectangle(roi, (max(0, x - pad), max(0, y - pad)),
                              (min(w - 1, x + bw + pad), min(h - 1, y + bh + pad)), 255, -1)
        return roi

    def _vegetation_gate(self, blobs: list[dict], bgr: np.ndarray, mask: np.ndarray) -> list[dict]:
        """Drop blobs that are leaves: more than VEGETATION_MAX_FRAC of the blob's own
        foreground pixels are green in the current frame (G above both R and B by 5%,
        excess-green chromaticity above VEGETATION_EXG). Judged on the foreground
        pixels, not the box: a bird over trees or a car on grass still shows its own
        non-green pixels, and yellow (R ~ G) is not green. Colour video only."""
        if bgr.ndim != 3:
            return blobs
        exg_min = float(getattr(self._cfg, "VEGETATION_EXG", 0.08))
        frac_max = float(getattr(self._cfg, "VEGETATION_MAX_FRAC", 0.8))
        out = []
        for b in blobs:
            x, y, w, h = (int(v) for v in b["bbox"])
            p = bgr[max(0, y):y + max(1, h), max(0, x):x + max(1, w)].astype(np.float32)
            m = mask[max(0, y):y + max(1, h), max(0, x):x + max(1, w)] > 0
            if p.size == 0 or not m.any():
                out.append(b)
                continue
            B, G, R = p[..., 0][m], p[..., 1][m], p[..., 2][m]
            green = (G > 1.05 * R) & (G > 1.05 * B) & ((2 * G - R - B) / (B + G + R + 1e-3) > exg_min)
            if float(green.mean()) <= frac_max:
                out.append(b)
        return out

    def _threshold_diff(self, d: np.ndarray) -> np.ndarray:
        """DIFF_THRESHOLD grey levels, raised to DIFF_NOISE_K x the robust noise of the
        difference over the covered part of the frame (texture, exposure changes)."""
        v = d.ravel()[::7]
        thr = float(getattr(self._cfg, "DIFF_THRESHOLD", 25))
        if v.size > 100:
            med = float(np.median(v))
            thr = max(thr, med + float(getattr(self._cfg, "DIFF_NOISE_K", 4.0)) * 1.4826 * float(np.median(np.abs(v - med))))
        _, m = cv2.threshold(d, thr, 255, cv2.THRESH_BINARY)
        return m

    def _chain_h(self, H_cur: np.ndarray, k: int) -> Optional[np.ndarray]:
        """Ground homography from the frame k back to the current one."""
        if k > len(self._hist):
            return None
        Hc = H_cur.copy()
        for j in range(1, k):
            Hj = self._hist[-j][1]                 # (frame -j-1) -> (frame -j)
            if Hj is None:
                return None
            Hc = Hc @ Hj
        return Hc

    def _gap_difference(self, gray: np.ndarray, H_cur: np.ndarray, gsd_m: float,
                        frame_ms: int) -> Optional[np.ndarray]:
        """|I - W(I_-k)|, and with DIFF_DOUBLE the minimum with |I - W(I_-2k)|: the
        place an object left k frames ago differs from only one of the two, so its
        ghost drops out, while the object differs from both. Pixels the earlier frames
        did not cover are zero. None: fall back to the one-frame difference."""
        k = self._diff_gap(gsd_m)
        while k > 1 and self._chain_h(H_cur, k) is None:
            k -= 1
        self._gaps.append(k)
        if k <= 1:
            return None
        h, w = gray.shape
        out = None
        for kk in ((k, 2 * k) if getattr(self._cfg, "DIFF_DOUBLE", True) else (k,)):
            Hk = self._chain_h(H_cur, kk)
            if Hk is None:
                continue
            prev = self._hist[-kk][0]
            wp = cv2.warpPerspective(prev, Hk, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.warpPerspective(np.full_like(prev, 255), Hk, (w, h), flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            d = cv2.absdiff(wp, gray)
            d[cv2.erode(valid, np.ones((5, 5), np.uint8)) == 0] = 0
            out = d if out is None else np.minimum(out, d)
        return out

    def _size_gate(self, blobs: list[dict], geom_det: Optional[FrameGeometry], gsd_ref: float) -> list[dict]:
        """Physical size gate, with the GSD at each blob's own position (it varies
        several-fold across an oblique frame). Blobs off the visible ground use the
        reference GSD; without geometry only the pixel floor applies."""
        if not blobs or (geom_det is None and gsd_ref <= 0):
            return blobs
        cfg = self._cfg
        if geom_det is not None:
            uv = np.array([[b["cx"], b["cy"]] for b in blobs])
            gsd = geom_det.gsd_m_per_px(uv)
            gsd = np.where(np.isfinite(gsd) & (gsd > 0), gsd, gsd_ref)
        else:
            gsd = np.full(len(blobs), gsd_ref)
        out = []
        for b, g in zip(blobs, gsd):
            if g <= 0:
                out.append(b)
                continue
            area_m2 = b["area"] * g * g
            if cfg.MIN_OBJECT_M ** 2 <= area_m2 <= cfg.MAX_OBJECT_M ** 2:
                out.append(b)
        return out

    def run_vlm_postprocess(self, snap_scale: float, api_key: str) -> int:
        if not self._vlm_snapshots or not _HAS_OPENAI or not api_key:
            return 0
        n = vlm_classify_visible_movers(self._vlm_snapshots, snap_scale,
                                        self._tracker.all_confirmed_ever, api_key)
        self._vlm_suppressed = n
        return n

    def all_tracks_ever(self) -> list:
        return self._tracker.all_confirmed_ever

    def stats(self) -> dict:
        all_conf = self._tracker.all_confirmed_ever
        n_sup    = sum(1 for t in all_conf if t.suppressed)
        hd = self._h_disagreement_px
        return {
            "confirmed_tracks":   len(self._seen_track_ids),
            "suppressed_tracks":  n_sup,
            "visible_movers":     len(all_conf) - n_sup,
            "vlm_suppressed":     self._vlm_suppressed,
            "warp_failures":      self._warp_failures,
            "vegetation_filtered": self._vegetation_filtered,
            "diff_gap_median":    float(np.median(self._gaps)) if self._gaps else None,
            "warp_from_telemetry": self._warp_from_telemetry,
            "h_disagreement_px_median": round(float(np.median(hd)), 2) if hd else None,
            "blobs_raw":          self._raw_blobs,
            "blobs_passed_gate":  self._gated_blobs,
            "range_suppressed":   self._range_suppressed,
            "isolation_filtered": self._isolation_filtered,
            "observations_off_ground": self._obs_off_ground,
            "attitude_refined": None if self._attitude is None else self._attitude.n_refined,
            "attitude_rejected": None if self._attitude is None else self._attitude.n_rejected,
        }
