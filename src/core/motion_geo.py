"""
core/motion_geo.py - is a motion track a fixed point seen from a moving camera?

Each hit of a track is stored as an observation: the camera ray through the
blob centre (from the frame's drongo geometry) and the expected random error
of that ray's ground crossing. The test asks drongo's fit_fixed_point whether
ONE point, at some height inside the mission's terrain profile, explains all
observations; the decision is a chi-square test against the expected noise,
so it means the same at 50 m and at 500 m range.

Policy (asymmetric, decided 9 Dec):
  - The whole track history is used (no window cap).
  - "clear" (a mover) can be decided as soon as chi2 exceeds the quantile; with
    chi2 above CLEAR_LOCK x the quantile the verdict is locked: a bird that later
    hovers is still a bird.
  - "world_fixed" needs a time span long enough for a mover at the minimum target
    speed to have shown itself, and is re-tested as the track grows.
  - Tracks whose rays look above the horizon are "unlocatable".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from drongo import FrameGeometry, PoseSigma, chi2_red_quantile, fit_fixed_point

# Height ranges (m above the takeoff point) a fixed point may have, per terrain.
# Proposed defaults (design doc 3.7); open_mountain uses MOTION_TERRAIN_RELIEF_M.
TERRAIN_H_RANGE = {
    "urban": (-10.0, 150.0),
    "open_flat": (-10.0, 40.0),
}
CLEAR_LOCK = 3.0          # chi2_red above this multiple of the quantile locks "clear"


@dataclass(frozen=True)
class Observation:
    t_ms: float
    C: np.ndarray            # (3,) camera centre, ENU
    d: np.ndarray            # (3,) unit ray direction, ENU
    sigma0_m: float          # angular error (pixel + attitude) at the ground plane z = 0
    sigma_pos_m: float       # camera position error (same at every height)


def observe(geom: FrameGeometry, uv_full: np.ndarray, pixel_sigma_px: float,
            pose_sigma: PoseSigma) -> Optional[Observation]:
    """Observation for pixel uv (full resolution). None for rays that do not reach the
    ground in front of the camera (above the horizon)."""
    uv = np.asarray(uv_full, float).reshape(1, 2)
    d = geom.rays_world(uv)[0]
    if d[2] >= -math.sin(math.radians(1.0)):
        return None
    angular = PoseSigma(yaw_deg=pose_sigma.yaw_deg, pitch_deg=pose_sigma.pitch_deg,
                        roll_deg=pose_sigma.roll_deg)
    cov = geom.en_covariance(uv, 0.0, pixel_sigma_px=pixel_sigma_px, pose_sigma=angular)[0]
    if not np.all(np.isfinite(cov)):
        return None
    return Observation(float(geom.pose.t_ms), geom.camera_enu_m, d,
                       math.sqrt(float(np.trace(cov)) / 2), float(pose_sigma.pos_m))


def observe_many(geom: FrameGeometry, uv_full: np.ndarray, pixel_sigma_px: float,
                 pose_sigma: PoseSigma) -> list[Optional[Observation]]:
    """observe() for N pixels at once (one covariance propagation for all)."""
    uv = np.asarray(uv_full, float).reshape(-1, 2)
    if not len(uv):
        return []
    d = geom.rays_world(uv)
    angular = PoseSigma(yaw_deg=pose_sigma.yaw_deg, pitch_deg=pose_sigma.pitch_deg,
                        roll_deg=pose_sigma.roll_deg)
    cov = geom.en_covariance(uv, 0.0, pixel_sigma_px=pixel_sigma_px, pose_sigma=angular)
    t, C, lim = float(geom.pose.t_ms), geom.camera_enu_m, -math.sin(math.radians(1.0))
    out: list[Optional[Observation]] = []
    for di, ci in zip(d, cov):
        if di[2] >= lim or not np.all(np.isfinite(ci)):
            out.append(None)
        else:
            out.append(Observation(t, C, di, math.sqrt(float(np.trace(ci)) / 2), float(pose_sigma.pos_m)))
    return out


def h_range(cfg) -> tuple[float, float]:
    lo = getattr(cfg, "WF_H_MIN_M", None)
    hi = getattr(cfg, "WF_H_MAX_M", None)
    terrain = getattr(cfg, "TERRAIN", "urban")
    if terrain == "open_mountain":
        relief = float(getattr(cfg, "TERRAIN_RELIEF_M", 300.0))
        base = (-relief, relief + 40.0)
    else:
        base = TERRAIN_H_RANGE.get(terrain, TERRAIN_H_RANGE["urban"])
    return (base[0] if lo is None else lo, base[1] if hi is None else hi)


def _sigma_at(obs: list[Observation], h: float) -> np.ndarray:
    """Angular errors scale with the distance along the ray to the plane z = h."""
    Cz = np.array([o.C[2] for o in obs])
    s0 = np.array([o.sigma0_m for o in obs])
    sp = np.array([o.sigma_pos_m for o in obs])
    scale = np.clip((Cz - h) / Cz, 1e-3, None)
    return np.sqrt((s0 * scale) ** 2 + sp ** 2)


def classify(track, cfg) -> None:
    """Update track.wf_status / wf_chi2 / wf_variance_m / wf_best_h_m / confidence
    from track.obs (list[Observation])."""
    obs = track.obs
    if track.wf_status == "clear" and track.wf_locked:
        return
    if track.wf_status == "static":          # core/static_check.py verdict: final
        return
    if len(obs) < 8:
        return
    C = np.array([o.C for o in obs]); d = np.array([o.d for o in obs])
    lo, hi = h_range(cfg)
    clearance = float(getattr(cfg, "WF_CLEARANCE_M", 10.0))
    f0 = fit_fixed_point(C, d, h_range=(lo, hi), clearance_m=clearance)
    if f0 is None:
        return
    sig = _sigma_at(obs, f0.h_m)
    f = fit_fixed_point(C, d, sigma_m=sig, h_range=(lo, hi), clearance_m=clearance)
    if f is None:
        return
    p = float(getattr(cfg, "WF_P", 0.99))
    q = chi2_red_quantile(p, f.dof)
    track.wf_chi2 = float(f.chi2_red)
    track.wf_variance_m = float(f.rms_m)
    track.wf_best_h_m = float(f.h_m)

    ratio = f.chi2_red / q
    if ratio > 1.0:
        track.wf_status = "clear"
        track.wf_locked = ratio > CLEAR_LOCK
        if track.suppressed_by == "world_fixed":
            track.suppressed = False
            track.suppressed_by = ""
    else:
        # static is decided only once a mover at the minimum speed would have shown:
        # uniform motion v over span T gives an rms spread v T / sqrt(12)
        v_min = float(getattr(cfg, "MIN_TARGET_SPEED_MS", 1.0))
        span_s = (obs[-1].t_ms - obs[0].t_ms) / 1000.0
        needed_s = math.sqrt(12.0 * q) * float(np.median(sig)) / max(v_min, 1e-3)
        if span_s >= needed_s:
            track.wf_status = "world_fixed"
            track.suppressed = True
            track.suppressed_by = "world_fixed"
    hit_conf = min(1.0, track.hit_count / 60.0)
    miss_rate = track.miss_count / max(track.hit_count + track.miss_count, 1)
    move_conf = 0.0 if ratio <= 1.0 else 1.0 - math.exp(-(ratio - 1.0))
    track.confidence = 0.65 * move_conf + 0.25 * hit_conf + 0.10 * (1.0 - miss_rate)
