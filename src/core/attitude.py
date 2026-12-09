"""
core/attitude.py - camera attitude refined from the image.

DJI telemetry stores gimbal angles in 0.1 deg steps; at 4K and a 70 deg field
of view one step is about 5 px, so the telemetry alone predicts the image
motion of static ground to only a few pixels. The image measures that motion
far better: the KLT + RANSAC ground homography between consecutive frames.

AttitudeRefiner keeps a small per-frame correction (yaw, pitch, roll offsets
to the telemetry) such that drongo's predicted ground homography between the
previous refined frame and the current one reproduces the measured one:

  short term : the image (frame-to-frame motion, sub-pixel)
  long term  : the telemetry; the offset decays to zero with time constant
               tau_s, so errors in the image chain cannot accumulate

Positions stay as the telemetry gives them (GPS fixes, interpolated by drongo).
Only consecutive frames are used, so moving objects and parallax affect the
fit only through the homography, which RANSAC already makes robust.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from drongo import FrameGeometry, apply_h, relative_homography

_ANGLES = ("gimbal_yaw_deg", "gimbal_pitch_deg", "gimbal_roll_deg")


def with_offsets(geom: FrameGeometry, d: np.ndarray) -> FrameGeometry:
    """Same frame, with yaw / pitch / roll offsets (deg) added to the pose."""
    p = geom.pose
    pose = p.with_(gimbal_yaw_deg=(p.gimbal_yaw_deg + d[0]) % 360.0,
                   gimbal_pitch_deg=p.gimbal_pitch_deg + d[1],
                   gimbal_roll_deg=p.gimbal_roll_deg + d[2])
    return FrameGeometry(pose, geom.intrinsics, geom.frame, geom.ground,
                         camera_enu_m=geom.camera_enu_m,
                         min_depression_deg=geom.min_depression_deg, max_range_m=geom.max_range_m)


class AttitudeRefiner:
    def __init__(self, tau_s: float = 5.0, max_offset_deg: float = 1.5,
                 max_residual_px: float = 3.0, grid: int = 8) -> None:
        self.tau_s = tau_s
        self.max_offset_deg = max_offset_deg
        self.max_residual_px = max_residual_px
        self.grid = grid
        self.offset = np.zeros(3)                 # current yaw, pitch, roll offsets (deg)
        self._prev: Optional[FrameGeometry] = None
        self._prev_t: Optional[float] = None
        self.n_refined = 0
        self.n_rejected = 0
        self.last_residual_px: Optional[float] = None

    def reset(self) -> None:
        self.offset[:] = 0.0
        self._prev = None
        self._prev_t = None

    def _grid(self, g: FrameGeometry) -> np.ndarray:
        w, h = g.img_size
        clip = g.clip_row_px()
        if clip is None:
            return np.empty((0, 2))
        y0 = clip + 0.05 * (h - clip)
        ys = np.linspace(y0, h * 0.97, self.grid)
        xs = np.linspace(w * 0.03, w * 0.97, self.grid)
        return np.array([[x, y] for y in ys for x in xs])

    def refine(self, geom: FrameGeometry, H_meas: Optional[np.ndarray], t_ms: float) -> FrameGeometry:
        """geom: telemetry geometry of the current frame, at the resolution H_meas
        was measured in. H_meas maps previous-frame pixels to current-frame pixels
        (None if not measured). Returns the refined geometry of the current frame."""
        decay = 1.0
        if self._prev_t is not None and self.tau_s > 0:
            decay = math.exp(-max(0.0, t_ms - self._prev_t) / 1000.0 / self.tau_s)
        d = self.offset.copy()
        if self._prev is not None and H_meas is not None:
            pts = self._grid(self._prev)
            if len(pts) >= 8:
                target = apply_h(H_meas, pts)

                def predict(dd):
                    return apply_h(relative_homography(self._prev, with_offsets(geom, dd)), pts)

                for _ in range(3):                                  # Gauss-Newton, 3 unknowns
                    f = predict(d)
                    r = (f - target).ravel()
                    ok = np.isfinite(r)
                    if ok.sum() < 16:
                        break
                    J = np.empty((len(r), 3))
                    for k in range(3):
                        e = np.zeros(3); e[k] = 0.002
                        J[:, k] = ((predict(d + e) - f).ravel()) / 0.002
                    J, rr = J[ok], r[ok]
                    step = np.linalg.lstsq(J, -rr, rcond=None)[0]
                    d = d + step
                    if np.abs(step).max() < 1e-5:
                        break
                res = predict(d) - target
                rms = float(np.sqrt(np.nanmean((res ** 2).sum(1))))
                if np.abs(d).max() <= self.max_offset_deg and rms <= self.max_residual_px:
                    self.offset = d * decay          # leak towards the telemetry after the image solve
                    self.n_refined += 1
                    self.last_residual_px = rms
                else:
                    self.n_rejected += 1
                    self.offset = self.offset * decay
        else:
            self.offset = self.offset * decay
        refined = with_offsets(geom, self.offset)
        self._prev, self._prev_t = refined, t_ms
        return refined
