"""
core/residual_motion.py - does the image content under a blob move like a static object?

Plane + parallax: after removing the ground's motion between two frames, a static
point at any height still moves, but only along the epipolar line through the
epipole (the image of the other camera position). Independent motion adds a
component across that line. For each blob we measure the content's residual motion
with pyramidal Lucas-Kanade and test the across-line component against its expected
error:

  sigma^2 = floor^2 + (fb / 2)^2 + (kappa * |residual|)^2

  floor  : the across-line spread of static ground in the same frame pair (measured)
  fb     : LK forward-backward error of this very measurement (measured)
  kappa  : LK error growing with displacement on repetitive structure (lattice)

The frame gap is chosen per blob: the largest gap (up to gap_max) for which a static
point at the track's height would show at most parallax_max_px of parallax, so LK
stays in its working range near the camera and gets a long baseline far away.

Only consecutive-frame image pairs within gap_max are kept; no long-term tracking of
the content is needed, so a blob that slides along a structure is still tested on
what is under it in each frame.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional

import cv2
import numpy as np
from drongo import FrameGeometry, apply_h, relative_homography

_LK_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)


class ResidualMotion:
    def __init__(self, gap_max: int = 4, parallax_max_px: float = 3.0, kappa: float = 0.1,
                 win: int = 15, levels: int = 3, floor_min_px: float = 0.05,
                 floor_every: int = 5) -> None:
        self.gap_max = gap_max
        self.parallax_max_px = parallax_max_px
        self.kappa = kappa
        self.win = (win, win)
        self.levels = levels
        self.floor_min_px = floor_min_px
        self._frames: deque = deque(maxlen=gap_max + 1)          # (gray uint8, FrameGeometry)
        self._floor: dict[int, tuple[int, float]] = {}   # gap -> (frame number, value)
        self.floor_every = max(1, int(floor_every))
        self._n = 0
        self._H: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._frames.clear(); self._floor.clear(); self._H.clear(); self._n = 0

    def push(self, gray: np.ndarray, geom: Optional[FrameGeometry]) -> None:
        """Add the current frame (detection resolution, with its refined geometry)."""
        if geom is None:
            self.reset()
            return
        self._frames.append((gray, geom))
        self._H.clear(); self._n += 1

    # ---- helpers
    def _pair(self, gap: int):
        g_prev = self._frames[-1 - gap]; g_cur = self._frames[-1]
        if gap not in self._H:
            self._H[gap] = relative_homography(g_prev[1], g_cur[1])          # prev -> cur, ground
        return g_prev, g_cur, self._H[gap]

    @staticmethod
    def _epipole(g0: FrameGeometry, g1: FrameGeometry) -> np.ndarray:
        x = g1.intrinsics.K @ (g1.R_world_from_cam.T @ (g0.camera_enu_m - g1.camera_enu_m))
        return x[:2] / x[2] if abs(x[2]) > 1e-12 else np.array([np.inf, np.inf])

    def _lk(self, prev, cur, x0: np.ndarray, guess: np.ndarray):
        p0 = x0.astype(np.float32).reshape(-1, 1, 2)
        g = guess.astype(np.float32).reshape(-1, 1, 2).copy()
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, g, winSize=self.win, maxLevel=self.levels,
                                             criteria=_LK_CRIT, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        b0, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, p0.copy(), winSize=self.win, maxLevel=self.levels,
                                              criteria=_LK_CRIT, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = (st.ravel() == 1) & (st2.ravel() == 1)
        fb = np.linalg.norm(b0.reshape(-1, 2) - x0.reshape(-1, 2), axis=1)
        return p1.reshape(-1, 2), fb, ok

    def _across(self, pts: np.ndarray, r: np.ndarray, epi: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(epi)):
            # camera did not move between the frames: no parallax at all, every residual is motion
            return np.linalg.norm(r, axis=1)
        e = pts - epi
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
        return r[:, 0] * e[:, 1] - r[:, 1] * e[:, 0]

    def floor(self, gap: int) -> float:
        """Robust across-line spread of static ground for this frame pair. It changes
        slowly (blur, texture, pose quality), so it is re-measured every floor_every
        frames: the grid LK is the residual test's largest cost at 4K."""
        if gap in self._floor and self._n - self._floor[gap][0] < self.floor_every:
            return self._floor[gap][1]
        (prev, g0), (cur, g1), H = self._pair(gap)
        h, w = cur.shape[:2]
        clip = g1.clip_row_px()
        top = int(math.ceil(clip or 0)) + 20
        ys, xs = np.mgrid[top:h - 20:max(20, (h - top) // 10), 20:w - 20:max(20, w // 16)]
        u = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
        val = self.floor_min_px
        if len(u) >= 10:
            x0 = apply_h(np.linalg.inv(H), u)
            u1, fb, ok = self._lk(prev, cur, x0, u)
            ok &= fb < 0.5
            if ok.sum() >= 10:
                a = self._across(u[ok], u1[ok] - u[ok], self._epipole(g0, g1))
                val = max(self.floor_min_px, 1.4826 * float(np.median(np.abs(a - np.median(a)))))
        self._floor[gap] = (self._n, val)
        return val

    def _gap_for(self, u: np.ndarray, h_hint_m: float) -> int:
        n = len(self._frames)
        g1 = self._frames[-1][1]
        X = g1.pixel_to_en(u.reshape(1, 2), h_hint_m)[0]
        if not np.all(np.isfinite(X)):
            return 1
        for gap in range(min(self.gap_max, n - 1), 0, -1):
            g0 = self._frames[-1 - gap][1]
            xp = g0.en_to_pixel(X[None], h_m=h_hint_m)
            p = u.reshape(1, 2) - apply_h(self._pair(gap)[2], xp)
            if np.all(np.isfinite(p)) and float(np.linalg.norm(p)) <= self.parallax_max_px:
                return gap
        return 1

    def measure_many(self, points: list[tuple[np.ndarray, float]]) -> list[Optional[tuple[float, float, float, int]]]:
        """Residual-motion test for blob centres (detection px) in the current frame, each with
        the height used to choose its frame gap. Returns per point (chi2, across_px, sigma_px, gap)
        or None if not measurable. One LK call per gap for all points."""
        out: list = [None] * len(points)
        if len(self._frames) < 2 or not points:
            return out
        groups: dict[int, list[int]] = {}
        for k, (u, h) in enumerate(points):
            groups.setdefault(self._gap_for(np.asarray(u, float), h), []).append(k)
        for gap, idx in groups.items():
            (prev, g0), (cur, g1), H = self._pair(gap)
            u = np.array([points[k][0] for k in idx], float).reshape(-1, 2)
            x0 = apply_h(np.linalg.inv(H), u)                  # where ground at u was in the earlier frame
            u1, fb, ok = self._lk(prev, cur, x0, u)
            r = u1 - u                                         # residual motion of the content
            across = self._across(u, r, self._epipole(g0, g1))
            fl = self.floor(gap)
            for j, k in enumerate(idx):
                if not ok[j] or not np.isfinite(across[j]):
                    continue
                sig = math.sqrt(fl ** 2 + (fb[j] / 2) ** 2 + (self.kappa * float(np.linalg.norm(r[j]))) ** 2)
                out[k] = (float(across[j]) ** 2 / sig ** 2, float(across[j]), sig, gap)
        return out

    def measure(self, u, h_hint_m: float):
        return self.measure_many([(np.asarray(u, float), h_hint_m)])[0]

def decide(track, cfg) -> None:
    """Per-track rule on the residual-motion samples (track.res_chi):
      - optional (RES_LOCK > 0): a window of the last RES_WINDOW samples with median chi2 above
        RES_LOCK locks the track as a mover. Off by default: on the city clip, crane parts near
        the camera have bursts of LK failures that tripped it while their overall median stays
        far below 1, so the lock kept them as movers;
      - otherwise a median chi2 over all samples at or below RES_STATIC makes a step-4
        mover static ("parallax"); it is re-tested as samples come in."""
    s = track.res_chi
    if len(s) < int(getattr(cfg, "RES_MIN_SAMPLES", 10)):
        return
    win = int(getattr(cfg, "RES_WINDOW", 15))
    lock = float(getattr(cfg, "RES_LOCK", 0.0))
    if lock > 0 and not track.res_locked and len(s) >= win and float(np.median(s[-win:])) > lock:
        track.res_locked = True
    static = (not track.res_locked) and float(np.median(s)) <= float(getattr(cfg, "RES_STATIC", 1.5))
    if static and track.wf_status in ("clear", "pending"):
        track.wf_status = "world_fixed"
        track.suppressed = True
        track.suppressed_by = "parallax"
    elif not static and track.suppressed_by == "parallax":
        track.wf_status = "clear"
        track.suppressed = False
        track.suppressed_by = ""
