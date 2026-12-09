"""motion_geo.classify: static tall objects vs movers, on exact drongo geometry with pixel noise."""
import sys, types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drongo import CameraModel, FrameGeometry, LocalFrame, PoseSample, PoseSigma  # noqa: E402

from core import motion_geo  # noqa: E402

FR = LocalFrame(32.04, 34.84)
CAM = CameraModel.preset("equiv_24mm")
W, H, FPS = 3840, 2160, 30.0
CFG = types.SimpleNamespace(TERRAIN="urban", WF_CLEARANCE_M=10.0, WF_P=0.99, MIN_TARGET_SPEED_MS=1.0)


def flight(n, v=14.0):
    out = []
    for i in range(n):
        lat, lon = FR.to_wgs84([[0.0, v * i / FPS]])[0]
        out.append(FrameGeometry.from_pose(PoseSample(int(i * 1000 / FPS), float(lat), float(lon), 85.0, 0.0, -15.0),
                                           CAM, W, H, FR))
    return out


def track_for(geoms, pos_fn, rng, px=2.0):
    t = types.SimpleNamespace(obs=[], wf_status="pending", wf_locked=False, suppressed=False, suppressed_by="",
                              hit_count=0, miss_count=0, wf_chi2=-1, wf_variance_m=-1, wf_best_h_m=-1, confidence=0)
    for i, g in enumerate(geoms):
        e, n, z = pos_fn(i)
        uv = g.en_to_pixel([[e, n]], h_m=z)[0] + rng.normal(0, px, 2)
        o = motion_geo.observe(g, uv, px, PoseSigma(pos_m=0.1, yaw_deg=0.01, pitch_deg=0.01))
        t.obs.append(o); t.hit_count += 1
    return t


def test_crane_top_is_world_fixed_bird_is_clear():
    rng = np.random.default_rng(0)
    g = flight(240)                                     # 8 s: long enough to rule out a 1 m/s mover at 250 m
    crane = track_for(g, lambda i: (20.0, 250.0, 45.0), rng)
    motion_geo.classify(crane, CFG)
    assert crane.wf_status == "world_fixed" and abs(crane.wf_best_h_m - 45) < 5
    bird = track_for(g, lambda i: (-10.0 + 3.0 * i / FPS, 220.0, 30.0), rng)
    motion_geo.classify(bird, CFG)
    assert bird.wf_status == "clear" and bird.wf_locked


def test_static_needs_enough_time():
    rng = np.random.default_rng(1)
    g = flight(10)                                     # 0.3 s: a 1 m/s mover could not show yet
    t = track_for(g, lambda i: (0.0, 250.0, 0.0), rng)
    motion_geo.classify(t, CFG)
    assert t.wf_status == "pending"


def test_hovering_bird_stays_clear():
    rng = np.random.default_rng(2)
    g = flight(150)
    pos = lambda i: (-10.0 + 3.0 * min(i, 60) / FPS, 220.0, 30.0)      # flies 2 s, then hovers 3 s
    t = track_for(g[:60], pos, rng)
    motion_geo.classify(t, CFG)
    assert t.wf_status == "clear" and t.wf_locked
    more = track_for(g[60:], lambda i: pos(i + 60), rng)
    t.obs += more.obs
    motion_geo.classify(t, CFG)
    assert t.wf_status == "clear"
