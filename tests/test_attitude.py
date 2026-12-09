"""AttitudeRefiner: telemetry angles in 0.1 deg steps, refined from the image motion."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drongo import CameraModel, FrameGeometry, LocalFrame, PoseSample, relative_homography  # noqa: E402

from core.attitude import AttitudeRefiner  # noqa: E402

FR = LocalFrame(32.04, 34.84)
CAM = CameraModel.preset("mavic3_wide")
W, H, FPS = 1920, 1080, 30.0


def truth_and_telemetry(n=240, seed=0):
    rng = np.random.default_rng(seed)
    truth, tel = [], []
    for i in range(n):
        t = i / FPS
        yaw = 17.8 + 0.12 * np.sin(2 * np.pi * t / 3.0)          # small yaw wander
        pitch = -9.0 - 9.0 * min(1.0, t / 8.0)                     # tilt down, like the city clip
        roll = 0.15 * np.sin(2 * np.pi * t / 2.0)                  # not recorded by the gimbal
        e, nn = 14 * t * np.sin(np.radians(17.8)), 14 * t * np.cos(np.radians(17.8))
        lat, lon = FR.to_wgs84([[e, nn]])[0]
        p = PoseSample(int(round(t * 1000)), float(lat), float(lon), 85.0, yaw, pitch, roll)
        truth.append(p)
        q = lambda a: round((a + rng.normal(0, 0.02)) / 0.1) * 0.1   # 0.1 deg storage
        tel.append(p.with_(gimbal_yaw_deg=q(yaw), gimbal_pitch_deg=q(pitch), gimbal_roll_deg=0.0))
    geo = lambda p: FrameGeometry.from_pose(p, CAM, W, H, FR)
    return [geo(p) for p in truth], [geo(p) for p in tel]


def angles(g):
    return np.array([g.pose.gimbal_yaw_deg, g.pose.gimbal_pitch_deg, g.pose.gimbal_roll_deg])


def test_refined_angles_follow_truth():
    truth, tel = truth_and_telemetry()
    ref = AttitudeRefiner(tau_s=5.0)
    out = []
    for i, g in enumerate(tel):
        H = None if i == 0 else relative_homography(truth[i - 1], truth[i])    # what KLT measures
        out.append(ref.refine(g, H, g.pose.t_ms))
    err_tel = np.array([angles(a) - angles(b) for a, b in zip(tel, truth)])[30:]
    err_ref = np.array([angles(a) - angles(b) for a, b in zip(out, truth)])[30:]
    err_tel[:, 0] = (err_tel[:, 0] + 180) % 360 - 180
    err_ref[:, 0] = (err_ref[:, 0] + 180) % 360 - 180
    # frame-to-frame changes: what makes static points look like movers
    jump_tel = np.abs(np.diff(err_tel, axis=0)).max()
    jump_ref = np.abs(np.diff(err_ref, axis=0)).max()
    assert jump_tel >= 0.05
    assert jump_ref < 0.005
    assert np.abs(err_ref).max() < 0.2                    # stays near the telemetry long-term
    assert ref.n_rejected == 0


def test_static_point_stays_put():
    """A fixed ground point, seen through refined geometries, projects to one place."""
    truth, tel = truth_and_telemetry(n=60)
    ref = AttitudeRefiner()
    gs = []
    for i, g in enumerate(tel):
        gs.append(ref.refine(g, None if i == 0 else relative_homography(truth[i - 1], truth[i]), g.pose.t_ms))
    P = truth[30].pixel_to_en([[W * 0.6, H * 0.7]])[0]
    uv = np.vstack([t.en_to_pixel([P]) for t in truth])
    spread_ref = np.ptp(np.vstack([g.pixel_to_en(u[None]) for g, u in zip(gs, uv)]), axis=0)
    spread_tel = np.ptp(np.vstack([g.pixel_to_en(u[None]) for g, u in zip(tel, uv)]), axis=0)
    assert np.linalg.norm(spread_tel) > 1.0
    assert np.linalg.norm(spread_ref) < 0.3


def test_bad_homography_rejected():
    truth, tel = truth_and_telemetry(n=3)
    ref = AttitudeRefiner()
    ref.refine(tel[0], None, 0)
    bad = np.array([[1, 0, 300.0], [0, 1, -200.0], [0, 0, 1]])               # 10+ deg of rotation
    ref.refine(tel[1], bad, 33)
    assert ref.n_rejected == 1 and np.allclose(ref.offset, 0)
