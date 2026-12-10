"""residual_motion: content under a blob that moves only along the epipolar line is static
(ground or a tall object); motion across it is a mover. Rendered synthetic frames on drongo geometry."""
import sys, types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drongo import CameraModel, FrameGeometry, LocalFrame, PoseSample  # noqa: E402

from core import residual_motion  # noqa: E402

FR = LocalFrame(32.04, 34.84)
CAM = CameraModel.preset("equiv_24mm")
W, H, FPS = 640, 360, 30.0
RNG = np.random.default_rng(0)
F = RNG.uniform(0.3, 1.5, (12, 2)) * RNG.choice([-1, 1], (12, 2))
P = RNG.uniform(0, 6.28, 12)


def tex(e, n, shift=0.0):
    v = sum(np.sin(F[k, 0] * e + F[k, 1] * n + P[k] + shift) for k in range(12))
    return 128 + 10 * v


def render(g, mover_en, mast_en, mast_h=40.0):
    uv = np.stack(np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5), -1).reshape(-1, 2)
    en = g.pixel_to_en(uv, 0.0)
    img = tex(en[:, 0], en[:, 1])
    top = g.pixel_to_en(uv, mast_h)                    # flat top of a mast, 12 m square: much smaller than the LK window and it mixes with the ground behind
    m = np.all(np.abs(top - mast_en) < 6.0, axis=1)
    img[m] = tex(top[m, 0], top[m, 1], 2.0) + 40
    d = np.all(np.abs(en - mover_en) < 2.5, axis=1)    # 5 m car with its own texture
    img[d] = tex(en[d, 0] - mover_en[0], en[d, 1] - mover_en[1], 1.0) - 40
    return np.clip(img, 0, 255).astype(np.uint8).reshape(H, W)


def test_static_ground_and_mast_vs_mover():
    rm = residual_motion.ResidualMotion(gap_max=4, parallax_max_px=3.0, kappa=0.1)
    chi = {"ground": [], "mast": [], "mover": []}
    mast_en = np.array([15.0, 140.0])
    for i in range(14):
        n_cam = 14.0 * i / FPS
        lat, lon = FR.to_wgs84([[0.0, n_cam]])[0]
        g = FrameGeometry.from_pose(PoseSample(int(i * 1000 / FPS), float(lat), float(lon), 85.0, 0.0, -40.0),
                                    CAM, W, H, FR)
        mover_en = np.array([-15.0 + 8.0 * i / FPS, 120.0])          # 8 m/s across the flight line
        rm.push(render(g, mover_en, mast_en), g)
        if i < 4:
            continue
        pts = [(g.en_to_pixel([[-30.0, 110.0]], h_m=0.0)[0], 0.0),
               (g.en_to_pixel([mast_en], h_m=40.0)[0], 40.0),
               (g.en_to_pixel([mover_en], h_m=0.0)[0], 0.0)]
        for key, m in zip(chi, rm.measure_many(pts)):
            if m is not None:
                chi[key].append(m[0])
    med = {k: float(np.median(v)) for k, v in chi.items()}
    assert all(len(v) >= 8 for v in chi.values()), chi
    assert med["ground"] < 1.5 and med["mast"] < 1.5, med
    assert med["mover"] > 6.0, med


def test_decide():
    cfg = types.SimpleNamespace(RES_MIN_SAMPLES=10, RES_STATIC=1.5, RES_LOCK=0.0, RES_WINDOW=15)
    t = types.SimpleNamespace(res_chi=[0.3] * 12, res_locked=False, wf_status="clear", suppressed=False, suppressed_by="")
    residual_motion.decide(t, cfg)
    assert t.wf_status == "world_fixed" and t.suppressed_by == "parallax"
    t.res_chi += [20.0] * 15                                         # it started to move: back to clear
    residual_motion.decide(t, cfg)
    assert t.wf_status == "clear" and not t.suppressed
