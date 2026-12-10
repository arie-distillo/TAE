"""Detection helpers in motion_worker: blob merging, vegetation gate, gap difference,
and the camera sidecar in georef."""
import json, sys, types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core import motion_worker  # noqa: E402
from core.georef import camera_from_sidecar  # noqa: E402


def _blob(x, y, w, h):
    return {"cx": x + w / 2, "cy": y + h / 2, "bbox": (x, y, w, h), "area": float(w * h)}


def test_merge_blobs_joins_pieces_of_one_object():
    front, back, far = _blob(100, 100, 4, 20), _blob(108, 100, 4, 20), _blob(300, 100, 4, 4)
    out = motion_worker.merge_blobs([front, back, far], gap_px=5)
    assert len(out) == 2
    m = max(out, key=lambda b: b["area"])
    assert m["bbox"] == (100, 100, 12, 20) and m["area"] == 160


def _proc(**cfg):
    base = dict(PERSIST_FRAMES=16, VEGETATION_EXG=0.08, VEGETATION_MAX_FRAC=0.5,
                DIFF_GAP_MAX_S=0.5, DIFF_MIN_PX=3.0, MIN_TARGET_SPEED_MS=1.0, DIFF_DOUBLE=True,
                DIFF_OBJECT_M=4.0, DIFF_LARGE_OBJECT_PX=24.0, DIFF_THRESHOLD=25, DIFF_NOISE_K=4.0,
                RESIDUAL_TEST=False, ATTITUDE_REFINE=False)
    base.update(cfg)
    return motion_worker.MotionProcessor(types.SimpleNamespace(**base))


def test_vegetation_gate():
    img = np.full((100, 300, 3), 120, np.uint8)
    img[:, :200] = (40, 140, 50)                    # BGR: green foliage on the left two thirds
    img[20:30, 120:126] = (30, 200, 220)            # a yellow toy car on the grass (R ~ G: not green)
    mask = np.zeros((100, 300), np.uint8)
    mask[20:30, 20:30] = 255                        # leaves
    mask[20:30, 120:130] = 255                      # car (6 px) plus the grass it uncovered (4 px)
    mask[20:30, 250:260] = 255                      # something on the road
    p = _proc(VEGETATION_MAX_FRAC=0.8)
    kept = p._vegetation_gate([_blob(20, 20, 10, 10), _blob(120, 20, 10, 10), _blob(250, 20, 10, 10)], img, mask)
    assert [b["cx"] for b in kept] == [125.0, 255.0]


def test_gap_only_for_large_targets():
    p = _proc()
    assert p._diff_gap(0.12) == 11                  # 4 m car = 33 px: 3 px at 1 m/s needs 0.36 s
    assert p._diff_gap(0.3) == 1                    # car = 13 px: one frame (city)
    assert p._diff_gap(1.4) == 1                    # car = 3 px: one frame is enough
    assert p._diff_gap(0.0) == 1


def test_gap_difference_shows_slow_uniform_target():
    rng = np.random.default_rng(0)
    ground = cv2.GaussianBlur(rng.integers(0, 255, (300, 500), dtype=np.uint8), (0, 0), 3)
    p = _proc()
    H1 = np.array([[1, 0, -2.0], [0, 1, 0], [0, 0, 1]])  # camera pans: ground shifts 2 px/frame
    masks = {}
    for i in range(14):
        img = ground[:, 2 * i:2 * i + 400].copy() if 2 * i + 400 <= 500 else None
        x = 150 - 2 * i + 0.3 * i                         # car body: uniform, 0.3 px/frame against the ground
        img[120:160, int(x):int(x) + 60] = 30
        if i > 0:
            d = p._gap_difference(img, H1, 0.12, i * 33)
            if d is not None:
                masks[i] = p._threshold_diff(d)
        p._hist.append((img, H1 if i > 0 else None))
    k = max(masks)
    car = masks[k][120:160, 140:230]
    assert (car > 0).sum() > 60                          # edges several px wide, not a 1 px sliver


def test_camera_sidecar(tmp_path):
    (tmp_path / "clips").mkdir()
    video = tmp_path / "clips" / "a.mp4"
    (tmp_path / "a.camera.json").write_text(json.dumps({"sensor_w_mm": 27.3375, "focal_mm": 24.0}))
    cam = camera_from_sidecar(video)
    assert cam is not None and abs(cam.hfov_deg - 59.3) < 0.2
    assert camera_from_sidecar(tmp_path / "b.mp4") is None
