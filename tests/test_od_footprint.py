"""Object-detection tile footprints from drongo: nadir agrees with the old quad
(up to the field of view), oblique tiles land in front of the camera."""
import math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.spatial import SpatialEngine  # noqa: E402

W, H = 3840, 2160
LAT, LON = 32.04, 34.84


def _en(p):
    return ((p[1] - LON) * 111320 * math.cos(math.radians(LAT)), (p[0] - LAT) * 110540)


def test_nadir_tile_matches_quad_centre():
    s = SpatialEngine()
    tel = {"lat": LAT, "lon": LON, "z": 100.0, "gimbal_yaw": 0.0, "gimbal_pitch": -90.0, "gimbal_roll": 0.0}
    g = s.frame_geometry(tel, W, H)
    fp = s.tile_footprint_geom(g, W // 2 - 50, H // 2 - 50, 100, 100, (LAT, LON))
    cx = sum(_en(fp[k])[0] for k in ("nw", "ne", "se", "sw")) / 4
    cy = sum(_en(fp[k])[1] for k in ("nw", "ne", "se", "sw")) / 4
    assert abs(cx) < 0.5 and abs(cy) < 0.5
    # image top is north at yaw 0: nw is north-west of se
    nw, se = _en(fp["nw"]), _en(fp["se"])
    assert nw[0] < se[0] and nw[1] > se[1]


def test_oblique_tiles_in_front_and_above_horizon_pulled_in():
    s = SpatialEngine()
    tel = {"lat": LAT, "lon": LON, "z": 85.0, "gimbal_yaw": 0.0, "gimbal_pitch": -15.0, "gimbal_roll": 0.0}
    g = s.frame_geometry(tel, W, H)
    bottom = s.tile_footprint_geom(g, W // 2 - 50, H - 100, 100, 100, (LAT, LON))
    top = s.tile_footprint_geom(g, W // 2 - 50, 0, 100, 100, (LAT, LON))
    nb = _en(bottom["sw"])[1]
    nt = _en(top["nw"])[1]
    assert 85 / math.tan(math.radians(15 + 25)) * 0.8 < nb < 85 / math.tan(math.radians(15)) # in front, nearer than the centre
    assert nb < nt <= 3000.0 + 1                                                               # the sky tile is clamped to range
    assert bottom["gsd_cm_px"] > 0
