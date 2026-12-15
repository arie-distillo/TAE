"""Local OD pipeline (docs/od-pipeline-design.md): geolocation, detector inputs,
detector-paced worker, per-track VLM queue, slim intent.  No model downloads:
the detector and the VLM are stubbed."""
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.spatial import SpatialEngine                     # noqa: E402
from core.geo import haversine_m                           # noqa: E402
from ai import detection_pipeline as dp                    # noqa: E402

W, H = 3840, 2160
LAT, LON = 32.04, 34.84


def _row(fp: dict, x, y, w, h, parent="/x/f1.jpg") -> dict:
    r = {"parent_path": parent, "image_path": "t.jpg", "tile_x": x, "tile_y": y,
         "tile_w": w, "tile_h": h, "lat": LAT, "lon": LON, "alt_m": 85.0, "gimbal_yaw": 0.0,
         "gsd_cm_px": 2.0}
    for k in ("nw", "ne", "se", "sw"):
        r[f"fp_{k}_lat"], r[f"fp_{k}_lon"] = fp[k]
    return r


def _geom(pitch, yaw=30.0):
    s = SpatialEngine()
    tel = {"lat": LAT, "lon": LON, "z": 85.0, "gimbal_yaw": yaw, "gimbal_pitch": pitch, "gimbal_roll": 0.0}
    return s, s.frame_geometry(tel, W, H)


# ── geolocation ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pitch", [-90.0, -60.0, -40.0])
def test_homography_matches_drongo_projection(pitch):
    s, g = _geom(pitch)
    rec = _row(s.tile_footprint_geom(g, 0, 0, W, H, (LAT, LON)), 0, 0, W, H)
    for u, v in [(1920, 1080), (300, 200), (3600, 2000), (1920, 150)]:
        truth = g.pixel_to_lat_lon([[u, v]])[0]
        got = dp.pixel_to_geo(rec, u, v)
        assert haversine_m(truth[0], truth[1], *got) < 0.05


def test_bilinear_would_be_off_for_oblique_frames():
    """Why the homography: at -40 deg bilinear interpolation over a whole frame is tens of m off."""
    s, g = _geom(-40.0)
    fp = s.tile_footprint_geom(g, 0, 0, W, H, (LAT, LON))
    truth = g.pixel_to_lat_lon([[1920, 540]])[0]
    bil = dp._bilinear(fp["nw"], fp["ne"], fp["sw"], fp["se"], 0.5, 0.25)
    assert haversine_m(truth[0], truth[1], *bil) > 10.0


def test_collapsed_footprint_falls_back_to_bilinear():
    rec = _row({k: (LAT, LON) for k in ("nw", "ne", "se", "sw")}, 0, 0, 640, 640)
    assert dp.footprint_homography(rec) is None
    assert dp.pixel_to_geo(rec, 10, 10) == pytest.approx((LAT, LON))


# ── detector inputs ───────────────────────────────────────────────────────────

def _tile_rows(s, g, parent="/x/f1.jpg"):
    rows = []
    stride = 640 - 64
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            w, h = min(640, W - x), min(640, H - y)
            rows.append(_row(s.tile_footprint_geom(g, x, y, w, h, (LAT, LON)), x, y, w, h, parent))
    return rows


def test_frame_mode_merges_old_tile_rows_into_one_frame():
    s, g = _geom(-60.0)
    rows = _tile_rows(s, g)
    out = dp.detection_inputs(rows, "frame")
    assert len(out) == 1
    f = out[0]
    assert (f["tile_x"], f["tile_y"], f["tile_w"], f["tile_h"]) == (0, 0, W, H)
    whole = s.tile_footprint_geom(g, 0, 0, W, H, (LAT, LON))
    for k in ("nw", "ne", "se", "sw"):
        assert haversine_m(f[f"fp_{k}_lat"], f[f"fp_{k}_lon"], *whole[k]) < 0.01


def test_tiles_mode_splits_a_frame_row_with_consistent_footprints():
    s, g = _geom(-60.0)
    frame = _row(s.tile_footprint_geom(g, 0, 0, W, H, (LAT, LON)), 0, 0, W, H)
    tiles = dp.detection_inputs([frame], "tiles")
    assert len(tiles) == len(_tile_rows(s, g))
    t = tiles[5]
    truth = s.tile_footprint_geom(g, t["tile_x"], t["tile_y"], t["tile_w"], t["tile_h"], (LAT, LON))
    for k in ("nw", "ne", "se", "sw"):
        assert haversine_m(t[f"fp_{k}_lat"], t[f"fp_{k}_lon"], *truth[k]) < 0.05


def test_frame_mode_box_in_horizon_frame_is_placed_through_its_tile():
    """A frame that reaches the horizon is indexed as tiles; frame-mode boxes use the tile."""
    s, g = _geom(-20.0)
    rows = _tile_rows(s, g)
    frame = dp.detection_inputs(rows, "frame")[0]
    assert frame.get("_geo_tiles")
    det = dp.Detection(det_id="d", parent_path=frame["parent_path"], tile_x=0, tile_y=0,
                       tile_w=W, tile_h=H, bbox_tile=[1900, 1800, 1940, 1840],
                       bbox_frame=[1900, 1800, 1940, 1840], label="car", confidence=0.5,
                       geo_tiles=frame["_geo_tiles"],
                       **{k: frame[k] for k in dp._FP_KEYS})
    got = dp.geolocate_detection(det)
    truth = g.pixel_to_lat_lon([[1920, 1820]])[0]
    assert haversine_m(truth[0], truth[1], *got) < 0.5


def test_local_detector_stage_builds_frame_detections(tmp_path, monkeypatch):
    img = np.zeros((H // 4, W // 4, 3), np.uint8)
    p = tmp_path / "f.jpg"; cv2.imwrite(str(p), img)

    class Stub:
        name, last_ms = "stub", 1.0
        def detect(self, im, classes, threshold):
            assert im.shape[:2] == img.shape[:2] and classes == ["car"]
            return [{"bbox": [10, 20, 40, 50], "score": 0.7, "label": "car"}]

    import ai.detectors as d
    monkeypatch.setattr(d, "get_detector", lambda: Stub())
    rec = {"parent_path": str(p), "tile_x": 0, "tile_y": 0, "tile_w": W // 4, "tile_h": H // 4,
           **{k: 0.0 for k in dp._FP_KEYS}}
    out = dp.run_local_detector_stage([rec], ["car"], 0.25)
    assert len(out) == 1 and out[0].bbox_frame == [10, 20, 40, 50] and out[0].label == "car"


def test_box_nms_keeps_top_class_per_box():
    from ai.detectors import box_nms
    boxes = np.float32([[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]])
    scores = np.float32([0.4, 0.7, 0.3])
    assert box_nms(boxes, scores, 0.5) == [1, 2]


# ── detector-paced worker ─────────────────────────────────────────────────────

def test_latest_frame_worker_one_slot_mode_skips_stale_frames():
    from core.od_worker import LatestFrameWorker
    w = LatestFrameWorker("t", max_backlog_s=0)
    gate, done = threading.Event(), []

    def job(k):
        def f():
            if k == "f0":
                gate.wait(2)
            done.append(k)
        return f

    w.submit("f0", job("f0"))
    time.sleep(0.05)
    for k in ("f1", "f2", "f3"):
        w.submit(k, job(k))
    gate.set()
    assert w.wait_idle(3)
    assert done == ["f0", "f3"] and w.skipped == 2


# ── per-track VLM ─────────────────────────────────────────────────────────────

class _StubVLM:
    def __init__(self, answers):
        self.answers, self.calls = answers, []
    def load(self): pass
    def p_yes(self, crop, q):
        self.calls.append(q)
        for k, v in self.answers.items():
            if k in q:
                return v
        return 0.9
    def describe(self, crop, prompt=None, max_new_tokens=40):
        return "a red car"


class _T:
    def __init__(self, tid, parent, n=1):
        d = dp.Detection(det_id=tid, parent_path=parent, tile_x=0, tile_y=0, tile_w=100, tile_h=100,
                         bbox_tile=[10, 10, 30, 30], bbox_frame=[10, 10, 30, 30], label="car",
                         confidence=0.6)
        self.track_id, self.detections, self.best = tid, [d] * n, d


def test_track_vlm_checks_each_track_once_and_rejects_attribute_mismatch(tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "OD_VERIFY", "track")
    monkeypatch.setattr(settings, "TRACK_VLM_BACKEND", "local")
    from ai.track_vlm import TrackVLMWorker
    p = tmp_path / "f.jpg"; cv2.imwrite(str(p), np.full((100, 100, 3), 128, np.uint8))
    stub = _StubVLM({"red?": 0.1})
    results = {}
    w = TrackVLMWorker(state={}, backend=stub, on_result=lambda k, r: results.__setitem__(k, r))

    class P:  # params
        object_classes, attributes = ["car"], ["red"]

    assert w.submit_tracks([_T("a", str(p)), _T("b", str(p))], P) == 2
    assert w.submit_tracks([_T("a", str(p))], P) == 0             # already queued / checked
    t_end = time.time() + 5
    while len(results) < 2 and time.time() < t_end:
        time.sleep(0.02)
    assert results["a"]["status"] == "rejected" and "attribute" in results["a"]["reason"]
    assert results["a"]["attributes"] == {"red": 0.1}
    assert any("Target: car" in q for q in stub.calls)


def test_track_vlm_click_jumps_the_queue(tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "OD_VERIFY", "track")
    monkeypatch.setattr(settings, "TRACK_VLM_BACKEND", "local")
    from ai.track_vlm import TrackVLMWorker
    p = tmp_path / "f.jpg"; cv2.imwrite(str(p), np.full((100, 100, 3), 128, np.uint8))
    busy = threading.Event(); busy.set()                       # detector busy: track jobs wait
    w = TrackVLMWorker(state={}, backend=_StubVLM({}), is_busy=busy.is_set)

    class P:
        object_classes, attributes = ["car"], []

    w.submit_tracks([_T("a", str(p))], P)
    res = w.describe("d1", str(p), [10, 10, 30, 30], timeout_s=5)
    assert res["text"] == "a red car"
    assert w.state["a"]["status"] == "queued"                  # still waiting for the detector
    busy.clear()
    t_end = time.time() + 5
    while w.state["a"]["status"] == "queued" and time.time() < t_end:
        time.sleep(0.02)
    assert w.state["a"]["status"] == "confirmed"


def test_crop_box_is_square_and_inside_the_frame():
    from ai.track_vlm import crop_box
    f = np.zeros((200, 300, 3), np.uint8)
    c = crop_box(f, [280, 180, 300, 200], pad=0.2)
    assert c.shape[0] == c.shape[1] == 28
    c = crop_box(f, [0, 0, 4, 4], pad=0.2)
    assert c.shape[:2] == (16, 16)


# ── slim intent ───────────────────────────────────────────────────────────────

def test_slim_intent_to_params():
    from ai.intent import SlimIntent, slim_to_classified
    q = slim_to_classified(SlimIntent(intent="object_detection", object_classes=["Storage_tank", "car", "car"],
                                      canonical_label="Vehicle", attributes=["Red", "large"]), "x")
    p = q.params
    assert p.object_classes == ["storage tank", "car"] and p.canonical_label == "vehicle"
    assert p.attributes == ["red", "large"] and p.colour_hint == "red" and p.size_qualifier == "large"
    a = slim_to_classified(SlimIntent(intent="anomaly_detection", scene_context="olive grove"), "x").params
    assert a.intent == "anomaly_detection" and a.clip_query == "olive grove"


def test_keyword_fallback_splits_nouns_and_attributes():
    from ai.intent import IntentClassifier
    c = IntentClassifier(api_key=None, provider="none")
    p = c.classify("Find all red cars").params
    assert p.object_classes == ["car"] and p.attributes == ["red"]
    assert c.cached("Find all red cars") is None                # fallback results are not cached


# ── tracker gap ───────────────────────────────────────────────────────────────

def _det_at(name, lat, lon):
    d = dp.Detection(det_id=name, parent_path=f"/x/{name}.jpg", tile_x=0, tile_y=0, tile_w=100,
                     tile_h=100, bbox_tile=[10, 10, 30, 30], bbox_frame=[10, 10, 30, 30],
                     label="car", confidence=0.6)
    d.lat, d.lon = lat, lon
    return d


def test_tracker_does_not_link_different_cars_across_a_long_gap(monkeypatch):
    from core.app_state import _state
    monkeypatch.setitem(_state, "frame_timestamps", {"a.jpg": 0.0, "b.jpg": 69_000.0, "c.jpg": 72_000.0})
    # 80 m apart after 69 s: within the cold gate (30 m/s) but not the same car
    far = dp.track_stage([_det_at("a", 42.2128, -71.3383), _det_at("b", 42.2128, -71.33733)])
    assert len(far) == 2
    # the same place after 69 s: a parked car seen again
    same = dp.track_stage([_det_at("a", 42.2128, -71.3383), _det_at("b", 42.21280002, -71.3383)])
    assert len(same) == 1
    # 3 s apart: motion is still extrapolated (a car moving 20 m/s)
    fast = dp.track_stage([_det_at("b", 42.2128, -71.3383), _det_at("c", 42.2128, -71.33757)])
    assert len(fast) == 1


def test_stale_track_is_matched_where_it_was_seen_not_where_it_would_be(monkeypatch):
    """i5 run: a moving car's track, unseen for 39 s, was extrapolated onto a parked
    car and took its detection from the parked car's own track."""
    from core.app_state import _state
    monkeypatch.setitem(_state, "frame_timestamps",
                        {"m1.jpg": 30_000.0, "m2.jpg": 33_000.0, "p1.jpg": 66_000.0, "p2.jpg": 72_000.0})
    lon_per_m = 1 / (111_320 * math.cos(math.radians(42.2128)))
    # moving east at 2 m/s: 33 s -> 72 s extrapolates 78 m east
    m1 = _det_at("m1", 42.2128, -71.3374)
    m2 = _det_at("m2", 42.2128, -71.3374 + 6 * lon_per_m)
    parked_lon = -71.3374 + (6 + 78) * lon_per_m
    p1 = _det_at("p1", 42.2128, parked_lon + 2.5 * lon_per_m)   # parked car, seen at 66 s
    p2 = _det_at("p2", 42.2128, parked_lon)                      # the same car at 72 s
    tracks = dp.track_stage([m1, m2, p1, p2])
    by_first = {t.detections[0].det_id: [d.det_id for d in t.detections] for t in tracks}
    assert by_first["p1"] == ["p1", "p2"] and by_first["m1"] == ["m1", "m2"]


def _car_frame(path, cars):
    """A grey road frame with flat-coloured cars: cars = [(bbox, bgr), ...]."""
    img = np.full((200, 400, 3), 140, np.uint8)
    for (x1, y1, x2, y2), bgr in cars:
        img[y1:y2, x1:x2] = bgr
    cv2.imwrite(str(path), img)


def _car_det(name, path, bbox, lat, lon):
    d = dp.Detection(det_id=name, parent_path=str(path), tile_x=0, tile_y=0, tile_w=400,
                     tile_h=200, bbox_tile=list(bbox), bbox_frame=list(bbox),
                     label="car", confidence=0.6)
    d.lat, d.lon = lat, lon
    return d


@pytest.mark.parametrize("assign,appearance,swapped", [
    ("greedy", False, True),     # the old tracker
    ("global", False, True),     # positions alone favour the swap here
    ("greedy", True,  False),
    ("global", True,  False),
])
def test_white_and_dark_cars_passing_are_not_swapped(tmp_path, monkeypatch,
                                                     assign, appearance, swapped):
    """cars mission, 66 s: a white SUV and a dark car close together; the white one
    was detected first and took the dark car's track.  Here: frame 1 has the dark
    car at 0 m and the white one at 20 m; 3 s later the white car is at 8 m and the
    dark one at 9 m.  By position alone the swap is the cheaper pairing."""
    from core.app_state import _state
    monkeypatch.setattr(dp.settings, "TRACK_ASSIGN", assign)
    monkeypatch.setattr(dp.settings, "TRACK_APPEARANCE", appearance)
    monkeypatch.setitem(_state, "frame_timestamps", {"f1.jpg": 0.0, "f2.jpg": 3000.0})
    DARK, WHITE = (35, 35, 35), (250, 250, 250)
    f1, f2 = tmp_path / "f1.jpg", tmp_path / "f2.jpg"
    _car_frame(f1, [((50, 80, 110, 120), DARK), ((250, 80, 310, 120), WHITE)])
    _car_frame(f2, [((130, 80, 190, 120), WHITE), ((200, 80, 260, 120), DARK)])
    lon_per_m = 1 / (111_320 * math.cos(math.radians(42.2128)))
    lon = lambda m: -71.3370 + m * lon_per_m                       # noqa: E731
    dets = [
        _car_det("dark1",  f1, (50, 80, 110, 120),  42.2128, lon(0)),
        _car_det("white1", f1, (250, 80, 310, 120), 42.2128, lon(20)),
        _car_det("white2", f2, (130, 80, 190, 120), 42.2128, lon(8)),   # listed first
        _car_det("dark2",  f2, (200, 80, 260, 120), 42.2128, lon(9)),
    ]
    tracks = {t.detections[0].det_id: [d.det_id for d in t.detections]
              for t in dp.track_stage(dets)}
    if swapped:
        assert tracks == {"dark1": ["dark1", "white2"], "white1": ["white1", "dark2"]}
    else:
        assert tracks == {"dark1": ["dark1", "dark2"], "white1": ["white1", "white2"]}


def test_colour_signature_separates_white_from_dark_but_not_dark_from_dark(tmp_path):
    p = tmp_path / "f.jpg"
    _car_frame(p, [((10, 10, 70, 50), (30, 30, 30)), ((100, 10, 160, 50), (70, 70, 70)),
                   ((200, 10, 260, 50), (245, 245, 245))])
    dark1 = dp._colour_hist(_car_det("a", p, (10, 10, 70, 50), 0, 0))
    dark2 = dp._colour_hist(_car_det("b", p, (100, 10, 160, 50), 0, 0))
    white = dp._colour_hist(_car_det("c", p, (200, 10, 260, 50), 0, 0))
    limit = dp.settings.TRACK_COLOUR_MAX
    assert dp._colour_dist(dark1, dark2) < limit < dp._colour_dist(dark1, white)
    # no frame image: no signature, the tracker falls back to position only
    assert dp._colour_hist(_car_det("d", tmp_path / "gone.jpg", (10, 10, 70, 50), 0, 0)) is None


def test_track_vlm_waits_while_deferred_but_clicks_run(tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "OD_VERIFY", "track")
    monkeypatch.setattr(settings, "TRACK_VLM_BACKEND", "local")
    from ai.track_vlm import TrackVLMWorker
    p = tmp_path / "f.jpg"; cv2.imwrite(str(p), np.full((100, 100, 3), 128, np.uint8))
    live = threading.Event(); live.set()
    w = TrackVLMWorker(state={}, backend=_StubVLM({}), is_deferred=live.is_set)

    class P:
        object_classes, attributes = ["car"], []

    w.submit_tracks([_T("a", str(p))], P)
    assert w.describe("d1", str(p), [10, 10, 30, 30], timeout_s=5)["text"] == "a red car"
    time.sleep(0.5)
    assert w.state["a"]["status"] == "queued"          # still deferred: the stream is live
    live.clear()                                        # source ended
    t_end = time.time() + 5
    while w.state["a"]["status"] == "queued" and time.time() < t_end:
        time.sleep(0.05)
    assert w.state["a"]["status"] == "confirmed"


def test_frame_index_lookups_do_not_reread_the_table(tmp_path, monkeypatch):
    from core.database import TacticalDatabase
    db = TacticalDatabase(str(tmp_path)); db.initialize_table(8)
    def row(i):
        return {"vector": np.zeros(8, np.float32), "image_path": "x", "parent_path": f"/f/{i}.jpg",
                "tile_x": 0, "tile_y": 0, "tile_w": 100, "tile_h": 100, "lat": 1.0, "lon": 2.0,
                "alt_m": 30.0, "gimbal_yaw": 0.0, "gsd_cm_px": 1.0,
                **{f"fp_{c}_{a}": 0.0 for c in ("nw", "ne", "se", "sw") for a in ("lat", "lon")}}
    db.add_observations_batch([row(0)])
    assert db.is_indexed("/f/0.jpg")                         # first lookup loads the table once
    reads = []
    monkeypatch.setattr(db.table, "to_pandas", lambda *a, **k: reads.append(1))
    db.add_observations_batch([row(1)])
    assert db.is_indexed("/f/1.jpg") and db.get_tiles_for_frame("/f/1.jpg")[0]["tile_w"] == 100
    assert "vector" not in db.get_tiles_for_frame("/f/0.jpg")[0]
    assert reads == []
    fresh = TacticalDatabase(str(tmp_path)); fresh.initialize_table(8)
    assert fresh.indexed_parents() == {"/f/0.jpg", "/f/1.jpg"}


def test_vlm_dtype_resolution(monkeypatch):
    from ai import track_vlm as tv
    monkeypatch.setattr(tv, "cpu_has_fast_bf16", lambda: False)
    assert tv.resolve_vlm_dtype("auto") == "float32"
    assert tv.resolve_vlm_dtype("float32") == "float32"
    monkeypatch.setattr(tv, "cpu_has_fast_bf16", lambda: True)
    assert tv.resolve_vlm_dtype("auto") == "bfloat16"
    with pytest.raises(ValueError):
        tv.resolve_vlm_dtype("int8")


def _gated_jobs(first="f0"):
    gate, done = threading.Event(), []

    def job(k):
        def f():
            if k == first:
                gate.wait(2)
            done.append(k)
        return f
    return gate, done, job


def test_frame_worker_keeps_a_burst_in_order_within_budget():
    """A segment's burst of frames is processed in full, in order, when the
    backlog fits the budget (the case that dropped 7 of 25 frames on Railway)."""
    from core.od_worker import LatestFrameWorker
    w = LatestFrameWorker("t", max_backlog_s=10.0)
    w.avg_s = 0.8                                   # measured detector time
    gate, done, job = _gated_jobs()
    w.submit("f0", job("f0"))
    time.sleep(0.05)
    for k in ("f1", "f2", "f3"):
        w.submit(k, job(k))
    gate.set()
    assert w.wait_idle(3)
    assert done == ["f0", "f1", "f2", "f3"] and w.skipped == 0


def test_frame_worker_drops_oldest_beyond_budget():
    """3 waiting frames x 2 s > 5 s budget: the oldest waiting frame goes."""
    from core.od_worker import LatestFrameWorker
    w = LatestFrameWorker("t", max_backlog_s=5.0)
    w.avg_s = 2.0
    gate, done, job = _gated_jobs()
    w.submit("f0", job("f0"))
    time.sleep(0.05)
    for k in ("f1", "f2", "f3"):
        w.submit(k, job(k))
    gate.set()
    assert w.wait_idle(3)
    assert done == ["f0", "f2", "f3"] and w.skipped == 1


def test_frame_worker_learns_its_speed():
    from core.od_worker import LatestFrameWorker
    w = LatestFrameWorker("t", max_backlog_s=10.0)
    w.submit("a", lambda: time.sleep(0.05))
    assert w.wait_idle(2)
    assert 0.04 < w.avg_s < 0.5


def test_frame_worker_keeps_first_burst_before_any_timing():
    from core.od_worker import LatestFrameWorker
    w = LatestFrameWorker("t", max_backlog_s=10.0)       # avg_s == 0: nothing timed yet
    gate, done, job = _gated_jobs()
    keys = [f"f{i}" for i in range(9)]
    w.submit(keys[0], job(keys[0]))
    time.sleep(0.05)
    for k in keys[1:]:
        w.submit(k, job(k))
    gate.set()
    assert w.wait_idle(3)
    assert done == keys and w.skipped == 0
