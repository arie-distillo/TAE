"""Smoke test with a stand-in model: checks tiling, parsing, NMS, scoring and report writing.
Does not exercise the real Mirage engine.   pytest tools/mirage_poc/test_mirage_poc.py"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mirage_poc as mp


class FakeMirage:
    """Finds bright-red blobs and reports them as 'red car' in 0-1000 units."""
    misname = False

    def describe(self, rgb, **opts):
        if "form" in opts:
            n = len(self._boxes(rgb))
            out = {}
            for k, spec in opts["form"].items():
                if k.endswith("_present"):
                    out[k] = "yes" if n else "no"
                elif k.endswith("_count"):
                    out[k] = n
                else:
                    v = "car" if n else "other"
                    out[k] = {"value": v, "probabilities": {v: 0.9, "-": 0.1}}
            return {"form": out}
        h, w = rgb.shape[:2]
        name = "cylindrical object" if self.misname else "red car"
        return {"objects": [{"id": i, "name": name, "score": 0.9,
                             "bbox": [1000 * x1 / w, 1000 * y1 / h, 1000 * x2 / w, 1000 * y2 / h]}
                            for i, (x1, y1, x2, y2) in enumerate(self._boxes(rgb))]}

    def extract(self, rgb, form, **opts):
        return self.describe(rgb, form=form, **opts)

    @staticmethod
    def _boxes(rgb):
        mask = ((rgb[..., 0] > 200) & (rgb[..., 1] < 60) & (rgb[..., 2] < 60)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(mask)
        return [(x, y, x + w, y + h) for x, y, w, h, a in st[1:n] if a > 50]


CARS = [(100, 100, 190, 150), (600, 330, 700, 380), (1500, 800, 1590, 850)]   # middle one spans tiles


def _frames(tmp):
    d = tmp / "frames"; d.mkdir()
    for i in range(2):
        img = np.full((1080, 1920, 3), 90, np.uint8)
        for x1, y1, x2, y2 in CARS:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), -1)             # BGR red
        cv2.imwrite(str(d / f"f{i}.png"), img)
    return d


def test_run_and_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "load_model", lambda *a, **k: FakeMirage())
    frames = _frames(tmp_path)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({f"f{i}.png": [{"label": "car", "bbox": list(b)} for b in CARS]
                                  for i in range(2)}))
    out = tmp_path / "out"
    mp.main(["run", "--frames-dir", str(frames), "--out", str(out), "--classes", "car:vehicle",
             "--tile-sizes", "640,320", "--labels", str(labels)])

    dets = json.loads((out / "detections.json").read_text())
    for ts in (640, 320):
        sub = [d for d in dets if d["tile_size"] == ts]
        assert len(sub) == 6, (ts, len(sub))                 # 3 cars x 2 frames, duplicates removed
        assert all(d["confirmed"] and d["named"] and d["class"] == "car" for d in sub)
        res = mp.score(sub, mp.load_labels(labels, {"car": ["car"]}), {"car": ["car"]}, 0.5, "name + verify")
        assert res["car"]["recall"] == 1.0 and res["car"]["fp"] == 0
    report = (out / "report.md").read_text()
    assert "Against hand labels" in report and "100%" in report
    assert (out / "overlays" / "320" / "f0.png").exists()

    mp.main(["eval", "--out", str(out), "--labels", str(labels), "--iou", "0.3"])


def test_parsing_variants():
    r = {"objects": [{"label": "Cars", "confidence": 0.5, "boxes": [[0, 0, 500, 500], [500, 500, 1000, 1000]]},
                     {"name": "tree", "bbox": {"x1": 10, "y1": 20, "x2": 30, "y2": 40}},
                     {"name": "bad", "bbox": [5, 5, 5, 5]}]}
    objs = mp.parse_objects(r)
    assert [o["name"] for o in objs] == ["Cars", "Cars", "tree"]
    assert objs[1]["box"] == [0.5, 0.5, 1.0, 1.0]
    assert mp.parse_objects({"objects": [{"name": "a", "bbox": [100, 0, 300, 400]}]}, "xywh")[0]["box"] == [0.1, 0.0, 0.4, 0.4]
    cl = mp.parse_classes("car:vehicle|pickup truck, person")
    assert mp.match_class("white Cars", cl) == "car" and mp.match_class("a pickup truck", cl) == "car"
    assert mp.match_class("carpet", cl) is None and mp.match_class("person", cl) == "person"
    assert mp.form_value({"form": {"x": {"value": "yes", "probabilities": {}}}}, "x") == "yes"


def test_tae_baseline_loader(tmp_path):
    p = tmp_path / "detections.json"
    p.write_text(json.dumps({"abc": {"label": "car", "trajectory": [
        {"source": "f0.png", "tile_x": 576, "tile_y": 0, "tile_w": 640, "tile_h": 640, "bbox": [10, 20, 60, 70]}]}}))
    ref = mp.load_tae_detections(p, {"car": ["car"]})
    assert ref == {"f0.png": [{"class": "car", "bbox": [586, 20, 636, 70]}]}


def test_verify_rescues_misnamed(tmp_path, monkeypatch):
    fake = FakeMirage(); fake.misname = True
    monkeypatch.setattr(mp, "load_model", lambda *a, **k: fake)
    out = tmp_path / "out"
    mp.main(["run", "--frames-dir", str(_frames(tmp_path)), "--out", str(out), "--classes", "car",
             "--tile-sizes", "640"])
    dets = json.loads((out / "detections.json").read_text())
    assert len(dets) == 6 and all(d["confirmed"] and not d["named"] and d["p"] == 0.9 for d in dets)
    assert "| 640 | cylindrical object | car |" in (out / "report.md").read_text()
    out2 = tmp_path / "out2"
    mp.main(["run", "--frames-dir", str(tmp_path / "frames"), "--out", str(out2), "--classes", "car",
             "--tile-sizes", "640", "--verify", "matched"])
    assert json.loads((out2 / "detections.json").read_text()) == []
