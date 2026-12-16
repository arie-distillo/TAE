"""Mission lifecycle pieces that do not need the app: the per-mission Source,
the motion worker's stop (must not write another mission's tracks), and the
map view saved with each mission's map."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core import sources                       # noqa: E402
from core.mission import MissionManager        # noqa: E402


# ── Source ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("s,url", [
    ("rtsp://192.168.1.1:554/live", True), ("rtmp://h/live", True), ("srt://h:9000", True),
    ("https://x/y.m3u8", True), ("udp://@:1234", True), ("file:/tmp/a.mp4", True),
    (r"C:\Users\arie\a.mp4", False), ("c:/videos/a.mp4", False), ("/data/input/a.mp4", False),
    ("", False),
])
def test_is_url(s, url):
    assert sources.is_url(s) is url


def test_strip_quotes():
    assert sources.strip_quotes('  "C:\\v\\city2.mp4" ') == "C:\\v\\city2.mp4"
    assert sources.strip_quotes("'rtsp://x'") == "rtsp://x"
    assert sources.strip_quotes('"') == '"'
    assert sources.strip_quotes("plain") == "plain"


def test_source_problem(tmp_path):
    video = tmp_path / "clip.mp4"; video.write_bytes(b"x")
    text = tmp_path / "notes.txt"; text.write_text("x")
    assert sources.source_problem("") is None
    assert sources.source_problem("rtsp://h/live") is None
    assert sources.source_problem(str(video)) is None
    assert "not found" in sources.source_problem(r"C:\Users\arie\clip.mp4")
    assert "Not a video" in sources.source_problem(str(text))
    assert sources.is_local_video(str(video)) and not sources.is_local_video("rtsp://h")


def test_sidecar_and_upload_names(tmp_path):
    video = tmp_path / "clip.mp4"; video.write_bytes(b"x")
    assert sources.sidecar_of(video) is None
    (tmp_path / "clip.SRT").write_text("1")
    assert sources.sidecar_of(video).name == "clip.SRT"
    assert sources.upload_name_problem("a.MP4") is None
    assert sources.upload_name_problem("a.srt") is None
    assert sources.upload_name_problem("a.jpg")
    assert sources.input_dir(tmp_path).name == "input"


def test_mission_source_persists_and_migrates(tmp_path):
    import sqlite3
    db = tmp_path / "missions.db"
    # a catalogue from before the source column
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE missions (id TEXT PRIMARY KEY, name TEXT NOT NULL,
        allowed_intents TEXT NOT NULL, upload_path TEXT NOT NULL, lancedb_path TEXT NOT NULL,
        segments_db_path TEXT NOT NULL, created_at TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'created', frame_count INTEGER NOT NULL DEFAULT 0,
        tile_count INTEGER NOT NULL DEFAULT 0, segment_count INTEGER NOT NULL DEFAULT 0,
        scene_context TEXT NOT NULL DEFAULT '', definition TEXT NOT NULL DEFAULT '',
        last_accessed INTEGER)""")
    conn.execute("INSERT INTO missions (id,name,allowed_intents,upload_path,lancedb_path,"
                 "segments_db_path,created_at) VALUES ('old','Old','[]','u','l','s','t')")
    conn.commit(); conn.close()
    mm = MissionManager(db)
    assert mm.get("old").source == ""
    m = mm.create("New", "u", "l", "s", ["motion_detection"])
    mm.update(m.id, source="/data/input/clip.mp4")
    assert mm.get(m.id).source == "/data/input/clip.mp4"
    mm.update(m.id, name="Renamed")                       # None leaves source alone
    assert mm.get(m.id).source == "/data/input/clip.mp4"
    mm.update(m.id, source="", definition="")             # "" clears
    assert mm.get(m.id).source == "" and mm.get(m.id).definition == ""


# ── Motion worker stop ──────────────────────────────────────────────────────

def test_motion_stop_saves_once_into_its_own_mission(monkeypatch, tmp_path):
    from core import motion_shim
    from core.app_state import _state
    saved = []
    monkeypatch.setattr(motion_shim.MotionDetectionWorker, "_persist_and_rebuild",
                        lambda self: saved.append(self._paths))
    w = motion_shim.MotionDetectionWorker()
    w._running, w._frames_processed, w._paths = True, 5, "mission-A"
    assert w.active
    w.stop()
    assert saved == ["mission-A"] and not w.active
    _state["motion_tracks"] = {"b1": {}}                  # the next mission's tracks
    w.stop()                                              # e.g. a later switch
    assert saved == ["mission-A"]                         # nothing written again


# ── Map view ────────────────────────────────────────────────────────────────

def test_build_map_saves_the_view(tmp_path):
    pytest.importorskip("folium")
    from core.app_state import _state
    from core import services
    from config import MissionPaths, settings
    paths = MissionPaths.for_mission(str(tmp_path), "m1")
    paths.makedirs()
    _state.update({"mission_paths": paths, "map_center": [31.25, 34.78], "map_zoom": 16,
                   "detections": {}, "motion_tracks": {}, "show_coverage": False})
    services._build_map()
    view = json.loads((paths.maps / "view.json").read_text())
    assert view == {"center": [31.25, 34.78], "zoom": 16}
