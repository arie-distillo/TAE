"""core/static_check.py and its plumbing (VLM worker call jobs, classify, shim)."""
import sys, threading, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.static_check import StaticChecker, JUDGE, DESCRIBE, DESCRIBE_TOKENS


class FakeVLM:
    def __init__(self, desc="crane lattice", p=0.9, fail=False):
        self.desc, self.p, self.fail, self.calls = desc, p, fail, []

    def describe(self, img, prompt, max_new_tokens=40):
        self.calls.append(("describe", prompt, max_new_tokens, img.shape))
        if self.fail:
            raise RuntimeError("model gone")
        return self.desc

    def p_yes(self, img, question):
        self.calls.append(("p_yes", question, img.shape))
        return self.p


def track(tid=1, status="clear"):
    return SimpleNamespace(track_id=tid, confirmed=True, miss_count=0, bbox=(100, 100, 10, 10),
                           wf_status=status, suppressed=False, suppressed_by="", static_p=-1.0)


FRAME = np.zeros((1080, 1920, 3), np.uint8)


def run(chk, t, frames=6, step_ms=100):
    for k in range(frames):
        chk.observe([t], FRAME, 2.0, k * step_ms)


def test_hides_static_and_asks_describe_then_judge():
    vlm = FakeVLM(desc="crane lattice", p=0.9)
    chk = StaticChecker(vlm, p_static=0.7)
    t = track()
    run(chk, t)
    assert [c[0] for c in vlm.calls] == ["describe", "p_yes"]           # exactly one check
    assert vlm.calls[0][1] == DESCRIBE and vlm.calls[0][2] == DESCRIBE_TOKENS
    assert vlm.calls[1][1] == JUDGE.format(d="crane lattice")
    assert vlm.calls[0][3] == (192, 192, 3)
    assert (t.wf_status, t.suppressed, t.suppressed_by, t.static_p) == ("static", True, "static", 0.9)


def test_keeps_below_threshold_and_on_failure():
    t1, t2 = track(1), track(2)
    chk = StaticChecker(FakeVLM(p=0.69), p_static=0.7); run(chk, t1)
    assert t1.wf_status == "clear" and not t1.suppressed and t1.static_p == 0.69
    chk = StaticChecker(FakeVLM(fail=True)); run(chk, t2)
    assert t2.wf_status == "clear" and not t2.suppressed and chk.results[2]["p_static"] is None


def test_only_movers_are_checked_and_need_a_time_span():
    vlm = FakeVLM()
    chk = StaticChecker(vlm)
    run(chk, track(1, status="world_fixed"))
    assert vlm.calls == []                                       # not shown: never asked
    run(chk, track(2), frames=2)                                 # 0.1 s: too short
    assert vlm.calls == []


def test_verdict_after_the_last_frame_is_applied_by_apply():
    jobs = []
    chk = StaticChecker(FakeVLM(p=0.95), runner=lambda key, fn: jobs.append(fn))
    t = track()
    run(chk, t)
    assert len(jobs) == 1 and t.wf_status == "clear"
    jobs[0]()                                                    # the VLM thread finishes later
    assert chk.has_verdicts()
    assert chk.apply([t]) == [1] and t.wf_status == "static" and not chk.has_verdicts()


def test_classify_leaves_a_static_verdict_alone():
    from core.motion_geo import classify
    t = SimpleNamespace(wf_status="static", wf_locked=False, obs=[])
    classify(t, SimpleNamespace())
    assert t.wf_status == "static"


def test_vlm_worker_runs_calls_and_counts_them(monkeypatch):
    from ai import track_vlm
    monkeypatch.setattr(track_vlm.settings, "TRACK_VLM_BACKEND", "local")
    w = track_vlm.TrackVLMWorker(backend=FakeVLM())
    gate, ran = threading.Event(), []
    w.submit_call("static:1", lambda: (gate.wait(5), ran.append(1)))
    time.sleep(0.2)
    assert w.pending() == 1                                      # running counts as pending
    gate.set()
    for _ in range(50):
        if ran and w.pending() == 0:
            break
        time.sleep(0.05)
    assert ran == [1] and w.pending() == 0


def test_vlm_worker_drops_calls_from_a_reset_stream(monkeypatch):
    from ai import track_vlm
    monkeypatch.setattr(track_vlm.settings, "TRACK_VLM_BACKEND", "local")
    w = track_vlm.TrackVLMWorker(backend=FakeVLM())
    block, ran = threading.Event(), []
    w.submit_call("a", lambda: block.wait(5))                    # occupies the thread
    time.sleep(0.1)
    w.submit_call("b", lambda: ran.append("b"))
    w.reset()                                                    # new stream: "b" is stale
    w.submit_call("c", lambda: ran.append("c"))
    block.set()
    for _ in range(50):
        if w.pending() == 0:
            break
        time.sleep(0.05)
    assert ran == ["c"]


def test_off_by_default_and_wired_in_main():
    from config import settings
    assert settings.MOTION_STATIC_CHECK is False and settings.MOTION_STATIC_P == 0.7
    src = (Path(__file__).resolve().parents[1] / "src" / "main.py").read_text(encoding="utf-8")
    assert "runner=_track_vlm.submit_call" in src and "_motion_worker.make_static_checker" in src


def test_updates_poll_waits_for_motion_and_map_is_rebuilt_per_segment():
    root = Path(__file__).resolve().parents[1] / "src"
    main = (root / "main.py").read_text(encoding="utf-8")
    body = main.split('@rt("/stream/updates")')[1].split("@rt(")[0]
    assert "_motion_worker.backlog()" in body and "bool(motion_left)" in body
    shim = (root / "core" / "motion_shim.py").read_text(encoding="utf-8")
    assert "self._segment_base_ms += int(frame_local_idx * 1000 / src_fps)\n        self._persist_and_rebuild()" in shim


def test_map_writes_use_their_own_temp_file(tmp_path, monkeypatch):
    """Two threads rebuilding the map at once must not share a temp file."""
    from core import services
    src = (Path(services.__file__)).read_text(encoding="utf-8")
    assert "threading.get_ident()" in src and "with _MAP_WRITE_LOCK:" in src


def test_unverifiable_tracks_keep_their_colour():
    from core.motion_shim import _track_to_dict
    t = SimpleNamespace(wf_best_h_m=-1.0, geo_history=[(1.0, 2.0)], camera_history=[], confidence=0.95,
                        wf_status="unverifiable", track_id=1, hit_count=3, suppressed=False,
                        suppressed_by="", static_p=-1.0, wf_variance_m=-1.0, wf_chi2=-1.0,
                        res_chi=[], res_locked=False)
    assert _track_to_dict(t)["map_color"] == "#7a7aff"
