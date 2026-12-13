"""Grounding DINO on Replicate: throttled (429) and 5xx tiles are retried after the wait
Replicate names, the wait is shared by all threads, and other errors are not retried."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ai.detection_pipeline as dp  # noqa: E402


class FakeReplicateError(Exception):
    def __init__(self, status, detail):
        super().__init__(f"ReplicateError Details: status: {status} detail: {detail}")
        self.status, self.detail = status, detail


THROTTLED = FakeReplicateError(
    429, "Request was throttled. Your rate limit for creating predictions is reduced to "
         "6 requests per minute with a burst of 1 requests while you have less than $5.0 "
         "in credit. Your rate limit resets in ~10s.")

OUTPUT = {"detections": [{"label": "car", "confidence": 0.8, "bbox": [10, 10, 40, 30]}]}
TILE = {"tile_x": 576, "tile_y": 576, "tile_w": 576, "tile_h": 576, "parent_path": "f.jpg"}


class FakeClient:
    def __init__(self, failures):
        self.failures, self.calls = list(failures), 0

    def run(self, model, input):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return OUTPUT


@pytest.fixture
def no_sleep(monkeypatch):
    slept = []
    clock = [1000.0]
    monkeypatch.setattr(dp.time, "monotonic", lambda: clock[0])

    def sleep(s):
        slept.append(s)
        clock[0] += s
    monkeypatch.setattr(dp.time, "sleep", sleep)
    monkeypatch.setattr(dp, "_throttle_until", 0.0)
    monkeypatch.setattr(dp, "_load_tile_img", lambda t: np.zeros((576, 576, 3), np.uint8))
    return slept


def test_wait_parsed_from_replicate_message():
    assert dp._retryable_wait(THROTTLED, 0) == pytest.approx(11.0)


def test_wait_without_hint_doubles_and_is_capped():
    e = FakeReplicateError(503, "unavailable")
    assert dp._retryable_wait(e, 0) == dp.settings.DETECTOR_RETRY_WAIT_S
    assert dp._retryable_wait(e, 1) == 2 * dp.settings.DETECTOR_RETRY_WAIT_S
    assert dp._retryable_wait(e, 10) == dp.settings.DETECTOR_RETRY_MAX_WAIT_S


def test_client_errors_not_retried():
    assert dp._retryable_wait(FakeReplicateError(422, "bad input"), 0) is None
    assert dp._retryable_wait(ValueError("parse"), 0) is None


def test_status_read_from_message_when_no_attribute():
    assert dp._retryable_wait(Exception(str(THROTTLED)), 0) == pytest.approx(11.0)


def test_throttled_tile_is_retried_and_detected(no_sleep):
    client = FakeClient([THROTTLED, THROTTLED])
    dets = dp._run_detector_on_tile(TILE, "car", 0.3, client, "m")
    assert client.calls == 3
    assert len(dets) == 1 and dets[0].label == "car"
    assert no_sleep == [pytest.approx(11.0), pytest.approx(11.0)]


def test_gives_up_after_max_retries(no_sleep, monkeypatch):
    monkeypatch.setattr(dp.settings, "DETECTOR_MAX_RETRIES", 2)
    client = FakeClient([THROTTLED] * 5)
    assert dp._run_detector_on_tile(TILE, "car", 0.3, client, "m") == []
    assert client.calls == 3


def test_abandoned_tile_sends_nothing(no_sleep):
    import threading
    ev = threading.Event()
    ev.set()
    client = FakeClient([])
    assert dp._run_detector_on_tile(TILE, "car", 0.3, client, "m", ev) == []
    assert client.calls == 0
