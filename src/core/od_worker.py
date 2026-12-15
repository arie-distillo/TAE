"""
core/od_worker.py — detector-paced frame worker for live streams.

The stream produces a sampled frame every VIDEO_SAMPLE_INTERVAL_SEC.  Detection
takes about 2 s per frame on the i5; when it falls behind (motion worker, VLM,
a slow frame) frames must not queue up, or the map lags further and further
behind the video.  This worker holds at most one pending job: a new frame
replaces the one that is waiting, so when the detector is free it always takes
the newest frame and the frames in between are skipped (they stay indexed for
later queries).

    worker = LatestFrameWorker("od")
    worker.submit("frame_0012.jpg", lambda: detect(frame_0012))
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

logger = logging.getLogger("TAE.ODWorker")


class LatestFrameWorker:
    def __init__(self, name: str = "od") -> None:
        self.name     = name
        self._cv      = threading.Condition()
        self._job: tuple[str, Callable[[], None]] | None = None
        self._busy    = False
        self._thread: threading.Thread | None = None
        self.done     = 0
        self.skipped  = 0
        self.last_s   = 0.0

    def submit(self, key: str, fn: Callable[[], None]) -> None:
        with self._cv:
            if self._job is not None:
                self.skipped += 1
                logger.debug("%s worker busy: frame %s skipped for %s", self.name, self._job[0], key)
                from core import trace
                trace.event("od_skipped", frame=self._job[0], by=key)
            self._job = (key, fn)
            self._cv.notify()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name=f"{self.name}-worker",
                                                daemon=True)
                self._thread.start()

    def clear(self) -> None:
        """Drop the pending job (stream stopped / new stream)."""
        with self._cv:
            self._job = None

    def reset_counters(self) -> None:
        with self._cv:
            self.done = self.skipped = 0

    def idle(self) -> bool:
        with self._cv:
            return self._job is None and not self._busy

    def wait_idle(self, timeout_s: float = 60.0) -> bool:
        t_end = time.monotonic() + timeout_s
        while time.monotonic() < t_end:
            if self.idle():
                return True
            time.sleep(0.05)
        return False

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._job is None:
                    self._cv.wait()
                key, fn = self._job
                self._job, self._busy = None, True
            t0 = time.perf_counter()
            try:
                fn()
            except Exception as exc:                       # never kill the worker
                logger.error("%s worker: %s failed: %s", self.name, key, exc, exc_info=True)
            finally:
                with self._cv:
                    self._busy = False
                    self.done += 1
                    self.last_s = time.perf_counter() - t0
