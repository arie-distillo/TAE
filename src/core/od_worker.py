"""
core/od_worker.py — detector-paced frame worker for live streams.

The stream produces a sampled frame every VIDEO_SAMPLE_INTERVAL_SEC, but frames
arrive in bursts: a 5 s segment (longer when the source has sparse keyframes)
delivers all its sampled frames at once.  The worker keeps a FIFO of waiting
frames and processes them in order.  It drops frames only when it falls behind:
when clearing the backlog would take longer than ``max_backlog_s`` (waiting
frames x the measured detector time), the oldest waiting frame is dropped, so
the map never lags the video by more than about that budget.  Dropped frames
stay indexed for later queries.

The budget adapts to the hardware through the measured time: at 0.8 s per frame
(Railway) a 10 s budget holds about 12 frames; at 2-3 s (i5) about 3-5.
``max_backlog_s <= 0`` keeps only the newest frame (the earlier one-slot worker).

    worker = LatestFrameWorker("od", max_backlog_s=10.0)
    worker.submit("frame_0012.jpg", lambda: detect(frame_0012))
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Callable

logger = logging.getLogger("TAE.ODWorker")

_EMA_ALPHA     = 0.3


class LatestFrameWorker:
    def __init__(self, name: str = "od", max_backlog_s: float = 0.0) -> None:
        self.name          = name
        self.max_backlog_s = float(max_backlog_s)
        self._cv           = threading.Condition()
        self._jobs: collections.deque[tuple[str, Callable[[], None]]] = collections.deque()
        self._busy         = False
        self._thread: threading.Thread | None = None
        self.done          = 0
        self.skipped       = 0
        self.last_s        = 0.0
        self.avg_s         = 0.0          # EMA of the job time; sizes the backlog

    def _over_budget(self) -> bool:
        n = len(self._jobs)
        if n <= 1:
            return False
        if self.max_backlog_s <= 0:
            return True                               # one-slot mode
        if self.avg_s <= 0:
            # Nothing timed yet: a guess would drop frames of the first burst for
            # nothing (3 of 9 on Railway with a 2 s guess, measured 0.4 s).  One
            # segment's burst is bounded, and the first timing comes within it.
            return False
        return n * self.avg_s > self.max_backlog_s

    def submit(self, key: str, fn: Callable[[], None]) -> None:
        with self._cv:
            self._jobs.append((key, fn))
            while self._over_budget():
                old_key, _ = self._jobs.popleft()
                self.skipped += 1
                logger.debug("%s worker behind: frame %s dropped (backlog %d)",
                             self.name, old_key, len(self._jobs))
                from core import trace
                trace.event("od_skipped", frame=old_key, by=key)
            self._cv.notify()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name=f"{self.name}-worker",
                                                daemon=True)
                self._thread.start()

    def pending(self) -> int:
        with self._cv:
            return len(self._jobs)

    def clear(self) -> None:
        """Drop the waiting jobs (stream stopped / new stream)."""
        with self._cv:
            self._jobs.clear()

    def reset_counters(self) -> None:
        with self._cv:
            self.done = self.skipped = 0

    def idle(self) -> bool:
        with self._cv:
            return not self._jobs and not self._busy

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
                while not self._jobs:
                    self._cv.wait()
                key, fn = self._jobs.popleft()
                self._busy = True
            t0 = time.perf_counter()
            try:
                fn()
            except Exception as exc:                       # never kill the worker
                logger.error("%s worker: %s failed: %s", self.name, key, exc, exc_info=True)
            finally:
                dt = time.perf_counter() - t0
                with self._cv:
                    self._busy = False
                    self.done += 1
                    self.last_s = dt
                    self.avg_s = dt if self.avg_s <= 0 else (1 - _EMA_ALPHA) * self.avg_s + _EMA_ALPHA * dt
