"""
core/static_check.py - is a motion track on a static part of the scene?

Motion false alarms come from static things the geometry cannot pin to one 3D
point: on tall or textured objects (towers, cranes, tree canopies) the blob slides
over the object as the viewpoint changes, and swaying foliage or a slewing jib
really does move a little. Their ground position wanders by metres, as much as
a slow target travels (claude/motion-false-alarms.md).

The check asks the VLM what the tracked thing is part of, not whether it is one
of the mission's classes: a mission can look for anything, but a building, a
structure, vegetation or the ground is never a mover. Two calls on one crop
around the blob (variant D of the 16 Dec comparison, the best of five on 56
frame-labelled tracks, ~1.2 s per track on Railway):
  1. describe the thing at the centre in a few words (at most 12 tokens);
  2. with that description quoted, "static scene -> Yes; something that can
     travel, or not sure -> No"; P(Yes) from the first answer token.
At P(static) >= p_static (0.7) the track gets wf_status "static": hidden, final.

Flow (MotionProcessor calls observe() once per frame):
  - from confirmation, each track keeps crops of the full-resolution frame around
    its blob, at least SAMPLE_GAP_S apart (at most MAX_SAMPLES, thinned evenly);
  - once the track is shown as a mover (wf_status "clear") and its crops span
    MIN_SAMPLES / MIN_SPAN_S, the first crop is checked through `runner`
    (synchronous by default; the app passes the VLM worker's queue);
  - the verdict is applied by the motion side, on its next frame or by apply()
    when the source has ended, never from the VLM thread. A failed check keeps
    the track on the map.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

logger = logging.getLogger("TAE.StaticCheck")

PANEL_PX = 192            # side of the crop given to the VLM
DESCRIBE = "In a few words: what is the thing at the centre of this image?"
DESCRIBE_TOKENS = 12
JUDGE = ("You described the thing at the centre as: \"{d}\"\n"
         "If it is part of the static scene (a building, a structure, a tree or other vegetation, "
         "or the ground), answer Yes. If it is a separate object that can travel, or you are not "
         "sure, answer No.")


@dataclass
class _Sample:
    t_ms: float
    crop: np.ndarray         # BGR, PANEL_PX square, centred on the blob


@dataclass
class _State:
    samples: list = field(default_factory=list)
    gap_ms: float = 0.0
    submitted: bool = False


class StaticChecker:
    def __init__(self, vlm, runner: Optional[Callable[[str, Callable[[], None]], None]] = None,
                 p_static: float = 0.7, debug_dir: Optional[Path] = None) -> None:
        """vlm: has describe(image, prompt, max_new_tokens) and p_yes(image, question)
        (ai.track_vlm.LocalVLM).  runner(key, fn): run fn now or later on another
        thread (default: now)."""
        self.vlm = vlm
        self.runner = runner or (lambda key, fn: fn())
        self.P_STATIC = float(p_static)
        self.debug_dir = Path(debug_dir) if debug_dir else None
        self.MIN_SAMPLES = 3
        self.MAX_SAMPLES = 8
        self.SAMPLE_GAP_S = 0.1
        self.MIN_SPAN_S = 0.2
        self.CONTEXT = 4.0        # crop side / blob size
        self.MIN_SIDE_PX = 96     # full-resolution px
        self._state: dict[int, _State] = {}
        self._done: dict[int, float] = {}                  # track_id -> P(static), from runner
        self._lock = threading.Lock()
        self.results: dict[int, dict] = {}                 # diagnostics per track

    # ── called by the motion side ───────────────────────────────────────────────
    def observe(self, tracks, frame: np.ndarray, det_to_full: float, frame_ms: float,
                all_tracks=None) -> None:
        """tracks: the live tracks; all_tracks: every confirmed track so far (a verdict
        can arrive after its track has ended)."""
        self.apply(all_tracks if all_tracks is not None else tracks)
        for t in tracks:
            if not (t.confirmed and t.miss_count == 0 and t.bbox):
                continue
            st = self._state.setdefault(t.track_id, _State(gap_ms=self.SAMPLE_GAP_S * 1000))
            if st.submitted:
                continue
            if not st.samples or frame_ms - st.samples[-1].t_ms >= st.gap_ms:
                crop = self._crop(t, frame, det_to_full)
                if crop is not None:
                    st.samples.append(_Sample(frame_ms, crop))
                if len(st.samples) > self.MAX_SAMPLES:           # thin evenly, widen the gap
                    st.samples = st.samples[::2]
                    st.gap_ms *= 2
            if t.wf_status != "clear" or t.suppressed or len(st.samples) < self.MIN_SAMPLES:
                continue
            if (st.samples[-1].t_ms - st.samples[0].t_ms) / 1000.0 < self.MIN_SPAN_S:
                continue
            st.submitted = True
            crop, tid = st.samples[0].crop, t.track_id
            st.samples = []                                       # free the crops
            self.runner(f"static:{tid}", lambda tid=tid, crop=crop: self._check(tid, crop))

    def has_verdicts(self) -> bool:
        with self._lock:
            return bool(self._done)

    def apply(self, tracks) -> list[int]:
        """Apply verdicts that arrived; returns the ids of tracks now hidden."""
        with self._lock:
            if not self._done:
                return []
            done, self._done = self._done, {}
        by_id = {t.track_id: t for t in tracks}
        hidden = []
        for tid, p in done.items():
            t = by_id.get(tid)
            if t is None:
                continue
            t.static_p = p
            if p >= self.P_STATIC and t.wf_status == "clear":
                t.wf_status = "static"
                t.suppressed = True
                t.suppressed_by = "static"
                hidden.append(tid)
        return hidden

    # ── internals ──────────────────────────────────────────────────────────────
    def _crop(self, t, frame, det_to_full) -> Optional[np.ndarray]:
        x, y, w, h = t.bbox
        fh, fw = frame.shape[:2]
        side = int(min(max(self.MIN_SIDE_PX, self.CONTEXT * max(w, h) * det_to_full), fw, fh))
        cx, cy = (x + w / 2) * det_to_full, (y + h / 2) * det_to_full
        x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
        canvas = np.zeros((side, side, 3), np.uint8)              # outside the frame stays black
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(fw, x0 + side), min(fh, y0 + side)
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
        return cv2.resize(canvas, (PANEL_PX, PANEL_PX), interpolation=cv2.INTER_AREA)

    def _check(self, tid: int, crop: np.ndarray) -> None:
        t0 = time.perf_counter()
        try:
            desc = (self.vlm.describe(crop, DESCRIBE, max_new_tokens=DESCRIBE_TOKENS) or "").strip()
            p = float(self.vlm.p_yes(crop, JUDGE.format(d=desc)))
        except Exception as exc:                              # a failed check keeps the track
            logger.warning("Static check T%d failed: %s", tid, exc)
            self.results[tid] = {"p_static": None, "reason": str(exc)[:120]}
            return
        dt = time.perf_counter() - t0
        self.results[tid] = {"p_static": round(p, 3), "description": desc, "s": round(dt, 2)}
        logger.info("Static check T%d: \"%s\" P(static)=%.2f (%.1f s)%s", tid, desc, p, dt,
                    " -> hidden" if p >= self.P_STATIC else "")
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.debug_dir / f"T{tid:05d}_p{int(round(p * 100)):03d}.jpg"), crop)
        with self._lock:
            self._done[tid] = p
