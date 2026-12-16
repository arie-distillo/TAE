"""
ai/track_vlm.py — VLM checks per track and on click.

The detector's boxes are not checked one by one.  Instead:

  * once per new track: a crop of the track's best detection is asked
    "is this <classes>?" (and, for each mission attribute such as "red",
    "is it red?").  The answer is P(yes) from the first answer token's logits,
    no text is generated.  Rejected tracks drop off the map
    (TRACK_VLM_HIDE_REJECTED);
  * when the operator clicks a detection: a short free-text description.

Jobs run on one background thread.  Track checks are low priority: they start
only while the detector is idle (they cannot be interrupted once running), and
a click jumps the queue.

Backends (TRACK_VLM_BACKEND):
  local   Qwen3-VL-2B-Instruct through transformers on the CPU (about 7 s per crop
          on the i5-13420H in float32; tools/od_verifier has the measurements)
  remote  the OpenRouter VLM (VLM_MODEL) through TacticalAnalyst
  off     no checks; tracks stay "unverified"
"""
from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from config import settings

logger = logging.getLogger("TAE.TrackVLM")

PRIO_CLICK, PRIO_TRACK = 0, 1
_DETECTOR_WAIT_MAX_S = 15.0     # a track check waits at most this long for an idle detector


# ─────────────────────────────────────────────────────────────────────────────
# Crops and prompts
# ─────────────────────────────────────────────────────────────────────────────

def crop_box(frame: np.ndarray, bbox: list, pad: float | None = None, min_side: int = 16) -> np.ndarray:
    """Square crop centred on the box: box + `pad` x its longer side on each side
    (TRACK_VLM_CROP_PAD, 0.20 = the "tight20" crop of tools/od_verifier), shifted to
    stay inside the frame."""
    pad = settings.TRACK_VLM_CROP_PAD if pad is None else pad
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(x1, fw - 1)); x2 = max(x1 + 1, min(x2, fw))
    y1 = max(0, min(y1, fh - 1)); y2 = max(y1 + 1, min(y2, fh))
    long_side = max(x2 - x1, y2 - y1)
    side = int(round(long_side * (1 + 2 * pad)))
    side = max(min_side, min(side, fw, fh))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    wx = max(0, min(int(round(cx - side / 2)), fw - side))
    wy = max(0, min(int(round(cy - side / 2)), fh - side))
    return frame[wy:wy + side, wx:wx + side].copy()


def class_question(classes: list[str]) -> str:
    target = ", ".join(classes) if classes else "the target object"
    return ("This is a crop from a top-down (nadir) drone image. "
            f"Target: {target}. "
            "Is the object at the centre of the image a match? Answer Yes or No.")


def attribute_question(label: str, attribute: str) -> str:
    return ("This is a crop from a top-down (nadir) drone image. "
            f"Is the {label or 'object'} at the centre of the image {attribute}? Answer Yes or No.")


DESCRIBE_PROMPT = ("This is a crop from a top-down (nadir) drone image. In one short sentence, "
                   "say what the object at the centre is, its colour, and anything notable.")


# ─────────────────────────────────────────────────────────────────────────────
# Backends
# ─────────────────────────────────────────────────────────────────────────────

def cpu_has_fast_bf16() -> bool:
    """True when the CPU computes bfloat16 natively (AVX512-BF16 or AMX).
    Windows / macOS: no /proc/cpuinfo, so False."""
    from core.host import cpu_has_fast_bf16 as _native
    return _native()


def resolve_vlm_dtype(name: str) -> str:
    """LOCAL_VLM_DTYPE → the dtype actually used.

    float32   full precision, about 8 GB for Qwen3-VL-2B; any CPU
    bfloat16  about half the memory; fast only on CPUs with AVX512-BF16 or AMX
              (measured: same verdicts as float32 on the verifier set), very slow without
    auto      bfloat16 where the CPU computes it natively, otherwise float32

    (int8 dynamic quantization was tried and is not offered: it changed 101 of 233
    verdicts on the verifier set; see tools/vlm_dtype_check.py.)
    """
    name = (name or "float32").lower()
    if name == "auto":
        return "bfloat16" if cpu_has_fast_bf16() else "float32"
    if name not in ("float32", "bfloat16"):
        raise ValueError(f"LOCAL_VLM_DTYPE={name!r}: use float32, bfloat16 or auto")
    if name == "bfloat16" and not cpu_has_fast_bf16():
        logger.warning("LOCAL_VLM_DTYPE=bfloat16 on a CPU without AVX512-BF16/AMX is very "
                       "slow; use float32 or auto")
    return name


class LocalVLM:
    """Qwen3-VL-2B (or another transformers image-text model) on the CPU."""

    def __init__(self, model_id: str | None = None, threads: int | None = None,
                 dtype: str | None = None) -> None:
        self.model_id = model_id or settings.LOCAL_VLM_MODEL
        self.threads  = settings.LOCAL_VLM_THREADS if threads is None else threads
        self.dtype    = dtype or settings.LOCAL_VLM_DTYPE
        self._model = self._proc = self._torch = None
        self.mode   = self.dtype                  # the dtype actually used, set by load()
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoProcessor
            try:
                from transformers import AutoModelForImageTextToText as _Auto
            except ImportError:                                # older transformers
                from transformers import AutoModelForVision2Seq as _Auto
            t0 = time.perf_counter()
            mode = resolve_vlm_dtype(self.dtype)
            dt = getattr(torch, mode)
            from ai.detectors import hf_load
            self._proc  = hf_load(AutoProcessor, self.model_id)
            try:
                model = hf_load(_Auto, self.model_id, dtype=dt)
            except TypeError:                                  # transformers < 4.56
                model = hf_load(_Auto, self.model_id, torch_dtype=dt)
            self.mode = mode
            self._model = model.eval()
            ip = getattr(self._proc, "image_processor", None)
            if ip is not None and hasattr(ip, "do_image_splitting"):
                ip.do_image_splitting = False                  # one sub-image for small crops
            tok = self._proc.tokenizer
            self._yes = self._first_ids(tok, ["Yes", " Yes", "yes", " yes"])
            self._no  = self._first_ids(tok, ["No", " No", "no", " no"])
            self._torch = torch
            logger.info("Local VLM %s loaded (%s%s) in %.1f s", self.model_id, mode,
                        "" if mode == self.dtype else f", from {self.dtype}",
                        time.perf_counter() - t0)

    @staticmethod
    def _first_ids(tok, words: list[str]) -> list[int]:
        ids: list[int] = []
        for w in words:
            enc = tok(w, add_special_tokens=False)["input_ids"]
            if enc and enc[0] not in ids:
                ids.append(enc[0])
        return ids

    def _inputs(self, crop: np.ndarray, text: str):
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self._proc.apply_chat_template(messages, add_generation_prompt=True)
        return self._proc(text=prompt, images=[img], return_tensors="pt")

    def p_yes(self, crop: np.ndarray, question: str) -> float:
        from ai.detectors import COMPUTE_LOCK
        self.load()
        torch = self._torch
        with COMPUTE_LOCK:                            # never beside the detector
            if self.threads:
                torch.set_num_threads(int(self.threads))
            with torch.no_grad():
                logits = self._model(**self._inputs(crop, question)).logits[0, -1].float()
        z_yes = torch.logsumexp(logits[self._yes], dim=0)
        z_no  = torch.logsumexp(logits[self._no], dim=0)
        return float(torch.sigmoid(z_yes - z_no))

    def describe(self, crop: np.ndarray, prompt: str = DESCRIBE_PROMPT, max_new_tokens: int = 40) -> str:
        self.load()
        torch = self._torch
        inputs = self._inputs(crop, prompt)
        if self.threads:
            torch.set_num_threads(int(self.threads))
        from ai.detectors import COMPUTE_LOCK
        with COMPUTE_LOCK, torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self._proc.tokenizer.decode(new, skip_special_tokens=True).strip()


class RemoteVLM:
    """The OpenRouter VLM through TacticalAnalyst (no logits: P(yes) is 1 or 0)."""

    def __init__(self, analyst) -> None:
        self.analyst = analyst

    def load(self) -> None:
        pass

    def p_yes(self, crop: np.ndarray, question: str) -> float:
        prompt = question.replace("Answer Yes or No.",
                                  'Answer with JSON only: {"answer": "yes"} or {"answer": "no"}.')
        try:
            raw = self.analyst._analyze_openrouter(crop, "track_crop.jpg", prompt)
        except Exception as exc:
            logger.warning("Remote VLM failed: %s", exc)
            return float("nan")
        low = (raw or "").lower()
        return 1.0 if '"yes"' in low or low.strip().startswith("yes") else 0.0

    def describe(self, crop: np.ndarray, prompt: str = DESCRIBE_PROMPT, max_new_tokens: int = 40) -> str:
        try:
            return (self.analyst._analyze_openrouter(crop, "click_crop.jpg", prompt) or "").strip()
        except Exception as exc:
            return f"VLM error: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# Worker
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(order=True)
class _Job:
    prio:  int
    seq:   int
    kind:  str            = field(compare=False)        # "track" | "click"
    key:   str            = field(compare=False)        # track_id or det_id
    data:  dict           = field(compare=False)
    done:  threading.Event | None = field(default=None, compare=False)
    result: dict | None   = field(default=None, compare=False)


class TrackVLMWorker:
    """Background VLM jobs: one check per new track, plus on-click descriptions.

    state        dict shared with the UI (_state["track_vlm"]): track_id -> result
    is_busy      callable telling whether the detector is running (track checks wait)
    on_result    callback(track_id, result) after each track check (map refresh)
    """

    def __init__(self, analyst=None, state: dict | None = None,
                 is_busy: Callable[[], bool] | None = None,
                 on_result: Callable[[str, dict], None] | None = None,
                 backend=None, is_deferred: Callable[[], bool] | None = None) -> None:
        self.analyst   = analyst
        self.state     = state if state is not None else {}
        self.is_busy   = is_busy or (lambda: False)
        self.is_deferred = is_deferred or (lambda: False)   # track checks wait while True
        self.on_result = on_result
        self._backend  = backend
        self._heap: list[_Job] = []
        self._cv   = threading.Condition()
        self._seq  = itertools.count()
        self._thread: threading.Thread | None = None
        self.generation = 0          # bumped by reset(): results of older jobs are discarded
        self._running_track = False

    # ── configuration ─────────────────────────────────────────────────────────
    @property
    def enabled(self) -> bool:
        return settings.OD_VERIFY == "track" and settings.TRACK_VLM_BACKEND != "off"

    def backend(self):
        if self._backend is None:
            kind = settings.TRACK_VLM_BACKEND
            self._backend = RemoteVLM(self.analyst) if kind == "remote" else LocalVLM()
        return self._backend

    def warm_up(self) -> None:
        """Load the model in the background (mission setup)."""
        if self.enabled:
            threading.Thread(target=self._safe_load, name="vlm-load", daemon=True).start()

    def _safe_load(self) -> None:
        try:
            self.backend().load()
        except Exception as exc:
            logger.warning("VLM load failed: %s", exc)

    def reset(self, state: dict | None = None) -> None:
        """New mission / stream: forget queued jobs and results."""
        with self._cv:
            self._heap.clear()
            self.generation += 1
            if state is not None:
                self.state = state
            else:
                self.state.clear()

    # ── submission ────────────────────────────────────────────────────────────
    def submit_tracks(self, tracks, params) -> int:
        """Queue a check for each track not seen before.  Returns the number queued."""
        if not self.enabled or not tracks:
            return 0
        classes    = list(getattr(params, "object_classes", []) or [])
        attributes = list(getattr(params, "attributes", []) or [])
        n = 0
        with self._cv:
            for t in tracks:
                if t.track_id in self.state or len(t.detections) < settings.TRACK_VLM_MIN_DETECTIONS:
                    continue
                best = t.best
                self.state[t.track_id] = {"status": "queued"}
                heapq.heappush(self._heap, _Job(PRIO_TRACK, next(self._seq), "track", t.track_id, {
                    "parent_path": best.parent_path, "bbox_frame": list(best.bbox_frame),
                    "label": best.label, "classes": classes or [best.label],
                    "attributes": attributes, "generation": self.generation,
                    "t_queued": time.time(),
                }))
                n += 1
            self._trim()
            if n:
                self._cv.notify()
                self._ensure_thread()
        if n:
            logger.debug("Track VLM: %d new track(s) queued, %d waiting", n, self.pending())
            from core import trace
            trace.event("vlm_queued", tracks=n, waiting=self.pending())
        return n

    def describe(self, det_id: str, parent_path: str, bbox_frame: list,
                 timeout_s: float = 180.0) -> dict:
        """On-click description; blocks until done (call from a thread pool)."""
        if settings.TRACK_VLM_BACKEND == "off":
            return {"text": "The VLM is off (TRACK_VLM_BACKEND=off).", "ms": 0}
        job = _Job(PRIO_CLICK, next(self._seq), "click", det_id,
                   {"parent_path": parent_path, "bbox_frame": list(bbox_frame)},
                   done=threading.Event())
        with self._cv:
            heapq.heappush(self._heap, job)
            self._cv.notify()
            self._ensure_thread()
        if not job.done.wait(timeout_s):
            return {"text": "The VLM did not answer in time.", "ms": timeout_s * 1e3}
        return job.result or {"text": "No answer.", "ms": 0}

    def submit_call(self, key: str, fn: Callable[[], None]) -> None:
        """Queue fn() on the VLM thread at track priority (e.g. a motion track's static
        check, core/static_check.py): it waits for the detector like a track check,
        yields to clicks, and counts as pending.  Dropped by reset()."""
        if settings.TRACK_VLM_BACKEND == "off":
            return
        with self._cv:
            heapq.heappush(self._heap, _Job(PRIO_TRACK, next(self._seq), "call", key,
                                            {"fn": fn, "generation": self.generation}))
            self._cv.notify()
            self._ensure_thread()

    def pending(self) -> int:
        """Track checks and calls not finished yet: queued plus the one running."""
        return (sum(1 for j in self._heap if j.kind in ("track", "call"))
                + (1 if self._running_track else 0))

    def _trim(self) -> None:
        """Keep at most TRACK_VLM_QUEUE_MAX track jobs; drop the oldest (they can be
        queued again by a later submit)."""
        tracks = sorted((j for j in self._heap if j.kind == "track"), key=lambda j: j.seq)
        excess = len(tracks) - int(settings.TRACK_VLM_QUEUE_MAX)
        if excess > 0:
            drop = {id(j) for j in tracks[:excess]}
            for j in tracks[:excess]:
                self.state.pop(j.key, None)
            self._heap = [j for j in self._heap if id(j) not in drop]
            heapq.heapify(self._heap)

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="track-vlm", daemon=True)
            self._thread.start()

    # ── execution ─────────────────────────────────────────────────────────────
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._heap:
                    self._cv.wait()
                job = heapq.heappop(self._heap)
                self._running_track = job.kind in ("track", "call")   # pending while it waits/runs
            if job.kind in ("track", "call"):
                t_end = time.monotonic() + _DETECTOR_WAIT_MAX_S
                preempted = False
                while True:
                    with self._cv:                # a click arrived: it goes first
                        if self._heap and self._heap[0].prio < job.prio:
                            heapq.heappush(self._heap, job)
                            preempted = True
                    if preempted:
                        break
                    if self.is_deferred():
                        t_end = time.monotonic() + _DETECTOR_WAIT_MAX_S
                        time.sleep(0.25)
                        continue
                    if not self.is_busy() or time.monotonic() >= t_end:
                        break
                    time.sleep(0.05)
                if preempted:
                    self._running_track = False
                    continue
            try:
                if job.kind == "track":
                    self._run_track(job)
                elif job.kind == "call":
                    if job.data["generation"] == self.generation:      # not from a reset stream
                        job.data["fn"]()
                else:
                    self._run_click(job)
            except Exception as exc:
                logger.error("Track VLM job %s failed: %s", job.key, exc, exc_info=True)
                if job.kind == "track":
                    self.state[job.key] = {"status": "error", "reason": str(exc)[:120]}
                job.result = {"text": f"VLM error: {exc}", "ms": 0}
            finally:
                if job.kind in ("track", "call"):
                    self._running_track = False
                if job.done is not None:
                    job.done.set()

    @staticmethod
    def _crop(data: dict) -> np.ndarray | None:
        frame = cv2.imread(data["parent_path"])
        if frame is None:
            return None
        return crop_box(frame, data["bbox_frame"])

    def _run_track(self, job: _Job) -> None:
        d = job.data
        crop = self._crop(d)
        if crop is None:
            self.state[job.key] = {"status": "error", "reason": "frame not readable"}
            return
        be = self.backend()
        t0 = time.perf_counter()
        p = be.p_yes(crop, class_question(d["classes"]))
        attrs: dict[str, float] = {}
        thr = float(settings.TRACK_VLM_THRESHOLD)
        if p >= thr:
            for a in d["attributes"]:
                attrs[a] = round(be.p_yes(crop, attribute_question(d["label"], a)), 3)
        ok = p >= thr and all(v >= thr for v in attrs.values())
        if not np.isfinite(p):
            status, reason = "error", "VLM call failed"
        elif ok:
            status, reason = "confirmed", ""
        elif p < thr:
            status, reason = "rejected", f"not {', '.join(d['classes'])} (P={p:.2f})"
        else:
            status, reason = "rejected", "attribute mismatch: " + ", ".join(
                f"{a} {v:.2f}" for a, v in attrs.items() if v < thr)
        ms = (time.perf_counter() - t0) * 1e3
        if d.get("generation") != self.generation:
            return                                 # mission or stream changed meanwhile
        result = {"status": status, "p_yes": round(float(p), 3) if np.isfinite(p) else 0.0,
                  "attributes": attrs, "label": d["label"], "reason": reason, "ms": round(ms)}
        self.state[job.key] = result
        wait_s = time.time() - d.get("t_queued", time.time()) - ms / 1e3
        logger.info("Track VLM %s: %s %s P(yes)=%.2f %s(%.1f s, waited %.1f s)", job.key, d["label"],
                    status, result["p_yes"], f"attrs={attrs} " if attrs else "", ms / 1e3, wait_s)
        from core import trace
        trace.event("vlm_done", track=job.key, label=d["label"], status=status,
                    p_yes=result["p_yes"], attrs=attrs, run_s=round(ms / 1e3, 2),
                    wait_s=round(wait_s, 2), reason=reason)
        if self.on_result:
            try:
                self.on_result(job.key, result)
            except Exception as exc:
                logger.warning("Track VLM on_result failed: %s", exc)

    def _run_click(self, job: _Job) -> None:
        crop = self._crop(job.data)
        if crop is None:
            job.result = {"text": "The frame is no longer available.", "ms": 0}
            return
        t0 = time.perf_counter()
        text = self.backend().describe(crop)
        job.result = {"text": text, "ms": round((time.perf_counter() - t0) * 1e3)}
        from core import trace
        trace.event("vlm_click", det=job.key, run_s=round(job.result["ms"] / 1e3, 2), text=text)
        logger.info("Click VLM %s: %r (%.1f s)", job.key, text, job.result["ms"] / 1e3)
