"""
ai/detectors.py — local open-vocabulary detector for the object-detection pipeline.

OmDet-Turbo (omlab/omdet-turbo-swin-tiny-hf, Apache-2.0) through Hugging Face
transformers, on the CPU.  One call takes an image (a whole frame or a tile) and the
mission's class names and returns pixel boxes.

    det = get_detector()
    det.prepare(["car", "truck"])          # at mission setup: loads the model, encodes the names
    boxes = det.detect(img_bgr, ["car", "truck"], threshold=0.25)
    # -> [{"bbox": [x1, y1, x2, y2], "score": 0.71, "label": "car"}, ...]

Class names: OmDet-Turbo keeps the text embeddings of the class names in an LRU
cache (`language_cache_class`, 100 entries), so the text encoder runs once per
name.  prepare() runs one call on a small blank image so that this happens at
mission setup and not on the first frame.

One box per object: the post-processing can return the same box once per class
(e.g. "car" 0.70 and "truck" 0.40).  A class-agnostic NMS keeps the top class.

Threads: the model is shared by all callers and guarded by a lock; torch's thread
count is set at each call (OD_THREADS) because the per-track VLM uses another value.
"""
from __future__ import annotations

import logging
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from config import settings

logger = logging.getLogger("TAE.Detector")


def _fix_meta_buffers(model) -> None:
    """Rebuild buffers left on the "meta" device.

    transformers < 4.52 loads models on the meta device and fills in only the
    weights from the checkpoint.  timm >= ~1.0.20 keeps Swin's shifted-window
    attention mask as a non-persistent buffer, so it is never filled and the model
    fails with "Tensor on device meta is not on the expected device cpu".  timm
    modules can recompute such buffers themselves.
    """
    for mod in model.modules():
        if any(b is not None and b.is_meta for b in mod.buffers(recurse=False)):
            init = getattr(mod, "_init_buffers", None)
            if init is None:
                raise RuntimeError(f"{type(mod).__name__} has uninitialised buffers; "
                                   "upgrade transformers (pip install -U transformers)")
            init()


# One model computes at a time.  Two torch calls running in parallel threads of one
# process each start their own OpenMP thread team on the same cores; measured on the
# i5 and in the cloud, both then run 5-60x slower (a 2 s detector call took 6-15 s,
# a 7 s VLM check 59-110 s).  Run one after the other, both finish sooner.
COMPUTE_LOCK = threading.Lock()


# Re-sharded copies written at build time by deploy/prefetch_models.py (deployments only).
SHARDED_DIR = Path(__file__).resolve().parents[2] / ".hf" / "sharded"


def local_model_path(model_id: str) -> str:
    """The build-time re-sharded copy of model_id when there is one, else model_id.

    Why: safetensors maps a weights file as one private mapping.  On Railway's VM
    runtime the guest starts with ~3.9 GB of RAM and grows on demand, and the kernel
    refuses a single private mapping larger than RAM + swap at that moment, so the
    4.25 GB Qwen3-VL-2B file fails with ENOMEM (measured) while 1 GB shards load."""
    p = SHARDED_DIR / model_id.replace("/", "--")
    return str(p) if (p / "model.safetensors.index.json").is_file() else model_id


def hf_load(cls, model_id: str, **kw):
    """from_pretrained from the local Hugging Face cache first (no network calls,
    works offline); downloads only when the model is not cached yet."""
    model_id = local_model_path(model_id)
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kw)
    except OSError:
        logger.info("%s not in the local cache: downloading once", model_id)
        return cls.from_pretrained(model_id, **kw)


def box_nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy class-agnostic NMS; returns kept indices, highest score first."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


class OmDetTurboDetector:
    """OmDet-Turbo on the CPU.  Thread-safe; the model loads on first use."""

    name = "omdet"

    def __init__(self, model_id: str | None = None, threads: int | None = None,
                 num_queries: int | None = None) -> None:
        self.model_id    = model_id or settings.OD_MODEL_ID
        self.threads     = settings.OD_THREADS if threads is None else threads
        self.num_queries = settings.OD_NUM_QUERIES if num_queries is None else num_queries
        self._lock   = threading.Lock()
        self._model  = None
        self._proc   = None
        self._torch  = None
        self.busy    = threading.Event()     # set while a detection runs (the VLM queue waits on it)
        self.last_ms = 0.0

    # ── loading ───────────────────────────────────────────────────────────────
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, OmDetTurboForObjectDetection
        t0 = time.perf_counter()
        kw = {"num_queries": int(self.num_queries)} if self.num_queries else {}
        self._proc  = hf_load(AutoProcessor, self.model_id)
        model = hf_load(OmDetTurboForObjectDetection, self.model_id, **kw)
        _fix_meta_buffers(model)
        self._model = model.eval()
        self._torch = torch
        logger.info("OmDet-Turbo loaded (%s, %d queries) in %.1f s",
                    self.model_id, self.num_queries, time.perf_counter() - t0)

    def load(self) -> None:
        with self._lock:
            self._ensure_loaded()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def prepare(self, classes: list[str]) -> None:
        """Load the model and encode the class names (mission setup)."""
        classes = [c for c in classes if c]
        if not classes:
            return
        t0 = time.perf_counter()
        self.detect(np.zeros((64, 64, 3), np.uint8), classes, threshold=1.0)
        logger.info("Detector ready for %s (%.1f s)", classes, time.perf_counter() - t0)

    # ── inference ─────────────────────────────────────────────────────────────
    def detect(self, img_bgr: np.ndarray, classes: list[str], threshold: float) -> list[dict]:
        classes = [c.strip() for c in classes if c and c.strip()]
        if img_bgr is None or img_bgr.size == 0 or not classes:
            return []
        from PIL import Image
        h, w = img_bgr.shape[:2]
        image = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        with self._lock:
            self.busy.set()
            try:
                self._ensure_loaded()
                torch = self._torch
                with COMPUTE_LOCK:                    # never beside the VLM (see COMPUTE_LOCK)
                    if self.threads:
                        torch.set_num_threads(int(self.threads))
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        inputs = self._proc(image, text=classes, return_tensors="pt")
                        out = self._model(**inputs)
                kw = dict(target_sizes=[(h, w)], threshold=float(threshold),
                          nms_threshold=float(settings.OD_BOX_NMS_IOU))
                try:
                    res = self._proc.post_process_grounded_object_detection(
                        out, text_labels=[classes], **kw)[0]
                except TypeError:                     # transformers < 4.50 called it `classes`
                    res = self._proc.post_process_grounded_object_detection(
                        out, classes=[classes], **kw)[0]
                self.last_ms = (time.perf_counter() - t0) * 1e3
            finally:
                self.busy.clear()

        boxes  = res["boxes"].cpu().numpy().astype(np.float32)
        scores = res["scores"].cpu().numpy().astype(np.float32)
        names  = res.get("text_labels", res.get("classes", res.get("labels")))
        names  = [str(n) for n in names]
        if len(boxes):
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        keep = box_nms(boxes, scores, float(settings.OD_BOX_NMS_IOU))
        out_list = []
        for i in keep:
            x1, y1, x2, y2 = (int(round(v)) for v in boxes[i])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            out_list.append({"bbox": [x1, y1, x2, y2], "score": float(scores[i]), "label": names[i]})
        logger.debug("OmDet %dx%d: %d box(es) in %.0f ms", w, h, len(out_list), self.last_ms)
        return out_list


_detector: OmDetTurboDetector | None = None
_detector_lock = threading.Lock()


def get_detector() -> OmDetTurboDetector:
    """The process-wide local detector (created on first use, model loaded lazily)."""
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = OmDetTurboDetector()
        return _detector


def detector_busy() -> bool:
    """True while the local detector runs a call (False when none was created)."""
    return _detector is not None and _detector.busy.is_set()
