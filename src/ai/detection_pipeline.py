"""
ai/detection_pipeline.py — TAE object detection pipeline
========================================================
Stages (docs/od-pipeline-design.md):

  0. inputs      detection_inputs(): index rows -> whole frames (OD_INPUT_MODE=frame)
                 or 640 px tiles (tiles)
  1. detector    run_detector_stage(): local OmDet-Turbo (OD_DETECTOR=omdet) or
                 Grounding DINO on Replicate (gdino_replicate)
  2. NMS         cross_tile_nms() + minimum box size
  3. verify      OD_VERIFY=track: none here; the VLM checks each new track later
                 (ai/track_vlm.py).  OD_VERIFY=detection: the old per-detection
                 remote VLM batch (vlm_verify_stage)
  4. geolocate   pixel -> ground through the plane homography of the tile footprint
  5. track       velocity-aware tracker with per-frame assignment and colour/size cues (track_stage)

detect_candidates() runs stages 1-4 and is shared by the query, auto-analysis
and streaming paths.  The CLIP tile pre-filter is gone: with one detector call per
frame there is nothing to pre-filter.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import math

logger = logging.getLogger("TAE.Tracker")

from core.app_state import _state
from config import Settings
settings = Settings()

from core import confidence_stats as _cstats

# ── Constants ─────────────────────────────────────────────────────────────────
 
_STATIC_GATE_M   =   5.0   # base gate for stationary objects (m)
_MAX_COLD_SPEED  =  30.0   # m/s — max speed assumed before velocity is known


def _max_gap_s() -> float:
    """Longest gap over which a track's motion is extrapolated:
    TRACK_MAX_GAP_FRAMES sampling intervals."""
    return float(getattr(settings, "TRACK_MAX_GAP_FRAMES", 4)) * \
        float(getattr(settings, "VIDEO_SAMPLE_INTERVAL_SEC", 3.0))
                            # (≈108 km/h covers any ground vehicle)
_VEL_ALPHA       =   0.6   # EMA weight for velocity update (0=inertia, 1=instant)
_M_PER_DEG_LAT   = 111_320.0
 


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    det_id:      str
    parent_path: str
    tile_x:      int
    tile_y:      int
    tile_w:      int
    tile_h:      int
    bbox_tile:   list     # [x1,y1,x2,y2] tile-local
    bbox_frame:  list     # [x1,y1,x2,y2] full-frame absolute
    label:       str
    confidence:  float
    lat:         float = 0.0
    lon:         float = 0.0
    mask:        object = field(default=None, repr=False)
    masked_crop: object = field(default=None, repr=False)
    mask_area:   int    = 0
    fill_ratio:  float  = 0.0
    vlm_report:  dict   = field(default_factory=dict)
    confirmed:   bool   = False
    track_id:    object = None
    fp_nw_lat:   float  = 0.0
    fp_nw_lon:   float  = 0.0
    fp_ne_lat:   float  = 0.0
    fp_ne_lon:   float  = 0.0
    fp_se_lat:   float  = 0.0
    fp_se_lon:   float  = 0.0
    fp_sw_lat:   float  = 0.0
    fp_sw_lon:   float  = 0.0
    detection_image: str    = ""        # abs path to crop saved under DATA_DIR/detections/
    vlm_confidence:  float  = 0.0       # 0–1 score from VLM (confirmed detections only)
    vlm_reason:      str    = ""        # brief confirmation rationale (confirmed only)
    canonical_label: str   = ""   # intent-level generic label; used by track_stage for grouping
    geo_tiles:   list   = field(default=None, repr=False)  # frame mode, frame indexed as tiles:
    #                                                        each box is placed through its tile



@dataclass
class Track:
    track_id:   str
    detections: list = field(default_factory=list)
    label:      str  = ""
    color:      str  = "#4ade80"
    _speed_ms:  float = 0.0      # populated by track_stage() from _TrackState.speed_ms

    @property
    def speed_ms(self) -> float:
        # Public, always-present accessor. Callers must never reach for the
        # private _speed_ms attribute directly.
        return self._speed_ms
    
    @property
    def lat(self):
        # Latest observed latitude (most recent detection in temporal order).
        return self.detections[-1].lat if self.detections else 0.0

    @property
    def lon(self):
        # Latest observed longitude (most recent detection in temporal order).
        return self.detections[-1].lon if self.detections else 0.0

    @property
    def trajectory(self) -> list[tuple[float, float]]:
        # Ordered (lat, lon) pairs — used by _save_tracks() for polylines.
        return [(d.lat, d.lon) for d in self.detections]
    
    @property
    def best(self):
        return max(self.detections, key=lambda d: d.confidence)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_tile_img(tile):
    parent = tile.get("parent_path", "")
    if not parent or not Path(parent).exists():
        return None
    img = cv2.imread(parent)
    if img is None:
        return None
    x, y, w, h = tile["tile_x"], tile["tile_y"], tile["tile_w"], tile["tile_h"]
    return img[y: y + h, x: x + w]

def _padded_upscaled_crop(
    tile_img:      np.ndarray,
    bbox:          list,          # [x1, y1, x2, y2] tile-local pixels
    pad_factor:    int   = 4,     # context padding as multiple of object size
    min_pad_px:    int   = 48,    # floor on padding regardless of object size
    min_output_px: int   = 128,   # upscale until shortest side reaches this
) -> np.ndarray:
    """
    Return a context-padded, upscaled crop centred on bbox.

    Padding gives the VLM surrounding scene context so it can make a
    meaningful decision about a small object. The object bbox is drawn
    as a 1px green rectangle so the VLM knows exactly what to evaluate.
    Upscaling with LANCZOS4 avoids pixelation artefacts on tiny crops.
    """
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    th, tw = tile_img.shape[:2]

    pad  = max(min_pad_px, bw * pad_factor, bh * pad_factor)
    cx1  = max(0, x1 - pad)
    cy1  = max(0, y1 - pad)
    cx2  = min(tw, x2 + pad)
    cy2  = min(th, y2 + pad)
    crop = tile_img[cy1:cy2, cx1:cx2].copy()

    # Mark the object in crop-local coordinates
    ox, oy = x1 - cx1, y1 - cy1
    cv2.rectangle(crop, (ox, oy), (ox + bw, oy + bh), (74, 222, 128), 1)

    # Upscale so VLM sees a reasonably sized image
    ch, cw = crop.shape[:2]
    if min(ch, cw) < min_output_px:
        scale = min_output_px / min(ch, cw)
        crop  = cv2.resize(
            crop,
            (int(cw * scale), int(ch * scale)),
            interpolation=cv2.INTER_LANCZOS4,
        )
    return crop
 
def _m_per_deg_lon(lat: float) -> float:
    return 111_320.0 * math.cos(math.radians(lat))

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Detector
# ─────────────────────────────────────────────────────────────────────────────

def _parse_detector_output(output, tile):
    """
    Parse Grounding DINO structured output.

    Confirmed format (from live run):
      output["detections"] = [
          {"bbox": [x1, y1, x2, y2], "confidence": 0.83, "label": "cow"},
          ...
      ]
    bbox coordinates are absolute pixels in the tile (not normalised 0-1).
    """
    if not output or not isinstance(output, dict):
        logger.debug("Detector tile(%d,%d): empty/non-dict output",
                     tile.get("tile_x", 0), tile.get("tile_y", 0))
        return []

    raw_dets = output.get("detections", [])
    if not raw_dets:
        return []

    tx, ty = tile["tile_x"], tile["tile_y"]
    tw, th = tile["tile_w"], tile["tile_h"]
    dets   = []

    for item in raw_dets:
        try:
            label = str(item.get("label", "object"))
            score = float(item.get("confidence", 0.0))
            box   = item.get("bbox", [])   # [x1, y1, x2, y2] absolute pixels

            if not box or len(box) != 4:
                continue

            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

            # Safety: if values look normalised (all <= 1.0), scale to tile dims
            if max(x1, y1, x2, y2) <= 1:
                x1 = int(x1 * tw); y1 = int(y1 * th)
                x2 = int(x2 * tw); y2 = int(y2 * th)

            if x2 <= x1 or y2 <= y1:
                continue

            dets.append(Detection(
                det_id      = uuid.uuid4().hex[:10],
                parent_path = tile["parent_path"],
                tile_x      = tx, tile_y = ty,
                tile_w      = tw, tile_h  = th,
                bbox_tile   = [x1, y1, x2, y2],
                bbox_frame  = [tx+x1, ty+y1, tx+x2, ty+y2],
                label       = label,
                confidence  = score,
                fp_nw_lat   = tile.get("fp_nw_lat", 0.0),
                fp_nw_lon   = tile.get("fp_nw_lon", 0.0),
                fp_ne_lat   = tile.get("fp_ne_lat", 0.0),
                fp_ne_lon   = tile.get("fp_ne_lon", 0.0),
                fp_se_lat   = tile.get("fp_se_lat", 0.0),
                fp_se_lon   = tile.get("fp_se_lon", 0.0),
                fp_sw_lat   = tile.get("fp_sw_lat", 0.0),
                fp_sw_lon   = tile.get("fp_sw_lon", 0.0),
                geo_tiles   = tile.get("_geo_tiles"),
            ))
        except Exception as exc:
            logger.debug("Bad detection item %s: %s", item, exc)

    return dets


# ── Replicate throttling ─────────────────────────────────────────────────────
# Replicate's client retries 429s only for GET-like requests; creating a prediction is a
# POST, so a throttled tile used to come back as "no detections". All detector threads
# share one "throttled until" time: after a 429 every thread waits it out before sending.
_throttle_lock  = threading.Lock()
_throttle_until = 0.0          # time.monotonic() before which no request is sent


def _retryable_wait(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying `exc`, or None when it is not worth retrying."""
    status = getattr(exc, "status", None)
    text   = f"{getattr(exc, 'detail', '') or ''} {exc}"
    if status is None:
        m = re.search(r"status:\s*(\d{3})", text)
        status = int(m.group(1)) if m else None
    if status != 429 and not (status and 500 <= status < 600):
        return None
    m = re.search(r"resets in ~?\s*(\d+(?:\.\d+)?)\s*s", text)
    wait = float(m.group(1)) + 1.0 if m else settings.DETECTOR_RETRY_WAIT_S * (2 ** attempt)
    return min(wait, settings.DETECTOR_RETRY_MAX_WAIT_S)


def _wait_while_throttled() -> None:
    while True:
        with _throttle_lock:
            wait = _throttle_until - time.monotonic()
        if wait <= 0:
            return
        time.sleep(wait)


def _note_throttled(wait_s: float) -> None:
    global _throttle_until
    with _throttle_lock:
        _throttle_until = max(_throttle_until, time.monotonic() + wait_s)


def _run_detector_on_tile(tile, query_str, box_threshold, client, model_version,
                          abandoned: threading.Event | None = None):
    """Run Grounding DINO on one tile via client.run() (handles upload + poll).
    Retries throttled (429) and server-error (5xx) requests; see _retryable_wait."""
    tile_img = _load_tile_img(tile)
    if tile_img is None:
        return []
    ok, buf = cv2.imencode(".jpg", tile_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return []
    tx, ty = tile.get("tile_x", 0), tile.get("tile_y", 0)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    try:
        tmp.write(buf.tobytes())
        tmp.close()
        max_retries = settings.DETECTOR_MAX_RETRIES
        for attempt in range(max_retries + 1):
            _wait_while_throttled()
            if abandoned is not None and abandoned.is_set():
                return []                 # the detector stage gave up on this batch
            try:
                with open(tmp.name, "rb") as fh:
                    output = client.run(
                        model_version,
                        input={
                            "image":          fh,
                            "query":          query_str,
                            "box_threshold":  box_threshold,
                            "text_threshold": box_threshold,
                        },
                    )
                return _parse_detector_output(output, tile)
            except Exception as exc:
                wait = _retryable_wait(exc, attempt)
                if wait is None or attempt == max_retries:
                    logger.warning(
                        "Detector failed tile(%d,%d)%s: %s", tx, ty,
                        f" after {attempt} retries" if attempt else "", exc,
                    )
                    return []
                _note_throttled(wait)
                logger.info("Detector throttled tile(%d,%d) — retry %d/%d in %.0f s",
                            tx, ty, attempt + 1, max_retries, wait)
        return []
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _tile_from_frame(frame: np.ndarray, tile: dict):
    x, y, w, h = tile["tile_x"], tile["tile_y"], tile["tile_w"], tile["tile_h"]
    return frame[y: y + h, x: x + w]


def run_local_detector_stage(tiles, classes, confidence):
    """Stage 1 with the local detector (ai/detectors.py), one call per input.

    Inputs are processed in order; each parent frame is read from disk once.
    Returns Detection objects with tile-local and frame boxes, like the
    Grounding DINO path.
    """
    from ai.detectors import get_detector
    det = get_detector()
    raw: list = []
    frame_cache: dict[str, np.ndarray | None] = {}
    t0 = time.perf_counter()
    for tile in tiles:
        parent = tile.get("parent_path", "")
        if parent not in frame_cache:
            frame_cache.clear()                     # tiles come grouped by frame
            frame_cache[parent] = cv2.imread(parent) if parent and Path(parent).exists() else None
        frame = frame_cache[parent]
        if frame is None:
            continue
        img = _tile_from_frame(frame, tile)
        boxes = det.detect(img, classes, threshold=confidence)
        out = {"detections": [{"bbox": b["bbox"], "confidence": b["score"], "label": b["label"]}
                              for b in boxes]}
        dets = _parse_detector_output(out, tile)
        if dets:
            logger.debug("Detector | %s tile(%d,%d %dx%d) -> %d det(s) in %.0f ms",
                        Path(parent).name, tile.get("tile_x", 0), tile.get("tile_y", 0),
                        tile.get("tile_w", 0), tile.get("tile_h", 0), len(dets), det.last_ms)
        raw.extend(dets)
    logger.debug("Detector stage (%s): %d input(s) -> %d raw detection(s) in %.1f s | classes=%s thr=%.2f",
                det.name, len(tiles), len(raw), time.perf_counter() - t0, classes, confidence)
    return raw


def run_detector_stage(tiles, classes, confidence, api_key, model_version, timeout_s=180):
    """
    Run Grounding DINO on all tiles in parallel using ThreadPoolExecutor.

    Uses client.run() (not predictions.create) because client.run() handles
    file upload to Replicate's file store automatically. predictions.create()
    requires a URL, not a file handle, and fails with NoneType on file objects.

    Input fields (Grounding DINO schema):
      image          — tile image file object
      query          — comma-separated class names: "cow, horse, sheep"
      box_threshold  — detection confidence threshold
      text_threshold — text matching threshold (same value as box_threshold)
    """
    if getattr(settings, "OD_DETECTOR", "omdet") == "omdet":
        return run_local_detector_stage(tiles, classes, confidence)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from concurrent.futures import TimeoutError as FuturesTimeout
    import replicate

    if not api_key:
        logger.warning("REPLICATE_API_KEY not set — detector stage skipped")
        return []

    client    = replicate.Client(api_token=api_key)
    query_str = ", ".join(classes)   # Grounding DINO: comma-separated

    logger.info(
        "Detector stage | %d tiles | query='%s' | threshold=%.3f",
        len(tiles), query_str, confidence,
    )

    raw = []
    pool      = ThreadPoolExecutor(max_workers=8)
    abandoned = threading.Event()
    futures = {
        pool.submit(
            _run_detector_on_tile,
            tile, query_str, confidence, client, model_version, abandoned,
        ): tile
        for tile in tiles
    }
    done = 0
    try:
        for future in as_completed(futures, timeout=timeout_s):
            done += 1
            tile = futures[future]
            try:
                dets = future.result()
                if dets:
                    logger.info(
                        "Detector | %s tile(%d,%d) → %d det(s)",
                        Path(tile.get("parent_path", "")).name,
                        tile.get("tile_x", 0), tile.get("tile_y", 0),
                        len(dets),
                    )
                raw.extend(dets)
            except Exception as exc:
                logger.warning("Tile future failed: %s", exc)
    except FuturesTimeout:
        # e.g. throttled retries took longer than DETECTOR_TIMEOUT_S: keep what finished
        logger.warning("Detector stage timed out after %d s — %d of %d tile(s) not done",
                       timeout_s, len(futures) - done, len(futures))
    finally:
        abandoned.set()
        pool.shutdown(wait=False, cancel_futures=True)

    logger.info("Detector stage: %d raw detection(s)", len(raw))
    return raw


def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter       = (ix2 - ix1) * (iy2 - iy1)
    area_a      = (a[2] - a[0]) * (a[3] - a[1])
    area_b      = (b[2] - b[0]) * (b[3] - b[1])
    standard    = inter / max(1, area_a + area_b - inter)
    # Containment: if the SMALLER box is almost entirely inside the LARGER
    # box they represent the same object on an overlapping tile boundary.
    # Standard IoU misses this when one box is much smaller than the other.
    containment = inter / max(1, min(area_a, area_b))
    return max(standard, containment)


def _nms_frame(dets, iou_threshold):
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
    kept, suppressed = [], set()
    for i, d in enumerate(dets):
        if i in suppressed:
            continue
        kept.append(d)
        for j in range(i + 1, len(dets)):
            if j not in suppressed and _iou(d.bbox_frame, dets[j].bbox_frame) > iou_threshold:
                suppressed.add(j)
    return kept


def cross_tile_nms(raw, iou_threshold=0.50):
    by_frame = defaultdict(list)
    for d in raw:
        by_frame[d.parent_path].append(d)
    kept = []
    for fp, dets in by_frame.items():
        after = _nms_frame(dets, iou_threshold)
        if len(dets) != len(after):
            logger.debug("NMS | %s: %d → %d", Path(fp).name, len(dets), len(after))
        kept.extend(after)
    logger.debug("NMS: %d → %d", len(raw), len(kept))
    return kept


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — SAM refinement + shape filter
# ─────────────────────────────────────────────────────────────────────────────

def _fill_ratio(mask, bbox):
    x1, y1, x2, y2 = bbox
    bbox_area = max(1, (x2 - x1) * (y2 - y1))
    return float(mask[y1:y2, x1:x2].sum()) / bbox_area


def _shape_ok(mask, bbox, priors):
    """
    With center-point SAM, masks are smaller than GDINO bboxes.
    The only reliable check: is the mask actually inside the bbox?
    (Rules out background masks that cover most of the tile.)
    """
    h, w = mask.shape
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w)); x2 = max(x1+1, min(x2, w))
    y1 = max(0, min(y1, h)); y2 = max(y1+1, min(y2, h))

    mask_total  = int(mask.sum())
    if mask_total == 0:
        return False

    # Containment: what fraction of the SAM mask lies inside the GDINO bbox?
    overlap = int(mask[y1:y2, x1:x2].sum())
    containment = overlap / mask_total

    # Background masks extend all over the tile → low containment in any single bbox
    if containment < 0.15:
        logger.info("Shape reject CONTAINMENT: %.2f (mask outside bbox)", containment)
        return False

    return True


def sam_refine_stage(candidates, priors, actual_alt_m, sam_segmentor):

    # If no SAM segmentor available, skip refinement and shape filtering steps
    if sam_segmentor is None:
        # Fast path: just cut bbox crops, no API calls
        for det in candidates:
            tile_img = _load_tile_img({
                "parent_path": det.parent_path,
                "tile_x": det.tile_x, "tile_y": det.tile_y,
                "tile_w": det.tile_w, "tile_h": det.tile_h,
            })
            if tile_img is not None:
                x1, y1, x2, y2 = [max(0, v) for v in det.bbox_tile]
                det.masked_crop = tile_img[y1:y2, x1:x2].copy()
        return candidates   # no filtering without SAM

    from ai.intent import scale_shape_priors
    scaled        = scale_shape_priors(priors, actual_alt_m)
    logger.info("Scaled ShapePriors at %.0fm: area=[%d,%d] fill=[%.2f,%.2f] aspect=[%.2f,%.2f]",
            actual_alt_m,
            scaled.min_area_px, scaled.max_area_px,
            scaled.min_fill, scaled.max_fill,
            scaled.min_aspect, scaled.max_aspect)
    
    sam_available = sam_segmentor is not None and hasattr(sam_segmentor, "predict_box")
    
    if not sam_available:
        if sam_segmentor is None:
            reason = "segmentor is None — check REPLICATE_API_KEY and SAM_REPLICATE_MODEL in config"
        else:
            reason = "predict_box method missing — segmentor.py needs update"
        logger.info("SAM unavailable (%s) — bbox crops used directly", reason)

    refined = []
    for det in candidates:
        tile_rec = {
            "parent_path": det.parent_path,
            "tile_x": det.tile_x, "tile_y": det.tile_y,
            "tile_w": det.tile_w, "tile_h": det.tile_h,
        }
        tile_img = _load_tile_img(tile_rec)
        if tile_img is None:
            continue
        x1, y1, x2, y2 = det.bbox_tile
        h_t, w_t = tile_img.shape[:2]
        x1 = max(0, min(x1, w_t - 1)); x2 = max(x1 + 1, min(x2, w_t))
        y1 = max(0, min(y1, h_t - 1)); y2 = max(y1 + 1, min(y2, h_t))
        bbox = [x1, y1, x2, y2]

        if sam_available:
            try:
                mask = sam_segmentor.predict_box(tile_img, bbox)
            except Exception as exc:
                logger.debug("SAM failed: %s", exc)
                mask = None
            if mask is not None:
                if not _shape_ok(mask, bbox, scaled):
                    logger.info("Shape filter rejected %s in %s",
                                det.label, Path(det.parent_path).name)
                    continue
                mc = tile_img.copy()
                mc[~mask] = [128, 128, 128]
                det.mask        = mask
                det.masked_crop = mc[y1:y2, x1:x2]
                det.mask_area   = int(mask.sum())
                det.fill_ratio  = _fill_ratio(mask, bbox)
            else:
                det.masked_crop = tile_img[y1:y2, x1:x2].copy()
        else:
            det.masked_crop = tile_img[y1:y2, x1:x2].copy()

        refined.append(det)

    logger.info("SAM: %d → %d", len(candidates), len(refined))
    return refined


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — VLM verification
# ─────────────────────────────────────────────────────────────────────────────

def vlm_verify_stage(candidates, params, original_query, analyst):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from collections import defaultdict

    # Group candidates by (parent_path, tile_x, tile_y) — same tile
    tile_groups: dict[tuple, list[Detection]] = defaultdict(list)
    for det in candidates:
        key = (det.parent_path, det.tile_x, det.tile_y)
        tile_groups[key].append(det)

    logger.info("VLM batch: %d candidates across %d tiles",
                len(candidates), len(tile_groups))

    def _verify_tile(tile_key, tile_dets):
        parent, tx, ty = tile_key
        tile_rec = {
            "parent_path": parent,
            "tile_x": tx, "tile_y": ty,
            "tile_w": tile_dets[0].tile_w,
            "tile_h": tile_dets[0].tile_h,
        }
        tile_img = _load_tile_img(tile_rec)
        if tile_img is None:
            return []

        batch_input = [
            {"label": d.label, "bbox": d.bbox_tile, "confidence": d.confidence}
            for d in tile_dets
        ]
        _guidance = getattr(settings, "VLM_CONFIRMATION_GUIDANCE", {}).get(
            getattr(params, "expected_difficulty", "medium"), {}
        )
        results = analyst.verify_detections_batch(
            tile_img              = tile_img,
            detections            = batch_input,
            criteria              = params.vlm_verification_criteria,
            report_fields         = params.vlm_reporting_fields,
            original_query        = original_query,
            colour_hint           = params.colour_hint,
            size_qualifier        = params.size_qualifier,
            caution_confirm_below = _guidance.get("caution_confirm_below"),
            caution_reject_above  = _guidance.get("caution_reject_above"),
        )
        confirmed = []
        for det, result in zip(tile_dets, results):
            if result.get("confirmed"):
                det.confirmed = True
                det.canonical_label = getattr(params, "canonical_label", "") or det.label
                det.vlm_report = result.get("report", {})
                det.vlm_confidence = float(result.get("confidence", 0.0))
                det.vlm_reason     = result.get("reason", "")
                # Prefer VLM's own label over GDINO's; fall back to GDINO label
                vlm_label = result.get("detected_label", "").strip()
                if vlm_label:
                    det.label = vlm_label
                confirmed.append(det)
                logger.info("VLM confirmed %s in %s tile(%d,%d)",
                            det.label, Path(parent).name, tx, ty)
            else:
                reason = result.get("reason", "")
                det.vlm_confidence = float(result.get("confidence", 0.0))
                det.vlm_reason     = reason
                logger.info("VLM rejected %s in %s tile(%d,%d): %s",
                            det.label, Path(parent).name, tx, ty, reason)
                # Save rejected crop for debugging
                try:
                    paths = _state.get("mission_paths")
                    if paths and det.masked_crop is not None:
                        rej_dir = Path(paths.detections) / "rejected"
                        rej_dir.mkdir(parents=True, exist_ok=True)
                        safe  = det.label.replace(" ", "_")[:20]
                        v_str = f"{det.vlm_confidence:.2f}"
                        g_str = f"{det.confidence:.2f}"
                        fname = f"{safe}_{v_str}_{g_str}_{det.det_id[:8]}.jpg"
                        debug_crop = _padded_upscaled_crop(tile_img, det.bbox_tile)
                        cv2.imwrite(str(rej_dir / fname), debug_crop)
                except Exception:
                    pass
        return confirmed

    confirmed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_verify_tile, key, dets): key
            for key, dets in tile_groups.items()
        }
        for future in as_completed(futures):
            confirmed.extend(future.result())

    logger.info("VLM: %d candidates → %d confirmed", len(candidates), len(confirmed))
    return confirmed

# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — Geo-location
# ─────────────────────────────────────────────────────────────────────────────

def _bilinear(nw, ne, sw, se, u, v):
    top_lat = nw[0] + u * (ne[0] - nw[0])
    top_lon = nw[1] + u * (ne[1] - nw[1])
    bot_lat = sw[0] + u * (se[0] - sw[0])
    bot_lon = sw[1] + u * (se[1] - sw[1])
    return (top_lat + v * (bot_lat - top_lat),
            top_lon + v * (bot_lon - top_lon))


def _local_en(lat, lon, lat0, lon0):
    return ((lon - lon0) * _m_per_deg_lon(lat0), (lat - lat0) * _M_PER_DEG_LAT)


def footprint_homography(tile: dict):
    """Homography from tile pixels to local east/north metres (origin at the nw corner),
    or None when the footprint is degenerate.

    The four footprint corners are the ground points of the tile's pixel corners
    (drongo projection at ingestion).  On flat ground the pixel -> ground map of a
    pinhole camera is exactly a plane homography, so four corners fix it; bilinear
    interpolation is exact only for a nadir view and bends oblique frames.
    """
    tw, th = max(1, int(tile["tile_w"])), max(1, int(tile["tile_h"]))
    lat0, lon0 = tile["fp_nw_lat"], tile["fp_nw_lon"]
    corners = [(tile["fp_nw_lat"], tile["fp_nw_lon"]), (tile["fp_ne_lat"], tile["fp_ne_lon"]),
               (tile["fp_se_lat"], tile["fp_se_lon"]), (tile["fp_sw_lat"], tile["fp_sw_lon"])]
    dst = np.float32([_local_en(la, lo, lat0, lon0) for la, lo in corners])
    if not np.all(np.isfinite(dst)):
        return None
    a, b = dst[2] - dst[0], dst[3] - dst[1]
    area = 0.5 * abs(float(a[0] * b[1] - a[1] * b[0]))
    if area < 1e-3:                       # collapsed footprint (no ground in range)
        return None
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    try:
        return cv2.getPerspectiveTransform(src, dst), lat0, lon0
    except cv2.error:
        return None


def pixel_to_geo(tile: dict, u: float, v: float) -> tuple[float, float]:
    """(lat, lon) of tile pixel (u, v): plane homography, bilinear as the fallback."""
    hom = footprint_homography(tile)
    if hom is not None:
        H, lat0, lon0 = hom
        p = H @ np.array([u, v, 1.0])
        if abs(p[2]) > 1e-12:
            e, n = p[0] / p[2], p[1] / p[2]
            return lat0 + n / _M_PER_DEG_LAT, lon0 + e / _m_per_deg_lon(lat0)
    tw, th = max(1, tile["tile_w"]), max(1, tile["tile_h"])
    return _bilinear(
        (tile["fp_nw_lat"], tile["fp_nw_lon"]), (tile["fp_ne_lat"], tile["fp_ne_lon"]),
        (tile["fp_sw_lat"], tile["fp_sw_lon"]), (tile["fp_se_lat"], tile["fp_se_lon"]),
        max(0.0, min(1.0, u / tw)), max(0.0, min(1.0, v / th)),
    )


def _geolocate_via_tiles(det, u: float, v: float):
    """Frame-mode box in a frame indexed as tiles: use the tile that contains it
    (nearest tile centre among those with a usable footprint)."""
    fx, fy = det.tile_x + u, det.tile_y + v
    best, best_d = None, float("inf")
    for t in det.geo_tiles:
        x1, y1 = int(t["tile_x"]), int(t["tile_y"])
        x2, y2 = x1 + int(t["tile_w"]), y1 + int(t["tile_h"])
        if not (x1 <= fx <= x2 and y1 <= fy <= y2) or footprint_homography(t) is None:
            continue
        d = (fx - (x1 + x2) / 2) ** 2 + (fy - (y1 + y2) / 2) ** 2
        if d < best_d:
            best, best_d = t, d
    if best is None:
        return None
    return pixel_to_geo(best, fx - int(best["tile_x"]), fy - int(best["tile_y"]))


def geolocate_detection(det):
    if det.mask is not None:
        ys, xs = np.where(det.mask)
        if len(xs):
            u, v = float(xs.mean()), float(ys.mean())
        else:
            u = (det.bbox_tile[0] + det.bbox_tile[2]) / 2
            v = (det.bbox_tile[1] + det.bbox_tile[3]) / 2
    else:
        u = (det.bbox_tile[0] + det.bbox_tile[2]) / 2
        v = (det.bbox_tile[1] + det.bbox_tile[3]) / 2
    tile = {
        "tile_w": det.tile_w, "tile_h": det.tile_h,
        "fp_nw_lat": det.fp_nw_lat, "fp_nw_lon": det.fp_nw_lon,
        "fp_ne_lat": det.fp_ne_lat, "fp_ne_lon": det.fp_ne_lon,
        "fp_se_lat": det.fp_se_lat, "fp_se_lon": det.fp_se_lon,
        "fp_sw_lat": det.fp_sw_lat, "fp_sw_lon": det.fp_sw_lon,
    }
    u = max(0.0, min(float(det.tile_w), u))
    v = max(0.0, min(float(det.tile_h), v))
    if det.geo_tiles:
        ll = _geolocate_via_tiles(det, u, v)
        if ll is not None:
            return ll
    return pixel_to_geo(tile, u, v)


def geolocate_stage(confirmed):
    for det in confirmed:
        det.lat, det.lon = geolocate_detection(det)
    return confirmed


# ─────────────────────────────────────────────────────────────────────────────
# Stage 6 — Tracking
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _TrackState:
    """
    Internal mutable state for one live track.
    Converted to the public Track at the end of track_stage().
    """
    track_id : str
    label    : str
    color    : str
    dets     : list        # Detection objects in time order
    last_lat : float
    last_lon : float
    last_ts  : float       # milliseconds
 
    # Velocity in degrees/second (updated via EMA after each association)
    vel_lat  : float = 0.0
    vel_lon  : float = 0.0

    # Appearance: running colour signature and the ground areas seen (m²)
    hist     : object = None
    areas    : list   = field(default_factory=list)
 
    # ── Prediction ────────────────────────────────────────────────────────────
    def predict(self, ts_ms: float) -> tuple[float, float]:
        """Constant-velocity position prediction at timestamp ts_ms; beyond the gap
        limit the last position (a stale track is only matched where it was seen)."""
        dt = (ts_ms - self.last_ts) / 1000.0
        if abs(dt) > _max_gap_s():
            return self.last_lat, self.last_lon
        return (
            self.last_lat + self.vel_lat * dt,
            self.last_lon + self.vel_lon * dt,
        )
 
    # ── Adaptive association gate ──────────────────────────────────────────────
    def gate_m(self, dt_s: float) -> float:
        """
        Returns the maximum acceptable distance (metres) between the predicted
        position and a candidate detection.
 
        Cold-start (< 2 hits): use MAX_COLD_SPEED to cover the first interval
            regardless of direction, since velocity is unknown.
        Warm (≥ 2 hits): scale the gate with the estimated speed + 50% margin.
        """
        # Beyond the gap limit a motion prediction means nothing: a car could be
        # anywhere within MAX_COLD_SPEED x dt (2 km after 70 s), so any car would
        # match.  Then only "still at the same place" (a parked object) associates.
        if abs(dt_s) > _max_gap_s():
            return _STATIC_GATE_M
        if len(self.dets) < 2:
            return _STATIC_GATE_M + _MAX_COLD_SPEED * abs(dt_s)
        speed = math.hypot(
            self.vel_lat * _M_PER_DEG_LAT,
            self.vel_lon * _m_per_deg_lon(self.last_lat),
        )  # m/s
        return _STATIC_GATE_M + speed * abs(dt_s) * 1.5
 
    # ── Update after a successful association ──────────────────────────────────
    def update(self, det, ts_ms: float) -> None:
        dt = (ts_ms - self.last_ts) / 1000.0
        if dt > 0:
            new_vl = (det.lat - self.last_lat) / dt
            new_vn = (det.lon - self.last_lon) / dt
            # Exponential moving average — dampens outlier jumps
            self.vel_lat = _VEL_ALPHA * new_vl + (1 - _VEL_ALPHA) * self.vel_lat
            self.vel_lon = _VEL_ALPHA * new_vn + (1 - _VEL_ALPHA) * self.vel_lon
        self.last_lat = det.lat
        self.last_lon = det.lon
        self.last_ts  = ts_ms
        self.dets.append(det)
        self.add_appearance(det)

    def add_appearance(self, det) -> None:
        if not getattr(settings, "TRACK_APPEARANCE", True):
            return
        h = _colour_hist(det)
        if h is not None:
            self.hist = h if self.hist is None else 0.5 * self.hist + 0.5 * h
        a = _ground_area_m2(det)
        if a:
            self.areas.append(a)

    @property
    def area_m2(self) -> float | None:
        return float(np.median(self.areas)) if self.areas else None
 
    # ── Estimated ground speed ─────────────────────────────────────────────────
    @property
    def speed_ms(self) -> float:
        return math.hypot(
            self.vel_lat * _M_PER_DEG_LAT,
            self.vel_lon * _m_per_deg_lon(self.last_lat),
        )
 
 
# ── Appearance cues ───────────────────────────────────────────────────────────
# Computed once per detection and cached on it: track_stage() re-runs over the
# whole session history after every streamed frame.

_IMG_CACHE: dict = {}          # parent_path → BGR image (last few frames only)


def _frame_image(path: str):
    img = _IMG_CACHE.get(path)
    if img is None:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        if len(_IMG_CACHE) >= 4:
            _IMG_CACHE.pop(next(iter(_IMG_CACHE)))
        _IMG_CACHE[path] = img
    return img


def _colour_hist(det):
    """Colour signature of the box's inner part (the outer 15 % on each side is
    mostly road): [share of bright pixels (L>200), share of dark pixels (L<70),
    median a, median b] in OpenCV Lab.  None when the frame image is gone.

    Lightness shares rather than a full histogram: on drone footage the same car
    changes a lot with sun and viewing angle (a dark roof in sunlight reads grey),
    but a white or silver car keeps a large share of very bright pixels and a dark
    one almost none.  Median a/b separates coloured cars (red, blue) and grass."""
    if hasattr(det, "_hist"):
        return det._hist
    h = None
    img = _frame_image(det.parent_path)
    if img is not None and det.bbox_frame:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_frame)
        H, W = img.shape[:2]
        dx, dy = (x2 - x1) * 0.15, (y2 - y1) * 0.15
        x1, x2 = max(0, int(x1 + dx)), min(W, int(x2 - dx))
        y1, y2 = max(0, int(y1 + dy)), min(H, int(y2 - dy))
        if x2 - x1 >= 3 and y2 - y1 >= 3:
            lab = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).reshape(-1, 3)
            L = lab[:, 0]
            h = np.array([(L > 200).mean(), (L < 70).mean(),
                          float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))],
                         dtype=np.float32)
    det._hist = h
    return h


def _colour_dist(a, b) -> float:
    """0 = same look; about 0.5 already differs; white vs dark is above 0.6."""
    return float(2.0 * abs(a[0] - b[0]) + 0.5 * abs(a[1] - b[1])
                 + (abs(a[2] - b[2]) + abs(a[3] - b[3])) / 40.0)


def _ground_area_m2(det):
    """Ground area of the box (m²) from its four corners on the frame footprint.
    None when there is no footprint or the box touches the frame edge (cut off)."""
    if hasattr(det, "_area"):
        return det._area
    area = None
    x1, y1, x2, y2 = det.bbox_tile
    edge = 2
    if det.fp_nw_lat and det.tile_w and det.tile_h and not (
            x1 <= edge or y1 <= edge or x2 >= det.tile_w - edge or y2 >= det.tile_h - edge):
        tile = {"tile_w": det.tile_w, "tile_h": det.tile_h,
                **{k: getattr(det, k) for k in (
                    "fp_nw_lat", "fp_nw_lon", "fp_ne_lat", "fp_ne_lon",
                    "fp_se_lat", "fp_se_lon", "fp_sw_lat", "fp_sw_lon")}}
        try:
            pts = [pixel_to_geo(tile, u, v) for u, v in
                   ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
            lat0 = pts[0][0]
            xy = [((lo - pts[0][1]) * _m_per_deg_lon(lat0), (la - lat0) * _M_PER_DEG_LAT)
                  for la, lo in pts]
            a = 0.5 * abs(sum(xy[i][0] * xy[(i + 1) % 4][1] - xy[(i + 1) % 4][0] * xy[i][1]
                              for i in range(4)))
            area = a if a > 0 else None
        except Exception:
            area = None
    det._area = area
    return area


def _appearance_cost(st: "_TrackState", det):
    """(cost, allowed) of det joining st on looks alone."""
    if not getattr(settings, "TRACK_APPEARANCE", True):
        return 0.0, True
    cost = 0.0
    h = _colour_hist(det)
    if h is not None and st.hist is not None:
        cd = _colour_dist(st.hist, h)
        if cd > float(getattr(settings, "TRACK_COLOUR_MAX", 0.5)):
            return 0.0, False
        cost += float(getattr(settings, "TRACK_COLOUR_WEIGHT", 1.0)) * cd
    a, ta = _ground_area_m2(det), st.area_m2
    if a and ta:
        r = abs(math.log(a / ta))
        if r > math.log(float(getattr(settings, "TRACK_SIZE_MAX_RATIO", 2.5))):
            return 0.0, False
        cost += float(getattr(settings, "TRACK_SIZE_WEIGHT", 0.3)) * r
    return cost, True


def _frame_ts_ms(det) -> float:
    """
    Look up the sampled-frame timestamp for a detection.
 
    main.py stores {filename: timestamp_ms} in _state["frame_timestamps"]
    when video frames are extracted.  For still images with no timestamp we
    fall back to a large sentinel that preserves the file-sort order.
    """
    # Import here to avoid circular imports at module load time
    from core.app_state import _state
    name = Path(det.parent_path).name
    ts   = _state.get("frame_timestamps", {}).get(name)
    if ts is not None:
        return float(ts)
    # Still image without a video timestamp — use filename sort order as proxy.
    # All stills get ts = 0; they are grouped by parent_path anyway.
    return 0.0

# Helper for stable track ID generation across streaming updates (see docstring below)
def _stable_track_id(det) -> str:
    """
    Deterministic 8-char ID derived from the detection that ANCHORS a track
    (its earliest in temporal order).

    track_stage() processes a stable temporal sort with a single greedy
    forward pass, so the anchor of any given track never changes as later
    detections accumulate. Deriving the ID from the anchor keeps it constant
    across the per-frame rebuilds in the streaming path, instead of minting a
    fresh uuid4 on every call (which made the displayed track_id churn every
    frame and flicker the markers / detections.json keys).
    """
    key = f"{det.parent_path}|{det.tile_x},{det.tile_y}|{det.bbox_tile}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]

 
def track_stage(confirmed: list, color: str = "#4ade80") -> list:
    """
    Velocity-aware multi-object tracker (replaces the old static geo-NMS).
 
    Algorithm
    ---------
    1. Attach a timestamp to every detection from _state["frame_timestamps"].
    2. Within each label group, sort detections by timestamp.
    3. For each detection (in time order), score it against every open track:
         predicted_pos = last_pos + velocity × Δt
         dist          = haversine(predicted_pos, det_pos)
         gate          = STATIC_GATE + speed × Δt × 1.5   (warm)
                       = STATIC_GATE + MAX_COLD_SPEED × Δt  (cold-start)
       A pair is admissible when dist < gate and, with TRACK_APPEARANCE, the
       colour signature and ground size are compatible (see _appearance_cost).
       TRACK_ASSIGN=global: all detections of a frame are paired with the open
       tracks at once, minimising the sum of dist/gate + appearance cost
       (Hungarian).  TRACK_ASSIGN=greedy: each detection takes the nearest
       admissible track (the old behaviour).
    4. Unmatched detections start new tracks.
    5. After all detections are processed, convert _TrackState → Track.
 
    Why this works for moving vehicles
    -----------------------------------
    A 6 m/s car moves 60 m between 10-second samples.  On the first match
    (cold-start, velocity unknown) the gate is 5 + 30×10 = 305 m — wide enough
    to catch the car.  After the first match the velocity estimate is ~6 m/s;
    subsequent gates are 5 + 6×10×1.5 = 95 m, naturally tightening around the
    expected displacement and rejecting false positives.
 
    For stationary cars the estimated velocity → 0 so the gate collapses to
    the original 5 m threshold — no regression for the parked-vehicle case.
    """
    if not confirmed:
        return []
 
    # Import here to avoid circular-import issues at module level
    from core.geo import haversine_m
 
    # Attach timestamps; detections from the same frame share the same ts
    for det in confirmed:
        det._ts_ms = _frame_ts_ms(det)

    by_label: dict[str, list] = defaultdict(list)
    for det in confirmed:
        group_key = (det.canonical_label or det.label).lower()
        by_label[group_key].append(det)

    all_tracks: list = []
    assign = str(getattr(settings, "TRACK_ASSIGN", "global")).lower()
 
    for label, dets in by_label.items():
        # Process in temporal order so velocity estimates are causal
        dets.sort(key=lambda d: (d._ts_ms, d.parent_path))
 
        open_tracks: list[_TrackState] = []

        def _new_track(det, ts):
            st = _TrackState(
                track_id = _stable_track_id(det),
                label    = label,
                color    = color,
                dets     = [det],
                last_lat = det.lat,
                last_lon = det.lon,
                last_ts  = ts,
            )
            st.add_appearance(det)
            det.track_id = st.track_id
            open_tracks.append(st)

        def _pair(st, det, ts):
            """(cost, distance) of det joining st, or None when it may not."""
            # A track already holding a detection from this frame is a different object
            if any(h.parent_path == det.parent_path for h in st.dets):
                return None
            dt_s = (ts - st.last_ts) / 1000.0
            pred_lat, pred_lon = st.predict(ts)
            dist = haversine_m(pred_lat, pred_lon, det.lat, det.lon)
            gate = st.gate_m(dt_s)
            if dist >= gate:
                return None
            look, ok = _appearance_cost(st, det)
            if not ok:
                return None
            return dist / gate + look, dist

        if assign == "greedy":
            # One detection at a time takes the nearest admissible track.
            for det in dets:
                ts = det._ts_ms
                best_st, best_dist = None, float("inf")
                for st in open_tracks:
                    pr = _pair(st, det, ts)
                    if pr is not None and pr[1] < best_dist:
                        best_st, best_dist = st, pr[1]
                if best_st is not None:
                    best_st.update(det, ts)
                    det.track_id = best_st.track_id
                else:
                    _new_track(det, ts)
        else:
            # Each frame's detections are matched to the open tracks together:
            # the pairing with the least total cost (normalised distance plus
            # appearance), so the first detection cannot take a track that fits
            # another one better.
            from scipy.optimize import linear_sum_assignment
            frames: dict = defaultdict(list)
            for det in dets:
                frames[(det._ts_ms, det.parent_path)].append(det)
            for (ts, _path), fdets in frames.items():   # dets are already in time order
                tracks = list(open_tracks)
                pairs  = {}
                if tracks:
                    BIG  = 1e6
                    cost = np.full((len(fdets), len(tracks)), BIG)
                    for i, det in enumerate(fdets):
                        for j, st in enumerate(tracks):
                            pr = _pair(st, det, ts)
                            if pr is not None:
                                cost[i, j] = pr[0]
                    for i, j in zip(*linear_sum_assignment(cost)):
                        if cost[i, j] < BIG:
                            pairs[i] = tracks[j]
                for i, det in enumerate(fdets):
                    st = pairs.get(i)
                    if st is not None:
                        st.update(det, ts)
                        det.track_id = st.track_id
                    else:
                        _new_track(det, ts)

        # Convert _TrackState → public Track dataclass (API unchanged)
        for st in open_tracks:
            # Import the Track class from the same module
            t = Track(
                track_id   = st.track_id,
                detections = st.dets,
                label      = label,
                color      = color,
            )
            # Attach velocity metadata for logging / future use
            t._speed_ms = st.speed_ms
            all_tracks.append(t)
 
    logger.debug(
        "Tracking: %d confirmed → %d track(s)",
        len(confirmed), len(all_tracks),
    )
    for t in all_tracks:
        n = len(t.detections)
        spd = getattr(t, "_speed_ms", 0.0)
        logger.debug(
            "  Track %s | %s | %d frame(s) | %.1f m/s",
            t.track_id, t.label, n, spd,
        )
 
    return all_tracks
 
 

# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 0 — detector inputs ────────────────────────────────────────────────

TILE_SIZE    = 640
TILE_OVERLAP = 64
_FP_KEYS = ("fp_nw_lat", "fp_nw_lon", "fp_ne_lat", "fp_ne_lon",
            "fp_se_lat", "fp_se_lon", "fp_sw_lat", "fp_sw_lon")


def _frame_size(rows: list[dict]) -> tuple[int, int]:
    return (max(int(r["tile_x"]) + int(r["tile_w"]) for r in rows),
            max(int(r["tile_y"]) + int(r["tile_h"]) for r in rows))


def _frame_record(rows: list[dict]) -> dict | None:
    """One record covering the whole frame, from a frame row or from its tile rows
    (corner tiles give the frame's footprint corners exactly)."""
    W, H = _frame_size(rows)
    for r in rows:
        if int(r["tile_x"]) == 0 and int(r["tile_y"]) == 0 \
                and int(r["tile_w"]) == W and int(r["tile_h"]) == H:
            return dict(r)

    def corner(px, py, key):
        for r in rows:
            x1, y1 = int(r["tile_x"]), int(r["tile_y"])
            x2, y2 = x1 + int(r["tile_w"]), y1 + int(r["tile_h"])
            if (px in (x1, x2)) and (py in (y1, y2)):
                # the tile corner that coincides with frame corner (px, py)
                k = ("n" if py == y1 else "s") + ("w" if px == x1 else "e")
                return r[f"fp_{k}_lat"], r[f"fp_{k}_lon"]
        return None

    cs = {"nw": corner(0, 0, "nw"), "ne": corner(W, 0, "ne"),
          "se": corner(W, H, "se"), "sw": corner(0, H, "sw")}
    if any(v is None for v in cs.values()):
        return None
    rec = dict(rows[0])
    rec.update(tile_x=0, tile_y=0, tile_w=W, tile_h=H, _geo_tiles=list(rows),
               image_path=f"{Path(rec['parent_path']).stem}_frame.jpg")
    for k, (la, lo) in cs.items():
        rec[f"fp_{k}_lat"], rec[f"fp_{k}_lon"] = float(la), float(lo)
    return rec


def _split_tiles(frame_rec: dict, tile_size: int = TILE_SIZE, overlap: int = TILE_OVERLAP) -> list[dict]:
    """640 px tiles of a frame record, footprints through the frame's homography."""
    W, H = int(frame_rec["tile_w"]), int(frame_rec["tile_h"])
    stride = tile_size - overlap
    out = []
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            w, h = min(tile_size, W - x), min(tile_size, H - y)
            t = dict(frame_rec)
            t.update(tile_x=x, tile_y=y, tile_w=w, tile_h=h,
                     image_path=f"{Path(frame_rec['parent_path']).stem}_t{x}_{y}.jpg")
            for k, (u, v) in {"nw": (x, y), "ne": (x + w, y), "se": (x + w, y + h),
                              "sw": (x, y + h)}.items():
                t[f"fp_{k}_lat"], t[f"fp_{k}_lon"] = pixel_to_geo(frame_rec, u, v)
            out.append(t)
    return out


def detection_inputs(rows: list[dict], mode: str | None = None) -> list[dict]:
    """Index rows -> detector inputs, grouped by frame in time order.

    frame: one input per frame (the whole frame as a single "tile", so the tile-based
           code downstream is unchanged).
    tiles: 640 px tiles; frames indexed as whole-frame rows are split here.
    Works whichever way the index was written (old missions have tile rows).
    """
    mode = (mode or getattr(settings, "OD_INPUT_MODE", "frame")).lower()
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[r["parent_path"]].append(r)
    names = sorted(by_frame, key=lambda p: (_state.get("frame_timestamps", {}).get(Path(p).name, 0.0), p))
    out: list[dict] = []
    for parent in names:
        frows = by_frame[parent]
        if mode == "frame":
            rec = _frame_record(frows)
            if rec is not None:
                out.append(rec)
            else:
                logger.warning("No whole-frame footprint for %s; using its tiles", Path(parent).name)
                out.extend(frows)
        else:
            if len(frows) == 1 and (frows[0]["tile_w"] > TILE_SIZE or frows[0]["tile_h"] > TILE_SIZE):
                out.extend(_split_tiles(frows[0]))
            else:
                out.extend(sorted(frows, key=lambda r: (r["tile_y"], r["tile_x"])))
    return out


LAST_STATS: dict = {"detect_s": 0.0, "boxes": 0, "kept": 0}   # last detect_candidates() call (trace)


def detector_threshold(params) -> float:
    """Detector score threshold: one value for OmDet, the difficulty table for Grounding DINO."""
    if getattr(settings, "OD_DETECTOR", "omdet") == "omdet":
        return float(settings.OD_CONFIDENCE)
    return float(params.object_confidence)


# ── Stages 1-4 ────────────────────────────────────────────────────────────────

def detect_candidates(tiles, params, original_query, analyst, *, api_key="", model_version="",
                      timeout_s=180, actual_alt_m=100.0, classes=None):
    """Detector -> NMS -> size filter -> (per-detection VLM) -> geolocation.

    Returns geolocated Detection objects ready for track_stage().  With
    OD_VERIFY=track every surviving box is kept (confirmed=True, VLM pending);
    the per-track VLM (ai/track_vlm.py) checks each new track afterwards.
    """
    classes   = classes or params.object_classes
    threshold = detector_threshold(params)
    verify    = getattr(settings, "OD_VERIFY", "track")

    t0 = time.perf_counter()
    raw = run_detector_stage(tiles=tiles, classes=classes, confidence=threshold,
                             api_key=api_key, model_version=model_version, timeout_s=timeout_s)
    LAST_STATS.update(detect_s=time.perf_counter() - t0, boxes=len(raw), kept=0)
    if not raw:
        return []
    _cstats.record_gdino_detections(raw)

    nms_output = cross_tile_nms(raw)
    _cstats.record_nms_result(raw, nms_output)
    candidates = [
        d for d in nms_output
        if (d.bbox_tile[2] - d.bbox_tile[0]) >= settings.DETECTION_MIN_BBOX_PX
        and (d.bbox_tile[3] - d.bbox_tile[1]) >= settings.DETECTION_MIN_BBOX_PX
    ]
    _cstats.record_size_filter(nms_output, candidates)
    LAST_STATS["kept"] = len(candidates)
    if not candidates:
        return []

    canonical = getattr(params, "canonical_label", "") or ""
    if verify == "detection":
        # Cap per tile by detector score: the remote VLM batch is the costly part
        max_per_tile = getattr(settings, "MAX_CANDIDATES_PER_TILE", 8)
        buckets: dict = defaultdict(list)
        for d in candidates:
            buckets[(d.parent_path, d.tile_x, d.tile_y)].append(d)
        candidates = []
        for b in buckets.values():
            b.sort(key=lambda x: x.confidence, reverse=True)
            candidates.extend(b[:max_per_tile])
        candidates = sam_refine_stage(candidates, getattr(params, "shape_priors", None),
                                      actual_alt_m, None)
        confirmed = vlm_verify_stage(candidates, params, original_query, analyst)
        _cstats.record_vlm_result(candidates, confirmed or [])
    else:
        for d in candidates:
            d.confirmed = True
            d.canonical_label = canonical or d.label
        confirmed = candidates

    return geolocate_stage(confirmed) if confirmed else []


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator (query + auto-analysis over the whole index)
# ─────────────────────────────────────────────────────────────────────────────

def run_detection_pipeline(
    params,
    all_tiles,
    original_query,
    analyst,
    sam_segmentor=None,
    api_key="",
    model_version="",
    timeout_s = 180,
    actual_alt_m=100.0,
    color="#4ade80",
    **_kwargs,
):
    inputs = detection_inputs(all_tiles)
    threshold = detector_threshold(params)
    logger.info(
        "Detection pipeline | query=%r | classes=%s | threshold=%.3f | %s inputs=%d | detector=%s",
        original_query, params.object_classes, threshold,
        getattr(settings, "OD_INPUT_MODE", "frame"), len(inputs),
        getattr(settings, "OD_DETECTOR", "omdet"),
    )
    if not inputs:
        logger.warning("No detector inputs — aborted")
        return []

    _cstats.start_run(original_query, threshold)
    confirmed = detect_candidates(
        inputs, params, original_query, analyst,
        api_key=api_key, model_version=model_version, timeout_s=timeout_s,
        actual_alt_m=actual_alt_m,
    )
    tracks = track_stage(confirmed, color=color) if confirmed else []
    logger.info("Pipeline: %d tracks, %d detections", len(tracks), len(confirmed))
    if _state.get("mission_paths"):
        _cstats.finalize_run(_state["mission_paths"].detections)
    return tracks
