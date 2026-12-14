"""
ai/detection_session.py  —  Shared detection-result commit logic.
==================================================================
Single source of truth for code that was duplicated across three paths in main.py:
  • /query route               (query path)
  • _ingest_background          (auto-analysis)
  • _stream_on_frame_telem /
    _bg_detect_callback         (streaming paths)

Public API
----------
collect_img_urls(track)                        annotate + cache tile crops
build_detection_record(track, color)           canonical _state["detections"] entry
commit_tracks(tracks, color, *, replace)       write tracks → state, return det_ids
flush_to_map(new_det_ids, tracks, color)       recenter + save tracks + rebuild map
pipeline_call_kwargs(color, actual_alt_m)      centralised settings access
stream_detect_and_commit(...)                  stages 1-5 + accumulate + track + commit

Import hierarchy — no upward imports:
    main.py
      └─ detection_session.py
           ├─ ai/detection_pipeline.py
           ├─ core/services.py
           └─ core/app_state.py
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from config import settings

logger = logging.getLogger("TAE.DetectionSession")


# ─────────────────────────────────────────────────────────────────────────────
# View window (frame mode)
# ─────────────────────────────────────────────────────────────────────────────

def view_window(det) -> tuple[dict, list]:
    """The image region shown for a detection and its box inside that region.

    In tiles mode this is the tile.  In frame mode the "tile" is the whole frame,
    too large to show a small object, so a window of OD_VIEW_WINDOW_PX (or the box
    plus margin, if larger) centred on the box is used, clamped to the frame.
    """
    win = int(getattr(settings, "OD_VIEW_WINDOW_PX", 640))
    tx, ty, tw, th = det.tile_x, det.tile_y, det.tile_w, det.tile_h
    x1, y1, x2, y2 = det.bbox_tile
    if tw <= win and th <= win:
        return ({"parent_path": det.parent_path, "tile_x": tx, "tile_y": ty,
                 "tile_w": tw, "tile_h": th}, list(det.bbox_tile))
    side_w = min(tw, max(win, int((x2 - x1) * 1.5)))
    side_h = min(th, max(win, int((y2 - y1) * 1.5)))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    wx = max(0, min(tw - side_w, cx - side_w // 2))
    wy = max(0, min(th - side_h, cy - side_h // 2))
    view = {"parent_path": det.parent_path, "tile_x": tx + wx, "tile_y": ty + wy,
            "tile_w": side_w, "tile_h": side_h}
    return view, [x1 - wx, y1 - wy, x2 - wx, y2 - wy]


# ─────────────────────────────────────────────────────────────────────────────
# Image URL collection
# ─────────────────────────────────────────────────────────────────────────────

def collect_img_urls(track) -> list[str]:
    """
    Annotate and cache tile crops for every detection in a track.

    Uses _state["det_crops"] (id(det) → disk_path) to skip detections that
    have already been annotated in this session.  _annotate_and_save returns
    (url, disk_path); we store disk_path so the trajectory's detection_image
    field can be populated by build_detection_record.

    MUST be called before build_detection_record so that det_crops is
    populated before the trajectory entries read it.

    Returns list of /tile_img/<key> URL strings for newly annotated crops.
    """
    from core.services import _annotate_and_save
    from core.app_state import _state

    det_crops = _state.setdefault("det_crops", {})
    det_urls  = _state.setdefault("det_crop_urls", {})
    # The record shows track.best, so its crop comes first; then the others in time order.
    # Keys are the detection itself (frame + box), not id(): the stream rebuilds the
    # Detection objects on every frame and id() values get reused.
    ordered = [track.best] + [d for d in track.detections if d is not track.best]
    urls: list[str] = []
    for det in ordered:
        key = crop_key(det)
        if key not in det_urls:
            try:
                view, bbox = view_window(det)
                url, disk_path = _annotate_and_save(
                    view,
                    bbox,
                    track.best.label,
                    gdino_confidence=det.confidence,
                    vlm_confidence=getattr(det, "vlm_confidence", 0.0),
                )
                det_urls[key], det_crops[key] = url, disk_path
            except Exception:
                det_urls[key] = None
        if det_urls.get(key):
            urls.append(det_urls[key])
    return urls


def crop_key(det) -> tuple:
    """Stable identity of a detection: its frame and its box in that frame."""
    return (det.parent_path, tuple(int(v) for v in det.bbox_frame))


# ─────────────────────────────────────────────────────────────────────────────
# Canonical detection record
# ─────────────────────────────────────────────────────────────────────────────

def build_detection_record(track, color: str) -> dict:
    """
    Build the canonical _state['detections'] entry for a Track.

    Call collect_img_urls(track) FIRST — it populates _state["det_crops"]
    which is read here to set detection_image on each trajectory entry.

    img_urls is intentionally [] here; commit_tracks sets it to the return
    value of collect_img_urls after calling this function.
    """
    from core.app_state import _state
    best      = track.best
    det_crops = _state.get("det_crops", {})
    tv        = _state.get("track_vlm", {}).get(track.track_id, {})
    vlm_conf  = tv.get("p_yes", getattr(best, "vlm_confidence", 0.0)) or 0.0
    return {
        "lat":              track.lat,
        "lon":              track.lon,
        "label":            best.label,
        "color":            color,
        "confirmed":        tv.get("status") != "rejected",
        "vlm_status":       tv.get("status", "pending" if settings.OD_VERIFY == "track" else "n/a"),
        "vlm_attributes":   tv.get("attributes", {}),
        "img_urls":         [],
        "is_multiangle":    len(track.detections) > 1,
        "source_count":     len(track.detections),
        "gsd":              "—",
        "bbox":             best.bbox_tile,
        "source":           Path(best.parent_path).name,
        "parent_path":      best.parent_path,
        "tile_x":           best.tile_x,
        "tile_y":           best.tile_y,
        "tile_w":           best.tile_w,
        "tile_h":           best.tile_h,
        "gdino_confidence": round(best.confidence, 4),
        "vlm_confidence":   round(float(vlm_conf), 4),
        "vlm_reason":       tv.get("reason", getattr(best, "vlm_reason", "")),
        "vlm_report":       best.vlm_report,
        "track_id":         track.track_id,
        "trajectory": [
            {
                "lat":              d.lat,
                "lon":              d.lon,
                "source":           Path(d.parent_path).name,
                "tile_x":           d.tile_x,
                "tile_y":           d.tile_y,
                "tile_w":           d.tile_w,
                "tile_h":           d.tile_h,
                "bbox":             d.bbox_tile,
                "gdino_confidence": round(d.confidence, 4),
                "vlm_confidence":   round(getattr(d, "vlm_confidence", 0.0), 4),
                "vlm_reason":       getattr(d, "vlm_reason", ""),
                "detection_image":  det_crops.get(crop_key(d), ""),
            }
            for d in track.detections
        ],
        "is_moving":        getattr(track, "_speed_ms", 0.0) > 1.0,
        "speed_ms":         round(getattr(track, "_speed_ms", 0.0), 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# State commit
# ─────────────────────────────────────────────────────────────────────────────

def commit_tracks(
    tracks,
    color:   str,
    *,
    replace: bool = False,
) -> list[str]:
    """
    Write tracks into _state['detections'] and populate img_urls.

    replace=False (query + auto-analysis):
        Appends to existing detections.  Uses uuid4() det_ids so results
        from multiple queries accumulate without overwriting each other.

    replace=True (streaming paths):
        Wipes _state["detections"] first, then uses stable
        f"{label}_{track_id}" det_ids so map markers don't flicker on the
        per-frame state rebuild (track IDs are sha1-stable across frames).

    collect_img_urls is called BEFORE build_detection_record so det_crops
    is populated before the trajectory's detection_image fields are read.

    Returns the list of new det_ids (for _recenter_on_detections).
    """
    import uuid as _uuid
    from core.app_state import _state

    if replace:
        _state["detections"] = {}

    hide = bool(getattr(settings, "TRACK_VLM_HIDE_REJECTED", True))
    tv_state = _state.get("track_vlm", {})
    new_det_ids: list[str] = []
    for track in tracks:
        if hide and tv_state.get(track.track_id, {}).get("status") == "rejected":
            continue
        det_id = (
            f"{track.label}_{track.track_id}"
            if replace
            else _uuid.uuid4().hex[:10]
        )
        img_urls = collect_img_urls(track)       # FIRST — populates det_crops
        record   = build_detection_record(track, color)  # reads det_crops
        record["img_urls"] = img_urls
        _state["detections"][det_id] = record
        new_det_ids.append(det_id)

    return new_det_ids


# ─────────────────────────────────────────────────────────────────────────────
# Map flush
# ─────────────────────────────────────────────────────────────────────────────

def flush_to_map(
    new_det_ids: list[str],
    tracks:      list,
    color:       str,
) -> None:
    """
    Standard post-commit flush: recenter, write tracks.json, rebuild map,
    persist detections.json.

    Replaces the repeated sequence in every detection path:
        if new_det_ids: _recenter_on_detections(new_det_ids)
        if tracks:      _save_tracks(tracks, color)
        _build_map()
        if paths:       _save_detections(paths.detections)

    Parameters
    ----------
    new_det_ids : pass [] to skip recentering (background path, _stream_on_analyse)
    tracks      : pass [] when there are no multi-frame tracks (anomaly path)
    color       : hex colour string for this query
    """
    from core.services import (
        _recenter_on_detections, _save_tracks, _build_map, _save_detections,
    )
    from core.app_state import _state

    if new_det_ids:
        _recenter_on_detections(new_det_ids)
    if tracks:
        _save_tracks(tracks, color)
    _build_map()
    paths = _state.get("mission_paths")
    if paths:
        _save_detections(paths.detections)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline kwargs helper
# ─────────────────────────────────────────────────────────────────────────────

def pipeline_call_kwargs(color: str, actual_alt_m: float | None = None) -> dict:
    """
    Standard kwargs for run_detection_pipeline() and individual stage calls.

    Centralises settings access — callers no longer repeat:
        api_key       = getattr(settings, "REPLICATE_API_KEY", "")
        model_version = getattr(settings, "DETECTOR_REPLICATE_MODEL", "")
        ...

    SAM remains disabled: Replicate's model only accepts center-point prompts,
    which fail on nadir aerial imagery.
    """
    from core.app_state import _state
    return dict(
        api_key       = getattr(settings, "REPLICATE_API_KEY", ""),
        model_version = getattr(settings, "DETECTOR_REPLICATE_MODEL", ""),
        timeout_s     = getattr(settings, "DETECTOR_TIMEOUT_S", 180),
        actual_alt_m  = actual_alt_m
                        if actual_alt_m is not None
                        else _state.get("mean_alt_m", 100.0),
        color         = color,
        sam_segmentor = None,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Streaming core
# ─────────────────────────────────────────────────────────────────────────────

def stream_detect_and_commit(
    tiles:        list[dict],
    params,
    definition:   str,
    color:        str,
    actual_alt_m: float,
    analyst,
) -> tuple[list, list[str]]:
    """
    Run pipeline stages 1-5 on a tile batch, accumulate into stream_confirmed,
    re-run track_stage on the full session history, commit to state.

    Shared by both streaming paths:
      _stream_on_frame_telem  (foreground tiles — caller owns throttled flush)
      _bg_detect_callback     (background tiles — caller calls flush_to_map)

    Includes GDINO enriched class selection (Tasks 5/6) and per-tile
    confidence capping (Task 1) that were duplicated across both paths.

    Returns (all_tracks, new_det_ids).  Both are empty on no result —
    callers should early-return when all_tracks is empty.

    commit_tracks is called with replace=True so _state["detections"] is
    rebuilt from full accumulated history each call.  Stable sha1 track IDs
    mean no map marker flicker despite the full replacement.
    """
    from ai.detection_pipeline import detect_candidates, detector_threshold, track_stage
    from core import confidence_stats as _cstats
    from core.app_state import _state

    if not tiles:
        return [], []

    kw = pipeline_call_kwargs(color, actual_alt_m)

    # Grounding DINO enriched classes (Tasks 5/6), when the intent provides them
    classes = params.object_classes
    if getattr(settings, "GDINO_ENRICHED_QUERY", True):
        enriched = getattr(params, "gdino_classes", [])
        if enriched:
            classes = enriched

    _cstats.open_stream_run(definition, detector_threshold(params))

    confirmed = detect_candidates(
        tiles, params, definition, analyst,
        api_key=kw["api_key"], model_version=kw["model_version"],
        timeout_s=kw["timeout_s"], actual_alt_m=actual_alt_m, classes=classes,
    )
    if not confirmed:
        return [], []

    _state.setdefault("stream_confirmed", []).extend(confirmed)
    logger.debug(
        "stream_detect: +%d detection(s) | session total %d",
        len(confirmed), len(_state["stream_confirmed"]),
    )

    all_tracks  = track_stage(_state["stream_confirmed"], color=color)
    new_det_ids = commit_tracks(all_tracks, color, replace=True)
    return all_tracks, new_det_ids
