import re
"""
tae_app.py – TAE Tactical Awareness Engine · FastHTML Web Interface
Run from the src/ directory:  python main.py
"""

import logging
import os
import sys
import json
import uuid
import shutil
import time
import threading
from pathlib import Path
from datetime import datetime
from types import GeneratorType

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import folium
from fasthtml.common import *
from monsterui.all import *
from starlette.requests import Request
from starlette.concurrency import run_in_threadpool

from config import settings, MissionPaths
from core.mission import MissionManager, Mission
from core.sources import (VIDEO_EXTS as _VIDEO_EXTS, is_url as _is_url,
                          source_problem as _source_problem, sidecar_of as _sidecar_of,
                          is_local_video as _is_local_video,
                          upload_name_problem as _upload_name_problem)
from core.spatial import SpatialEngine
from core.database import TacticalDatabase
from ai.vlm import TacticalAnalyst
from tools.ingest_telemetry import TAESimGenerator
from core.video import SRTParser, VideoSampler, AdaptiveSampler, EmbeddedTelemetryParser, DJIProtobufParser
from core.streaming import StreamManager
from core.tile_novelty import TileNoveltyTracker, BackgroundDetectionWorker
from core.app_state import (
    _state, _frame_img_cache, _tile_img_cache,
    _MARKER_COLORS, _CLIP_AERIAL_CTX,
)
from core.services import (
    _build_map, _optimal_zoom, _recenter_on_detections, _save_tracks,
    _load_tile, _annotate_and_save, _tile_to_static_url,
    _extract_video_frames, _save_detections, _load_detections, _load_motion_tracks, _save_motion_tracks, 
    init as _init_services, 
)
from core.motion_shim import MotionDetectionWorker
from ai.intent import (
    IntentClassifier, ObjectDetectionParams, AnomalyDetectionParams,
    ClassifiedQuery,
)
from ai.detection_pipeline import run_detection_pipeline, Track
from ai.detection_session import commit_tracks, flush_to_map, stream_detect_and_commit
from ai.query_handlers import handle_object_detection, handle_anomaly_query
from ai.track_vlm import TrackVLMWorker, LocalVLM
from ai.detectors import get_detector, detector_busy
from core.ingestion import needs_embeddings
from core.od_worker import LatestFrameWorker
from core import trace as _trace
from core.auth import make_auth_check
from core.host import host_summary
from ui.styles import _CSS, _JS


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
for _uv in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(_uv).setLevel(logging.INFO)
for _wf in ("watchfiles", "watchfiles.main"):
    logging.getLogger(_wf).setLevel(logging.WARNING)
logger = logging.getLogger("TAE-UI")
for _noisy in ("httpx", "httpx2", "huggingface_hub", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
class _SuppressPollingRoutes(logging.Filter):
    _SUPPRESS = ("/stream/updates", "/motion/frame", "/motion/status")

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(p in msg for p in self._SUPPRESS)

logging.getLogger("uvicorn.access").addFilter(_SuppressPollingRoutes())

# ─────────────────────────────────────────────────────────────────────────────
# Global singletons
# ─────────────────────────────────────────────────────────────────────────────
mission_mgr = MissionManager(settings.MISSIONS_DB_PATH)

spatial = SpatialEngine(
    settings.SENSOR_WIDTH_MM,
    settings.SENSOR_HEIGHT_MM,
    settings.FOCAL_LENGTH_MM,
)
db      = TacticalDatabase()
analyst = TacticalAnalyst(
    settings.AI_PROVIDER,
    settings.VLM_MODEL,
    settings.OPENROUTER_API_KEY,
)
intent_clf = IntentClassifier(
    api_key    = settings.OPENROUTER_API_KEY,
    model_name = getattr(settings, "INTENT_MODEL", None),
)
_search_lib = None          # CLIP, loaded only for anomaly missions (core/ingestion.needs_embeddings)

# Video telemetry helpers (singletons — stateless, safe to reuse)
_srt_parser      = SRTParser()
_video_sampler   = VideoSampler()
_proto_parser    = DJIProtobufParser()       # per-frame protobuf; no exiftool needed
_embedded_parser = EmbeddedTelemetryParser() # exiftool fallback (single fix only)

# Live streaming manager (Phase D)
stream_mgr = StreamManager()

# ── Streaming pipeline optimisation (Phase 1 + 2) ────────────────────────
_novelty_tracker = TileNoveltyTracker()
_bg_worker       = BackgroundDetectionWorker()
_motion_worker = MotionDetectionWorker()

def _main_get_search_lib():          # rename locally to be unambiguous
    global _search_lib
    if _search_lib is None:
        from ai.clip import SearchLibrarian
        logger.info("Loading CLIP model…")
        _search_lib = SearchLibrarian(settings.CLIP_MODEL)
    return _search_lib


# ── Local OD pipeline: detector-paced stream worker + per-track VLM ──────────
_od_worker = LatestFrameWorker("od", max_backlog_s=settings.OD_MAX_BACKLOG_SEC)
_run_epoch = [0]        # bumped by _end_run(); detector jobs of an ended run are dropped


def _od_submit(key: str, fn) -> None:
    """Queue a detector job that is skipped if the run has ended before it starts."""
    epoch = _run_epoch[0]

    def _job():
        if _run_epoch[0] == epoch:
            fn()
    _od_worker.submit(key, _job)


def _on_track_vlm_result(track_id: str, result: dict) -> None:
    """A track was checked: update its records, refresh the map and panels."""
    hide = bool(getattr(settings, "TRACK_VLM_HIDE_REJECTED", True))
    dets = _state.get("detections", {})
    for det_id, rec in list(dets.items()):
        if rec.get("track_id") != track_id:
            continue
        if hide and result["status"] == "rejected":
            dets.pop(det_id, None)
            continue
        rec["vlm_status"]     = result["status"]
        rec["vlm_confidence"] = result.get("p_yes", 0.0)
        rec["vlm_reason"]     = result.get("reason", "")
        rec["vlm_attributes"] = result.get("attributes", {})
        rec["confirmed"]      = result["status"] != "rejected"
    _build_map()
    paths = _state.get("mission_paths")
    if paths:
        _save_detections(paths.detections)
    _state["_stream_updates_pending"] = True

    label = result.get("label", "object")
    if result["status"] == "confirmed":
        attrs = result.get("attributes") or {}
        a = (" · " + ", ".join(f"{k} {v:.2f}" for k, v in attrs.items())) if attrs else ""
        text = f"✓ VLM confirmed {label} {track_id} (P={result.get('p_yes', 0):.2f}{a})"
    elif result["status"] == "rejected":
        gone = " — removed from the map" if hide else ""
        text = f"✗ VLM rejected {label} {track_id}: {result.get('reason', '')}{gone}"
    else:
        text = f"VLM check of {label} {track_id} failed: {result.get('reason', '')}"
    ts_str = datetime.now().strftime("%H:%M")
    _state.setdefault("stream_chat_queue", []).append(
        f'<div class="msg sys"><span class="msg-time">{ts_str}</span>'
        f'<div class="msg-bubble">{text}</div></div>'
    )


_state.setdefault("track_vlm", {})
_track_vlm = TrackVLMWorker(
    analyst   = analyst,
    state     = _state["track_vlm"],
    is_busy   = lambda: detector_busy() or not _od_worker.idle(),   # a frame is running or waiting
    is_deferred = lambda: settings.TRACK_VLM_IN_STREAM == "defer" and stream_mgr.running,
    on_result = _on_track_vlm_result,
)


def _static_check_on() -> bool:
    """Motion appearance check (core/static_check.py): local VLM only, crops stay here."""
    return bool(settings.MOTION_STATIC_CHECK) and settings.TRACK_VLM_BACKEND == "local"


if _static_check_on():
    from core.static_check import StaticChecker
    _motion_worker.make_static_checker = lambda: StaticChecker(
        _track_vlm.backend(), runner=_track_vlm.submit_call, p_static=settings.MOTION_STATIC_P)


def _od_params(definition: str):
    """Mission definition -> ObjectDetectionParams (cached by the classifier), or None."""
    if not definition:
        return None
    classified = intent_clf.classify(definition)
    p = classified.params
    return p if p.intent == "object_detection" else None


def _prepare_mission(m: Mission | None) -> None:
    """Mission setup (background): classify the definition once, load the detector and
    encode the class names, load the local VLM.  Frames then pay only the image cost."""
    if not _warmup["started"]:
        return              # import time / non-serving copy: the startup warm-up covers it
    if not m or not m.definition or "object_detection" not in (m.allowed_intents or []):
        return
    if m.definition in _preparing:
        return

    def _work():
        t0 = time.perf_counter()
        try:
            params = _od_params(m.definition)
            if params is None:
                return
            if getattr(settings, "OD_DETECTOR", "omdet") == "omdet":
                get_detector().prepare(params.object_classes)
            _track_vlm.warm_up()
            logger.info("Mission '%s' ready in %.1f s: classes %s, attributes %s",
                        m.name, time.perf_counter() - t0, params.object_classes,
                        getattr(params, "attributes", []))
        except Exception as exc:
            logger.warning("Mission preparation failed: %s", exc)
        finally:
            _preparing.discard(m.definition)

    _preparing.add(m.definition)
    threading.Thread(target=_work, name="mission-prepare", daemon=True).start()


_preparing: set[str] = set()     # mission definitions being classified / prepared


def _mission_config_error() -> str | None:
    """A message when the active mission cannot run as configured, else None.
    Object detection without a request would run with the detector silently
    returning on every frame (seen on Railway: two runs with no detection)."""
    m = _get_active_mission()
    if m and "object_detection" in (m.allowed_intents or []) and not (m.definition or "").strip():
        return ("Object detection is on, but the mission has no request: describe what "
                "to look for (for example \"cars\"), or turn object detection off.")
    return None


def _mission_not_ready() -> str | None:
    """None when the active mission's request has been parsed; otherwise a message.
    Detection cannot start before the classes are known."""
    m = _get_active_mission()
    if not m or not m.definition or "object_detection" not in (m.allowed_intents or []):
        return None
    if intent_clf.known(m.definition):
        return None
    _prepare_mission(m)                     # no-op when it is already running
    return ("Reading the mission request with the local language model "
            "(the first request after a start can take up to a minute). Try again in a moment.")


# ── Model warm-up: once per run, in the serving process only ─────────────────
# With reload on, this module is imported three times (reloader parent, the
# worker's __mp_main__ and the worker's "main"); module-level code must not load
# models.  The app's startup event fires only in the process that serves, so the
# models load exactly once there, right after startup.  Missions, uploads and
# queries are refused until they are ready.
_warmup: dict = {"started": False, "t0": 0.0, "parts": {}, "ready": threading.Event()}


def _warmup_parts() -> dict:
    parts = {}
    m = _get_active_mission()
    if getattr(settings, "OD_DETECTOR", "omdet") == "omdet":
        parts["detector"] = "waiting"
    if getattr(settings, "INTENT_PROVIDER", "ollama") == "ollama":
        parts["intent"] = "waiting"
    if (_track_vlm.enabled or _static_check_on()) and settings.TRACK_VLM_BACKEND == "local":
        parts["vlm"] = "waiting"
    return parts


def _warm_up_models() -> None:
    parts = _warmup["parts"]
    t0 = time.perf_counter()
    m = _get_active_mission()
    classes: list[str] = []

    def _run(name, fn):
        if name not in parts:
            return
        parts[name] = "loading"
        t = time.perf_counter()
        try:
            fn()
            parts[name] = f"ready ({time.perf_counter() - t:.0f} s)"
        except Exception as exc:
            parts[name] = f"failed: {exc}"[:200]
            logger.error("Model warm-up: %s failed: %s", name, exc, exc_info=True)

    def _intent():
        intent_clf.warm()                         # load the model into Ollama
        p = _od_params(m.definition) if (m and m.definition) else None
        if p is not None:
            classes.extend(p.object_classes)

    # Ollama loads its model in its own process: start it alongside the detector
    th = threading.Thread(target=_run, args=("intent", _intent), daemon=True)
    th.start()
    _run("detector", lambda: get_detector().load())
    th.join()
    if classes and "detector" in parts and not parts["detector"].startswith("failed"):
        get_detector().prepare(classes)            # encode the mission's class names
    def _vlm():
        b = _track_vlm.backend()
        b.load()
        if isinstance(b, LocalVLM):
            # One real call: the first forward pass is far slower than the rest (39 s vs
            # 0.7 s measured on Railway, bf16), and it would otherwise land on the
            # mission's first track check.
            b.p_yes(np.full((96, 96, 3), 127, np.uint8), "Is this an object? Answer Yes or No.")
    _run("vlm", _vlm)
    _warmup["ready"].set()
    logger.info("Models ready in %.0f s: %s", time.perf_counter() - t0,
                ", ".join(f"{k} {v}" for k, v in parts.items()) or "nothing to load")


def _start_model_warmup() -> None:
    if _warmup["started"]:
        return
    _warmup["started"] = True
    _warmup["t0"]      = time.time()
    _warmup["parts"]   = _warmup_parts()
    logger.info("Loading models: %s", ", ".join(_warmup["parts"]) or "none")
    threading.Thread(target=_warm_up_models, name="model-warmup", daemon=True).start()


def _models_not_ready() -> str | None:
    """None when the models are loaded; otherwise a message for the operator."""
    if not _warmup["started"]:
        _start_model_warmup()                     # e.g. a test client without startup events
    if _warmup["ready"].is_set():
        return None
    secs  = time.time() - _warmup["t0"]
    state = ", ".join(f"{k}: {v}" for k, v in _warmup["parts"].items())
    return (f"Models are still loading ({state}; {secs:.0f} s so far). "
            "Try again in a moment.")

def _analysis_not_finished() -> str | None:
    """After the source ended: None when every frame and VLM check is done,
    otherwise what is still running.  A new stream waits for it."""
    if stream_mgr.running:
        return None
    od_busy = not _od_worker.idle()
    vlm     = _track_vlm.pending()          # track checks and motion static checks
    motion  = _motion_worker.backlog()
    if not od_busy and not vlm and not motion:
        return None
    parts = (["the last frame"] if od_busy else []) + \
            ([f"{vlm} VLM check(s)"] if vlm else []) + \
            ([f"motion detection on {motion} segment(s)"] if motion else [])
    return "Finishing the previous stream: " + ", ".join(parts) + " left"

_init_services(db, analyst, _main_get_search_lib, spatial)   # ← pass the local one

# ─────────────────────────────────────────────────────────────────────────────
# Per-query state (reset on mission switch)
# ─────────────────────────────────────────────────────────────────────────────
# CLIP was trained on ground-level photos; prepending this context string
# shifts text embeddings toward overhead/drone imagery representations.
# _state, caches, and constants imported from core.app_state


# ─────────────────────────────────────────────────────────────────────────────
# Mission activation
# ─────────────────────────────────────────────────────────────────────────────


def _mission_folder(mission_name: str, mission_id: str) -> str:
    """
    Resolve the filesystem folder name for a mission.

    Strategy (backward-compatible):
      1. If DATA_DIR/{mission_id}/ already exists → use the legacy ID folder.
         This covers missions created before the name-based folder scheme.
      2. Otherwise → use {sanitized_name}_{id[:8]} (new scheme).
    """
    # Legacy check — data already on disk under the bare ID
    legacy = Path(settings.DATA_DIR) / mission_id
    if legacy.exists():
        return mission_id
    slug = re.sub(r"[^\w\-]", "_", mission_name.strip()).lower()
    slug = re.sub(r"_+", "_", slug).strip("_")[:32] or "mission"
    return f"{slug}_{mission_id[:8]}"

def _mission_dir(mission: Mission) -> str:
    """Folder of an existing mission. It is fixed when the mission is created and stored
    as upload_path (<folder>/uploads), so renaming a mission keeps its data. Missions
    whose stored folder is not under DATA_DIR any more fall back to the name rule."""
    stored = Path(mission.upload_path).parent.name if mission.upload_path else ""
    by_name = _mission_folder(mission.name, mission.id)
    if stored and (Path(settings.DATA_DIR) / stored).is_dir():
        if stored != by_name and (Path(settings.DATA_DIR) / by_name / "lancedb").is_dir() \
                and any((Path(settings.DATA_DIR) / by_name / "lancedb").iterdir()):
            logger.warning("Mission '%s' uses folder %s; %s (from its current name) also "
                           "holds data and is not used", mission.name, stored, by_name)
        return stored
    return by_name


def _mission_runtime_defaults() -> dict:
    """Every _state key that belongs to one mission, at its empty value.  Activation
    sets all of them, so nothing of the previous mission (its run, its map view, the
    Monitor frame) is left behind."""
    return {
        "detections":       {},
        "detections_ready": False,
        "ingested":         False,
        "frame_count":      0,
        "tile_count":       0,
        "map_center":       list(_DEFAULT_MAP_CENTER),
        "map_zoom":         _DEFAULT_MAP_ZOOM,
        "show_coverage":    True,
        "query_color_idx":  0,
        "ingesting":        False,
        "ingest_msg":       None,
        "ingest_progress":  "",
        "mean_alt_m":       100.0,
        "video_files":      [],
        "frame_timestamps": {},
        "last_query":       None,
        "det_crops":        {},   # (frame, box) → disk path of annotated crop
        "det_crop_urls":    {},   # (frame, box) → /tile_img URL
        # live run
        "stream_confirmed":       [],
        "stream_frame_seq":       0,
        "stream_current_frame":   None,
        "stream_chat_queue":      [],
        "_stream_updates_pending": False,
        "_stream_map_centered":   False,
        "_stream_map_ts":         0.0,
        "_stream_intent_cache":   None,
        "_stream_prev_raw_ts":    -1,
        "_stream_ts_offset":      0,
        "_stream_last_raw_interval": 3000,
        # motion
        "motion_tracks":      {},
        "motion_enabled":     False,
        "motion_frame_count": 0,
        "motion_last_frame":  None,
        # dense tracking (/track)
        "tracking":       False,
        "track_progress": 0,
        "track_total":    0,
        "track_query":    "",
    }


_DEFAULT_MAP_CENTER = (32.08, 34.78)
_DEFAULT_MAP_ZOOM   = 14


def _activate_mission(mission: Mission) -> None:
    """Switch all server state to a different mission.  The caller has ended any run
    of the previous mission (_end_run): its workers write into the active mission."""
    paths = MissionPaths.for_mission(settings.DATA_DIR, _mission_dir(mission))
    paths.makedirs()

    _frame_img_cache.clear()
    _tile_img_cache.clear()

    _state.update(_mission_runtime_defaults())
    _state.update({
        "mission_id":      mission.id,
        "mission_name":    mission.name,
        "mission_paths":   paths,
        "map_version":     int(time.time() * 1000),   # the page reloads its map
    })
    _track_vlm.reset()                     # clears _state["track_vlm"] in place
    _novelty_tracker.reset()

    db.reconnect(str(paths.lancedb))
    db.initialize_table(vector_dim=settings.CLIP_DIM)
    _restore_state()

    mission_mgr.touch(mission.id)
    mission_mgr.set_last_active(mission.id)
    _trace.set_mission_root(paths.root)
    logger.info(f"Activated mission '{mission.name}' ({mission.id})")
    _prepare_mission(mission)


def _restore_state() -> None:
    """Restore the active mission from its folder: map view, index counts, videos,
    detections and motion tracks; then rebuild its map."""
    view = _load_map_view(_state.get("mission_paths"))
    try:
        count = db.row_count()
        if count > 0:
            _state["ingested"]   = True
            _state["tile_count"] = count
            # Restore frame count and map centre from the tile index
            try:
                df = db.table.to_pandas()[["parent_path", "lat", "lon"]]
                frame_count = df["parent_path"].nunique()
                _state["frame_count"] = frame_count
                # Re-centre map on the centroid of all indexed frames
                lats = df.groupby("parent_path")["lat"].first().tolist()
                lons = df.groupby("parent_path")["lon"].first().tolist()
                if lats and lons and view is None:
                    import statistics as _st
                    _state["map_center"] = [_st.median(lats), _st.median(lons)]
                    _state["map_zoom"]   = 16
            except Exception as inner:
                logger.warning(f"Could not restore frame count / map centre: {inner}")
            logger.info(
                f"Restored index — {count} tiles, "
                f"{_state['frame_count']} frames."
            )
        else:
            logger.info("DB empty — waiting for upload.")
    except Exception as e:
        logger.warning(f"Could not restore DB state: {e}")

    # ── Restore video files and timestamps from disk ──────────────────────
    try:
        paths = _state.get("mission_paths")
        if paths and paths.uploads.exists():
            video_exts = {".mp4", ".mov", ".avi", ".mkv"}
            vids = sorted(
                [f.name for f in paths.uploads.iterdir()
                 if f.suffix.lower() in video_exts],
                key=lambda n: (paths.uploads / n).stat().st_mtime,
            )
            if vids:
                _state["video_files"] = vids
                logger.info("Restored video file(s): %s", vids)
            # Restore frame timestamps from persisted JSON
            ts_file = paths.uploads / "frame_timestamps.json"
            if ts_file.exists():
                _state["frame_timestamps"] = json.loads(
                    ts_file.read_text(encoding="utf-8")
                )
                logger.info(
                    "Restored %d frame timestamps",
                    len(_state["frame_timestamps"]),
                )
    except Exception as e:
        logger.warning("Could not restore video state: %s", e)

    # ── Restore detections from disk — zero API calls on startup ───────────
    try:
        paths = _state.get("mission_paths")
        if paths:
            dets = _load_detections(paths.detections)
            if dets:
                _state["detections"]      = dets
                _state["detections_ready"] = True
                logger.info("Restored %d detection(s) from disk", len(dets))
    except Exception as e:
        logger.warning("Could not restore detections from disk: %s", e)

    # ── Restore motion tracks from disk ──────────────────────────────────
    try:
        paths = _state.get("mission_paths")
        if paths and paths.motion_tracks.exists():
            mt = _load_motion_tracks(paths.motion_tracks)
            if mt:
                _state["motion_tracks"] = mt
                logger.info("Restored %d motion track(s) from disk", len(mt))
    except Exception as e:
        logger.warning("Could not restore motion tracks: %s", e)

    if view is not None:
        _state["map_center"], _state["map_zoom"] = view
    elif not _state.get("ingested"):
        start = _source_start_position(_get_active_mission())
        if start:                     # never run: open on the area the Source covers
            _state["map_center"], _state["map_zoom"] = start, 16
    _build_map()            # this mission's map, also when it has no data yet


def _source_start_position(m) -> list | None:
    """First telemetry position of the mission's Source file, or None."""
    src = (m.source if m else "") or ""
    if not _is_local_video(src):
        return None
    try:
        from core.georef import srt_frames_from_video
        frames = srt_frames_from_video(Path(src)) or []
        f0 = next((f for f in frames if f.lat and f.lon), None)
        return [f0.lat, f0.lon] if f0 else None
    except Exception as exc:
        logger.debug("No start position from %s: %s", src, exc)
        return None


def _load_map_view(paths) -> tuple[list, int] | None:
    """Centre and zoom of the mission's last map (maps/view.json, written by _build_map)."""
    try:
        if paths:
            v = json.loads((paths.maps / "view.json").read_text(encoding="utf-8"))
            return [float(v["center"][0]), float(v["center"][1])], int(v["zoom"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return None


def _startup() -> None:
    last_id  = mission_mgr.get_last_active()
    missions = mission_mgr.list_active()
    target: Mission | None = None
    if last_id:
        target = next((m for m in missions if m.id == last_id), None)
    if target is None and missions:
        target = missions[0]
    if target:
        _activate_mission(target)

# Map/image helpers imported from core.analysis

# ─────────────────────────────────────────────────────────────────────────────
# Chat components
# ─────────────────────────────────────────────────────────────────────────────

def _msg(content: str, role: str = "sys") -> FT:
    ts = datetime.now().strftime("%H:%M")
    return Div(
        Span(ts, cls="msg-time"),
        Div(content, cls="msg-bubble"),
        cls=f"msg {role}",
    )


def _msg_html(html_content: str, role: str = "sys") -> FT:
    ts = datetime.now().strftime("%H:%M")
    return Div(
        Span(ts, cls="msg-time"),
        Div(NotStr(html_content), cls="msg-bubble"),
        cls=f"msg {role}",
    )


def _status_badge() -> FT:
    if _state["ingested"]:
        dot_cls = "sdot active"
        txt     = f"Index ready · {_state['frame_count']} frames"
    else:
        dot_cls = "sdot"
        txt     = "No data yet · set a Source and press Start"
    return Span(
        Span(cls=dot_cls),
        txt,
        id="tae-status",
        cls="status-badge",
        hx_swap_oob="true",
    )


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
# _CSS and _JS imported from core.styles


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
_MAX_UPLOAD_MB = 500

async def _lifespan(_app):
    """Runs only in the process that serves (see _warmup).  A plain async generator:
    FastHTML 0.15 iterates it itself, older FastHTML hands it to Starlette, which
    accepts it too (an @asynccontextmanager breaks the former, Router.on_startup is
    gone from recent Starlette)."""
    logger.info("Host: %s", host_summary())
    _start_model_warmup()
    yield


_auth_check = make_auth_check(settings.TAE_AUTH_USER, settings.TAE_AUTH_PASSWORD)
if _auth_check is None:
    logger.info("Web access: no authentication (TAE_AUTH_USER / TAE_AUTH_PASSWORD not set)")

app, rt = fast_app(
    lifespan=_lifespan,
    before=Beforeware(_auth_check) if _auth_check else None,
    secret_key=settings.SESSION_SECRET or None,
    max_upload_size=_MAX_UPLOAD_MB * 1024 * 1024,
    hdrs=(
        Theme.slate.headers(),
        Link(rel="stylesheet",
             href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"),
        Script(src="https://cdn.jsdelivr.net/npm/hls.js@latest"),
        _CSS,
        _JS,
    ),
    pico=False,
    bodykw={"style": "margin:0;background:#080910;overflow:hidden"},
)


# ─────────────────────────────────────────────────────────────────────────────
# UI components
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_mission_date(created_at: str) -> str:
    """Return human-readable date string for a mission's created_at (ISO-8601 string)."""
    from datetime import date, datetime as _dt
    try:
        d = _dt.fromisoformat(created_at).date()
    except (ValueError, TypeError):
        return ""
    today = date.today()
    if d == today:
        return "today"
    if (today - d).days == 1:
        return "yesterday"
    return d.strftime("%b %d")


# Mission create / save / archive / delete / switch: close the drawer at once, show the
# navbar "Processing…" indicator, then reload the page so the drawer, the Missions
# dropdown and the panels all show the new state (or report the error).
_MISSION_ACTION = {
    "hx_swap":                 "none",
    "hx_indicator":            "#upload-ind",
    "hx-on::before-request":   "missionActionStart()",
    "hx-on::after-request":    "missionActionDone(event)",
}


def _navbar(ingested: bool = False, frame_count: int = 0, mission=None) -> FT:
    # Resolve mission info from state (more reliable than parameter for live display)
    mid          = _state.get("mission_id", "")
    active_name  = _state.get("mission_name") or (mission.name if mission else "No mission")
    missions     = mission_mgr.list_active()

    # Mission dropdown items
    m_items = []
    for m in missions:
        is_active = (m.id == mid)
        m_items.append(Div(
            Span(cls="sdot" + (" active" if is_active else ""), style="flex-shrink:0"),
            Div(
                Span(m.name, cls="m-item-name"),
                Span(_fmt_mission_date(m.created_at), cls="m-item-date"),
                style="display:flex;flex-direction:column;min-width:0",
            ),
            cls="m-item" + (" m-item-active" if is_active else ""),
            hx_post=f"/missions/{m.id}/activate",
            **_MISSION_ACTION,
        ))

    # "Show archived" row + "New mission" row
    m_items.append(Div(
        Div(style="flex:1;height:1px;background:var(--border)"),
        style="padding:4px 12px",
    ))
    m_items.append(Div(
        I(cls="fas fa-archive", style="color:var(--muted);font-size:10px"),
        Span("Show archived", cls="m-item-name"),
        cls="m-item",
        hx_get="/missions/archived",
        hx_target="#mission-drop-list",
        hx_swap="beforeend",
    ))
    m_items.append(Div(
        I(cls="fas fa-plus", style="color:var(--accent);font-size:10px"),
        Span("New mission", cls="m-item-name", style="color:var(--accent)"),
        cls="m-item",
        onclick="openDrawer('new')",
    ))

    mission_selector = Div(
        # Trigger button — shows active mission name
        Button(
            I(cls="fas fa-map-marker-alt", style="font-size:10px;color:var(--blue)"),
            Span(active_name, cls="m-active-name", id="active-mission-name"),
            I(cls="fas fa-chevron-down", style="font-size:8px;margin-left:4px;color:var(--muted)"),
            cls="mission-btn",
            onclick="toggleMissionDrop(event)",
        ),
        # Settings cog for active mission
        Button(
            I(cls="fas fa-cog"),
            cls="mission-cog",
            title="Mission settings",
            onclick=f"openDrawer('{mid}')" if mid else "openDrawer('new')",
        ),
        # Dropdown list
        Div(
            Div(*m_items, id="mission-drop-list"),
            cls="mission-drop",
            id="mission-drop",
        ),
        cls="mission-selector",
    )

    if ingested:
        dot_cls    = "sdot active"
        status_txt = f"Index ready · {frame_count} frames"
    else:
        dot_cls    = "sdot"
        status_txt = "No data yet · set a Source and press Start"

    return Div(
        Span("TAE", cls="brand"),
        Span("Intelligence", cls="brand-sub"),
        Div(cls="sep"),
        mission_selector,
        Div(cls="sep"),
        Button(
            I(cls="fas fa-satellite-dish", style="font-size:11px"),
            " Stop" if stream_mgr.running else " Start",
            id="navbar-stream-btn",
            cls="upload-btn" + (" upload-btn-stop" if stream_mgr.running else ""),
            onclick="navStreamToggle()",
        ),
        Span(
            Span(cls="spinner"),
            Span("Processing…", cls="pulse-txt"),
            id="upload-ind",
            cls="htmx-indicator",
        ),
        Span("", id="ready-ind", cls="pulse-txt",
             style="font-size:11px;margin-left:8px;display:none"),
        Div(cls="sep"),
        _panel_toolbar(),
        Span(
            Span(cls=dot_cls),
            status_txt,
            id="tae-status",
            cls="status-badge",
            hx_swap_oob="true",
        ),
        cls="tae-nav",
    )
 
 

def _settings_drawer_content(mission: Mission | None, is_new: bool = False) -> FT:
    """Inner content of the settings drawer — shared by edit and create modes."""
    name_val       = "" if is_new else (mission.name       if mission else "")
    definition_val = "" if is_new else (mission.definition if mission else "")
    source_val     = "" if is_new else (mission.source     if mission else "")
    intents        = mission.allowed_intents if (mission and not is_new) else ["object_detection"]
    mid      = mission.id if mission else ""
    title    = "New mission" if is_new else name_val

    save_route  = "/missions" if is_new else f"/missions/{mid}"
    save_method = "hx_post" if is_new else "hx_patch"
    save_label  = "Create" if is_new else "Save"

    danger = [] if is_new else [
        Div(cls="drawer-sep"),
        Div(
            Span("Danger zone", cls="drawer-label"),
            Button("Archive mission", cls="arch-btn",
                   hx_post=f"/missions/{mid}/archive",
                   **_MISSION_ACTION),
            Button("Delete mission…", cls="del-btn",
                   onclick="toggleDeleteConfirm()"),
            Div(
                Span(f'Type "{name_val}" to confirm:', cls="del-hint"),
                Input(id="del-confirm-input", name="del-confirm-input",
                      cls="del-confirm-input", placeholder=name_val),
                Button("Permanently delete", cls="del-go",
                       hx_post=f"/missions/{mid}/delete",
                       hx_include="#del-confirm-input",
                       **_MISSION_ACTION),
                cls="del-confirm",
                id="del-confirm-box",
            ),
            cls="drawer-section",
        ),
    ]

    return (
        Div(
            I(cls="fas fa-cog", style="font-size:12px;color:var(--muted)"),
            Span(title, cls="drawer-title"),
            Button("✕", cls="drawer-close", onclick="closeDrawer()"),
            cls="drawer-header",
        ),
        Div(
            Span("Name", cls="drawer-label"),
            Input(value=name_val, id="drawer-name", cls="drawer-input",
                  placeholder="e.g. Alpha Site — May 12", name="name"),
            cls="drawer-section",
        ),
        Div(cls="drawer-sep"),
        Div(
            Span("Mission definition", cls="drawer-label"),
            Textarea(
                definition_val,
                id="drawer-definition",
                name="definition",
                cls="drawer-textarea",
                placeholder=(
                    "e.g. Find all isolated trees and large stones\n"
                    "Applied automatically to every frame on ingestion."
                ),
                rows="4",
            ),
            Span(
                "When set, TAE auto-analyses each ingested frame against this goal.",
                cls="drawer-hint",
            ),
            cls="drawer-section",
        ),
        Div(cls="drawer-sep"),
        Div(
            Span("Intents", cls="drawer-label"),
            Label(
                Input(type="checkbox", name="intents", value="object_detection",
                      checked=("object_detection" in intents) or None),
                Span("Object detection"),
                cls="intent-row",
            ),
            Label(
                Input(type="checkbox", name="intents", value="anomaly_detection",
                      checked=("anomaly_detection" in intents) or None),
                Span("Anomaly detection"),
                cls="intent-row",
            ),
            Label(
                Input(type="checkbox", name="intents", value="motion_detection",
                    checked=("motion_detection" in intents) or None),
                Span("Motion detection  (track all movers)"),
                cls="intent-row",
            ),
            cls="drawer-section",
        ),
        Div(cls="drawer-sep"),
        Div(
            Span("Source", cls="drawer-label"),
            Div(
                Input(
                    id="drawer-source", name="source", cls="drawer-input",
                    value=source_val,
                    placeholder="Video file on the TAE server, or rtsp:// / rtmp:// URL",
                    onchange="sourceInfo()",
                    style="flex:1;min-width:0;font-family:var(--font-mono);font-size:11px",
                ),
                Button("Upload…", type="button", cls="src-upload-btn",
                       title="Upload a video (and its .srt) to the TAE server",
                       onclick="document.getElementById('source-file').click()"),
                style="display:flex;gap:6px;align-items:stretch",
            ),
            Input(type="file", id="source-file", multiple=True,
                  accept=".mp4,.mov,.avi,.mkv,.srt,.SRT",
                  style="display:none", onchange="uploadSource(this)"),
            Div(id="source-info", cls="drawer-hint"),
            Span("Start runs this source. A file with a .srt next to it (same name) or "
                 "embedded DJI telemetry is placed on the map frame by frame.",
                 cls="drawer-hint"),
            cls="drawer-section",
        ),
        Div(
            Button(
                save_label, cls="drawer-save-btn",
                **{save_method: save_route,
                   "hx_include": "#drawer-name,#drawer-definition,#drawer-source,[name='intents']",
                   **_MISSION_ACTION},
            ),
            style="padding:4px 16px 12px",
        ),
        *danger,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Generic panel factory
# ─────────────────────────────────────────────────────────────────────────────
def _panel(
    panel_id: str,
    icon_cls: str,          # e.g. "pi-map fas fa-map-marked-alt"
    title: str,
    body: FT | list,
    foot: FT | None = None,
    *,
    panel_icon_cls: str = "pi-map",  # colour variant
    extra_cls: str = "",
    has_resize: bool = True,
    collapsed: bool = False,
) -> FT:
    """
    Renders a draggable / collapsible / resizable floating panel.
 
    Structure
    ─────────
    .tae-panel#panel_id
      .panel-header   ← drag handle
        .panel-icon
        .panel-title
        .panel-controls
          [collapse]  [close]
      .panel-body     ← scrollable content
        *body
      .panel-foot?    ← optional sticky footer (e.g. chat input row)
      .panel-resize   ← bottom-right corner drag
    """
    collapsed_cls = " is-collapsed" if collapsed else ""
    chev_cls = "fas fa-chevron-down" if collapsed else "fas fa-chevron-up"
 
    header = Div(
        Div(I(cls=icon_cls), cls=f"panel-icon {panel_icon_cls}"),
        Span(title, cls="panel-title"),
        Div(
            Button(
                I(cls=chev_cls),
                **{"data-collapse": "1"},
                cls="panel-btn",
                title="Collapse / expand",
            ),
            cls="panel-controls",
        ),
        cls="panel-header",
    )
 
    children = [header]
 
    if isinstance(body, (list, tuple, GeneratorType)):
        body_div = Div(*body, cls="panel-body")
    else:
        body_div = Div(body, cls="panel-body")
    children.append(body_div)
 
    if foot:
        children.append(Div(foot, cls="panel-foot"))
 
    if has_resize:
        children.append(Div(cls="panel-resize"))
 
    cls = f"tae-panel{collapsed_cls} {extra_cls}".strip()
    return Div(*children, id=panel_id, cls=cls)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Map panel  (replaces .map-wrap + .img-panel in the old layout)
# ─────────────────────────────────────────────────────────────────────────────
def _map_panel() -> FT:
    body = Div(
        Iframe(src="/map", id="tae-map-frame"),
        cls="panel-body map-panel-body",
    )
    return _panel(
        panel_id="tae-map-panel",
        icon_cls="fas fa-map-marked-alt",
        panel_icon_cls="pi-map",
        title="Tactical Map",
        body=body,
        has_resize=True,
    )
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Chat panel  (replaces old _chat_panel)
# ─────────────────────────────────────────────────────────────────────────────
def _chat_panel(collapsed: bool = False) -> FT:
    """
    The query-theater chat widget.
    This is the panel that gets swapped by HTMX on /toggle_chat —
    NOTE: with the new JS collapse the /toggle_chat route is no longer
    needed for collapse, but is kept for back-compat with existing hx_get calls.
    """
    from datetime import datetime
 
    def _msg(content, role="sys"):
        ts = datetime.now().strftime("%H:%M")
        return Div(
            Span(ts, cls="msg-time"),
            Div(content, cls="msg-bubble"),
            cls=f"msg {role}",
        )
 
    msgs_area = Div(
        _msg("TAE ready. Set the mission Source in Mission settings (⚙) and press Start; "
             "then query in natural language.", "sys"),
        id="tae-msgs",
        cls="chat-msgs",
    )
 
    input_row = Div(
        Div(cls="chat-divider"),
        Div(
            Form(
                Input(
                    placeholder="e.g. 'white pickup truck near building'",
                    id="tae-query-input",
                    name="message",
                    autocomplete="off",
                    **{"hx-on:keydown":
                       "if(event.key==='Enter'){event.preventDefault();"
                       "htmx.trigger(this.closest('form'),'submit');}"},
                ),
                Button("Send", cls="send-btn",
                       hx_post="/query",
                       hx_target="#tae-msgs",
                       hx_swap="beforeend",
                       hx_include="#tae-query-input",
                       **{"hx-on::after-request": "scrollChat();"}),
                cls="chat-input-row",
                **{"hx-on:submit": "event.preventDefault();"},
            ),
        ),
    )
 
    return _panel(
        panel_id="tae-chat-panel",
        icon_cls="fas fa-crosshairs",
        panel_icon_cls="pi-chat",
        title="Chat",
        body=msgs_area,
        foot=input_row,
        has_resize=True,
        collapsed=collapsed,
        extra_cls="",
    )
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Video panel
# ─────────────────────────────────────────────────────────────────────────────
def _video_panel() -> FT:
    body = [
        # #video-panel is the HTMX target used by /video_panel route AND the
        # upload-route Script() that auto-activates the panel after video upload.
        Div(
            Div("Loading…",
                cls="video-empty"),
            id="video-panel",
            cls="video-panel-inner",
            hx_get="/video_panel",
            hx_trigger="load",
            hx_swap="innerHTML",
        ),
    ]
    return _panel(
        panel_id="tae-video-panel",
        icon_cls="fas fa-video",
        panel_icon_cls="pi-video",
        title="Video",
        body=body,
        has_resize=True,
    )
 
# ─────────────────────────────────────────────────────────────────────────────
# Monitor panel  (debug: raw video/stream without detection overlays)
# ─────────────────────────────────────────────────────────────────────────────
def _monitor_panel(hidden: bool = True) -> FT:
    body = Div(
        Img(
            id  = "monitor-frame",
            src = "/motion/frame",
            cls = "monitor-img",
        ),
        Script(
            "setInterval(function(){"
            "  var img = document.getElementById('monitor-frame');"
            "  if (img) img.src = '/motion/frame?t=' + Date.now();"
            "}, 250);"
        ),
        Div(
            Span(id="monitor-track-count", cls="monitor-stat",
                hx_get="/motion/status",
                hx_trigger="every 2s",
                hx_swap="outerHTML"),
            cls="monitor-footer",
        ),
        cls="monitor-body",
    )
    p = _panel(
        panel_id       = "tae-monitor-panel",
        icon_cls       = "fas fa-broadcast-tower",
        panel_icon_cls = "pi-monitor",
        title          = "Monitor",
        body           = body,
        has_resize     = True,
    )
    if hidden:
        p.attrs["style"] = "display:none;"
    return p



def _frame_panel(hidden: bool = True) -> FT:
    body = Div(
        *_image_panel_empty(),
        id="tae-imgpanel",
        cls="frame-panel-body",
    )
    style = "display:none;" if hidden else ""
    p = _panel(
        panel_id="tae-frame-panel",
        icon_cls="fas fa-search-location",
        panel_icon_cls="pi-frame",
        title="Frame",
        body=body,
        has_resize=True,
    )
    # Inject inline style for initial hide
    if hidden:
        p.attrs["style"] = style
    return p
 
 


# ─────────────────────────────────────────────────────────────────────────────
# Detection panel  — independent list of all detections
# ─────────────────────────────────────────────────────────────────────────────
def _det_panel() -> FT:
    body = Div(
        Div(
            I(cls="fas fa-bullseye"),
            P("No detections yet — run a query.", cls="empty-txt"),
            cls="empty-state",
        ),
        id="det-panel-list",
        cls="det-panel-body",
        hx_get="/detections_panel_content",
        hx_trigger="load",
        hx_swap="innerHTML",
    )
    return _panel(
        panel_id="tae-det-panel",
        icon_cls="fas fa-bullseye",
        panel_icon_cls="pi-det",
        title="Detections",
        body=body,
        has_resize=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Toolbar shortcut pills (show/hide panels)
# ─────────────────────────────────────────────────────────────────────────────
def _panel_toolbar() -> FT:
    def _pill(label, panel_id, icon):
        return Button(
            I(cls=f"fas fa-{icon}"),
            f" {label}",
            cls="nav-pill-btn",
            onclick=f"showPanel('{panel_id}')",
        )
 
    return Div(
        _pill("Map",    "tae-map-panel",   "map-marked-alt"),
        _pill("Chat",   "tae-chat-panel",  "crosshairs"),
        _pill("Video",  "tae-video-panel", "video"),
        _pill("Frame",  "tae-frame-panel",  "search-location"),
        _pill("Detect", "tae-det-panel",    "bullseye"),
        _pill("Monitor", "tae-monitor-panel", "broadcast-tower"),
        cls="nav-pill",
    )
 
# ─────────────────────────────────────────────────────────────────────────────
# Frame / detection panel  (replaces old .img-panel + _image_panel_empty)
# ─────────────────────────────────────────────────────────────────────────────

def _image_panel_empty() -> tuple:
    return (
        Div(
            Span("Detection View"),
            Span("×", cls="panel-close", onclick="closeImages()"),
            cls="panel-header",
        ),
        Div(
            P("Click a map marker to inspect detected objects.", cls="empty-txt"),
            cls="empty-state",
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes — pages
# ─────────────────────────────────────────────────────────────────────────────

def _index_page(build_map_fn, state: dict) -> tuple:
    """
    Call this from your index() route:
 
        @rt("/")
        def index():
            _build_map()
            return _index_page(_build_map, _state)
 
    Parameters
    ----------
    build_map_fn : callable — your existing _build_map() function
    state        : the global _state dict
    """
    mission = state.get("mission")
 
    return (
        Title("TAE · Tactical Awareness Engine"),
 
        # Navbar with panel toolbar
        _navbar(
            ingested=state.get("ingested", False),
            frame_count=state.get("frame_count", 0),
            mission=mission,
        ),
 
        # Workspace: dot-grid canvas + floating panels
        Div(
            Canvas(id="bg-canvas"),
            _map_panel(),
            _chat_panel(),
            _video_panel(),
            _frame_panel(hidden=True),
            _det_panel(),
            _monitor_panel(hidden=True),
            cls="tae-workspace",
        ),
        # Settings drawer — slides in from the right
        Div(cls="drawer-overlay", id="drawer-overlay", onclick="closeDrawer()"),
        Div(
            Div(id="drawer-content"),
            cls="drawer-panel",
            id="drawer-panel",
        ),
    )
 
 
@rt("/")
def index():
    _build_map()
    return _index_page(_build_map, _state)


# ─────────────────────────────────────────────────────────────────────────────
# Routes — Phase C: Video playback
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Routes — Phase D: Live streaming
# ─────────────────────────────────────────────────────────────────────────────



@rt("/stream/panel")
def stream_panel():
    """HTMX: returns the stream panel — either setup form or live player."""
    st = stream_mgr.status()
    paths = _state.get("mission_paths")
    lat0  = _state["map_center"][0]
    lon0  = _state["map_center"][1]

    header = Div(
        Span("🔴 Live Stream", id="stream-header-label",
             style="font-family:var(--font-head);font-size:13px;font-weight:700;"
                   "color:#f87171;letter-spacing:.06em"),
        Span("×", cls="video-panel-close", onclick="closeVideoPanel()"),
        cls="video-panel-header",
    )

    if st["running"]:
        # ── Current-frame viewer ──────────────────────────────────────────────
        # Shows the latest JPEG extracted from the live stream — the exact frame
        # being analysed — mirroring the "paused video" experience of a file upload.
        # The image src is refreshed by the setInterval in startStream() JS.
        # Always render <img id="stream-frame-img"> so getElementById always succeeds.
        # The <img> stays hidden until a frame has loaded (an empty or 404 src would show
        # the browser's broken-image icon); the placeholder shows until then.
        current = _state.get("stream_current_frame")
        ts      = int(time.time() * 1000)
        img_kw  = {"src": f"/serve_stream_frame?ts={ts}"} if current else {}
        return (
            header,
            Div(
                Div("Waiting for the first frame…", id="stream-frame-wait",
                    style="display:flex;align-items:center;justify-content:center;"
                          "min-height:120px;background:#111;color:var(--muted);font-size:11px"),
                Img(
                    id="stream-frame-img",
                    alt="",
                    onload="this.style.display='block';"
                           "var w=document.getElementById('stream-frame-wait');"
                           "if(w)w.style.display='none';",
                    onerror="this.style.display='none';",
                    style="width:100%;display:none;max-height:280px;"
                          "object-fit:contain;background:#111;min-height:120px",
                    **img_kw,
                ),
                cls="video-wrap",
            ),
            Div(
                Div(
                    Span("● LIVE  PROCESSING", id="stream-live-label",
                         style="color:#f87171;font-size:10px;font-weight:700"),
                    Span(f"{st['frame_count']} frames", id="stream-frame-count",
                         style="color:var(--muted);font-size:9px"),
                    style="display:flex;justify-content:space-between;padding:10px 14px 6px",
                ),
                cls="stream-status",
            ),
        )
    else:
        # ── Idle — config lives in mission settings drawer ─────────────────────
        return (
            header,
            Div(
                I(cls="fas fa-satellite-dish",
                  style="font-size:28px;color:var(--muted);display:block;margin-bottom:10px"),
                Div("Stream stopped",
                    style="font-size:12px;color:var(--muted);margin-bottom:6px"),
                Div("Set the Source in Mission settings (⚙), then press Start.",
                    style="font-size:10px;color:var(--border);line-height:1.5"),
                style="text-align:center;padding:32px 20px",
            ),
        )

def _start_fresh_stream_map(paths) -> None:
    """Show a map of this stream only. The detections were reset above; the track files
    of the previous run are moved aside (kept as *.prev.json) so its trajectories are not
    drawn, and the map re-centres on this stream's first GPS fix."""
    for f in (paths.detections / "tracks.json",
              paths.motion_tracks / "motion_tracks.json"):
        try:
            if f.exists():
                os.replace(f, f.with_suffix(".prev.json"))
        except OSError as exc:
            logger.warning("Could not move aside %s: %s", f.name, exc)
    _state["_stream_map_centered"] = False
    _build_map()


def _strip_quotes(text: str) -> str:
    from core.sources import strip_quotes
    return strip_quotes(text)


@rt("/healthz")
def healthz():
    """Platform health check: answers at once, without credentials and without
    waiting for model warm-up (readiness for missions is _models_not_ready)."""
    from starlette.responses import PlainTextResponse
    return PlainTextResponse("ok")


@rt("/source_info")
def source_info(source: str = ""):
    """One line saying what a mission Source points at, for the settings drawer."""
    source = _strip_quotes(source)
    if not source:
        return {"ok": False, "text": "No source yet: enter a file path or URL, or Upload… a video."}
    problem = _source_problem(source)
    if problem:
        return {"ok": False, "text": problem}
    if _is_url(source):
        return {"ok": True, "text": "Live stream URL · positions use a fixed anchor "
                                    "(no telemetry in the stream)"}
    f = Path(source)
    parts = [f"File · {f.stat().st_size / 1e6:.0f} MB"]
    try:
        import subprocess as _sp
        res = _sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                       "-show_entries", "stream=width,height:format=duration",
                       "-of", "json", str(f)], capture_output=True, text=True, timeout=10)
        info = json.loads(res.stdout or "{}")
        dur  = float(info.get("format", {}).get("duration") or 0)
        st   = (info.get("streams") or [{}])[0]
        parts.append(f"{int(dur) // 60}:{int(dur) % 60:02d}")
        if st.get("width"):
            parts.append(f"{st['width']}×{st['height']}")
    except Exception:
        pass
    side = _sidecar_of(f)
    if side:
        parts.append(f"telemetry: {side.name}")
    elif stream_mgr._detect_djmd(str(f)) is not None:
        parts.append("telemetry: embedded (DJI)")
    else:
        parts.append("no telemetry: positions use a fixed anchor")
    return {"ok": True, "text": " · ".join(parts)}


@rt("/sources/upload", methods=["POST"])
async def sources_upload(request: Request):
    """Save uploaded video(s) and .srt sidecars in the input folder, unchanged.
    Returns {source: path of the (first) video} for the Source field."""
    from starlette.responses import JSONResponse
    form  = await request.form()
    files = [f for f in form.getlist("files") if getattr(f, "filename", "")]
    if not files:
        return JSONResponse({"error": "No file received."}, status_code=400)
    from core.sources import input_dir
    dest_dir, saved, video = input_dir(settings.DATA_DIR), [], None
    limit = _MAX_UPLOAD_MB * 1024 * 1024
    for f in files:
        name = Path(f.filename).name                 # no directories from the client
        ext  = Path(name).suffix.lower()
        bad  = _upload_name_problem(name)
        if bad:
            return JSONResponse({"error": bad}, status_code=400)
        dest = dest_dir / name
        tmp  = dest.with_name(dest.name + ".part")
        size = 0
        with open(tmp, "wb") as out:
            while chunk := await f.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    out.close()
                    tmp.unlink(missing_ok=True)
                    return JSONResponse({"error": f"{name} is larger than {_MAX_UPLOAD_MB} MB."},
                                        status_code=413)
                out.write(chunk)
        os.replace(tmp, dest)
        saved.append(name)
        if ext in _VIDEO_EXTS and video is None:
            video = dest
    logger.info("Source upload: %s -> %s", saved, dest_dir)
    return JSONResponse({"source": str(video) if video else "", "saved": saved})


@rt("/serve_source")
def serve_source():
    """The active mission's Source video (a file on this server), for playback."""
    from starlette.responses import Response
    m = _get_active_mission()
    src = (m.source if m else "") or ""
    if not src or _source_problem(src) or _is_url(src):
        return Response("No source video", status_code=404)
    mime = {".mov": "video/quicktime", ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska"}.get(Path(src).suffix.lower(), "video/mp4")
    return FileResponse(src, media_type=mime, headers={"Accept-Ranges": "bytes"})


@rt("/stream/start", methods=["POST"])
async def stream_start(request: Request):
    """Start the live stream. Body: {url, lat, lon}"""
    from starlette.responses import JSONResponse
    try:
        try:
            body = await request.json()
        except Exception:
            body = {}
        m_src = _get_active_mission()
        url  = _strip_quotes(body.get("url") or (m_src.source if m_src else "") or "")
        lat  = float(body.get("lat") or _state["map_center"][0])
        lon  = float(body.get("lon") or _state["map_center"][1])
        if not url:
            return JSONResponse({"ok": False, "no_source": True,
                                 "error": "This mission has no Source: set one in Mission settings."})
        problem = _source_problem(url)
        if problem:
            return JSONResponse({"ok": False, "error": problem})
        wait_msg = (_models_not_ready() or _mission_config_error() or _mission_not_ready()
                    or _analysis_not_finished())
        if wait_msg:
            return JSONResponse({"ok": False, "error": wait_msg})

        paths = _state.get("mission_paths")
        if not paths:
            return JSONResponse({"ok": False, "error": "No active mission"})

        hls_dir      = paths.uploads.parent / "hls"
        # One folder per stream run: frame names (seg_00000_s00000.jpg …) repeat in
        # every run, and a reused name was skipped by the index as "already indexed"
        # while the file on disk was the new run's frame.
        frames_dir   = paths.uploads / "live_frames" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        segments_dir = paths.uploads.parent / "live_segments"

        # Reset per-session streaming state so accumulated detections from a
        # previous stream don't bleed into the new one.
        _state["stream_confirmed"]       = []
        _state["det_crops"]              = {}
        _state["det_crop_urls"]          = {}
        _state["stream_frame_seq"]       = 0
        _state["_stream_map_ts"]         = 0.0
        _state["detections"]             = {}
        _state["frame_timestamps"]       = {}
        _state["_stream_updates_pending"] = False
        _state["stream_current_frame"]   = None
        _state["stream_chat_queue"]      = []
        # Monotonic timestamp correction across segment PTS resets
        _state["_stream_prev_raw_ts"]       = -1
        _state["_stream_ts_offset"]         = 0
        _state["_stream_last_raw_interval"] = 3000

        # Phase 1+2: reset streaming optimisation state
        _state["_stream_intent_cache"]      = None
        _novelty_tracker.reset()
        _bg_worker.start()
        _od_worker.clear()
        _od_worker.reset_counters()
        _track_vlm.reset()                    # new stream: new tracks, new checks

        mid = _state.get("mission_id")
        m   = mission_mgr.get(mid) if mid else None

        motion_on = bool(m and "motion_detection" in (m.allowed_intents or []))
        if motion_on:
            stream_mgr.add_segment_consumer("motion")   # keep segments until motion has read them
        _trace.event("run_start", kind="stream", source=url, frames_dir=str(frames_dir),
                     detector=settings.OD_DETECTOR, input_mode=settings.OD_INPUT_MODE,
                     interval_s=settings.VIDEO_SAMPLE_INTERVAL_SEC, vlm=settings.TRACK_VLM_BACKEND)
        stream_mgr.start(url, lat, lon, hls_dir, frames_dir, segments_dir=segments_dir)

        # Start motion worker AFTER stream_mgr so _source_telem is populated
        mid = _state.get("mission_id")
        m   = mission_mgr.get(mid) if mid else None
        if m and "motion_detection" in (m.allowed_intents or []):
            _motion_worker.start(
                paths          = paths,
                segments_dir   = segments_dir,
                get_geo        = lambda: stream_mgr.geo_context,
                source_is_file = lambda: stream_mgr.is_file_source,
                on_segment_done = lambda seg: stream_mgr.segment_done("motion", seg),
                analyst        = analyst,
            )
        else:
            _state["motion_enabled"] = False

        _state["video_files"] = list(_state.get("video_files", []))  # keep existing
        _start_fresh_stream_map(paths)
        logger.info("Stream started: url=%s lat=%s lon=%s", url, lat, lon)
        return JSONResponse({"ok": True, "motion": motion_on})
    except Exception as e:
        logger.error("Stream start error: %s", e)
        return JSONResponse({"ok": False, "error": str(e)})


@rt("/stream/stop", methods=["POST"])
def stream_stop():
    """Stop the live stream."""
    from starlette.responses import JSONResponse
    _bg_worker.stop()
    _od_worker.clear()
    _motion_worker.stop()
    stream_mgr.stop()
    from core import confidence_stats as _cstats
    _paths = _state.get("mission_paths")
    if _paths:
        _cstats.finalize_run(_paths.detections)
    return JSONResponse({"ok": True})


@rt("/stream/status")
def stream_status():
    """Poll endpoint for stream state."""
    from starlette.responses import JSONResponse
    st = dict(stream_mgr.status())
    st["motion"] = _motion_worker.active
    return JSONResponse(st)


@rt("/hls/{filename}")
def serve_hls(filename: str):
    """Serve HLS playlist and segment files."""
    from starlette.responses import Response
    paths = _state.get("mission_paths")
    if not paths:
        return Response("No active mission", status_code=404)
    hls_dir  = paths.uploads.parent / "hls"
    hls_file = hls_dir / Path(filename).name   # sanitise
    if not hls_file.exists():
        return Response("Not found", status_code=404)
    suffix = hls_file.suffix.lower()
    mime = {".m3u8": "application/vnd.apple.mpegurl",
            ".ts":   "video/mp2t"}.get(suffix, "application/octet-stream")

    if suffix == ".m3u8":
        # Read into memory before responding — avoids a race with ffmpeg, which
        # continuously rewrites the playlist.  FileResponse stats the file to
        # set Content-Length and then streams the body; if ffmpeg shortens the
        # file between those two operations Starlette raises:
        #   RuntimeError: Response content shorter than Content-Length
        try:
            content = hls_file.read_bytes()
        except OSError:
            return Response("Not found", status_code=404)
        return Response(content, media_type=mime,
                        headers={"Cache-Control": "no-cache"})

    return FileResponse(str(hls_file), media_type=mime,
                        headers={"Cache-Control": "no-cache"})


@rt("/readiness")
def readiness():
    """Whether a stream can start now: models loaded and the mission request parsed.
    Polled by the navbar while its Start button shows "Preparing…"."""
    if stream_mgr.running:
        return {"ready": True, "text": ""}
    if not _warmup["started"]:
        _start_model_warmup()
    if not _warmup["ready"].is_set():
        secs  = time.time() - _warmup["t0"]
        parts = ", ".join(f"{k} {v.split(' (')[0]}" for k, v in _warmup["parts"].items())
        return {"ready": False, "text": f"Loading models: {parts} · {secs:.0f} s"}
    cfg = _mission_config_error()
    if cfg:
        return {"ready": False, "text": cfg, "label": "Start"}
    if _mission_not_ready():
        return {"ready": False, "text": "Reading the mission request…"}
    busy = _analysis_not_finished()
    if busy:
        return {"ready": False, "text": busy, "label": "Analysing…"}
    return {"ready": True, "text": ""}


@rt("/serve_stream_frame")
def serve_stream_frame():
    """
    Serve the most recently extracted stream frame as a JPEG.
    Cache-Control: no-store ensures the browser never reuses a cached copy —
    each call to this endpoint always returns the latest frame.
    """
    from starlette.responses import Response
    current = _state.get("stream_current_frame")
    if not current:
        return Response("No frame yet", status_code=404)
    p = Path(current)
    if not p.exists():
        return Response("Frame not found", status_code=404)
    return FileResponse(str(p), media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@rt("/stream/frame_count")
def stream_frame_count():
    """Tiny HTMX fragment: the frame counter string shown in the streaming Video panel."""
    return f"{stream_mgr.status()['frame_count']} frames"


@rt("/stream/updates")
def stream_updates():
    """
    JSON polling endpoint consumed by setInterval in startStream() JS.
    Returns {running, pending, frame_count, chat_html}.
    pending=True signals the client to refresh map + detections + frame image.
    chat_html is HTML to append to the chat panel (empty string when no updates).
    """
    pending = _state.pop("_stream_updates_pending", False)
    # Drain the chat queue — consume all pending messages in one response
    chat_msgs = _state.pop("stream_chat_queue", [])
    src_running = stream_mgr.running
    od_busy     = not _od_worker.idle()
    vlm_waiting = _track_vlm.pending()      # track checks and motion static checks
    motion_left = _motion_worker.backlog()  # motion detection runs behind the source
    if src_running:
        status_text = "● LIVE  PROCESSING"
    elif od_busy or vlm_waiting or motion_left:
        parts = (["detecting the last frame"] if od_busy else []) + \
                ([f"{vlm_waiting} track(s) waiting for the VLM"] if vlm_waiting else []) + \
                ([f"motion detection on {motion_left} segment(s)"] if motion_left else [])
        status_text = "■ SOURCE ENDED · " + ", ".join(parts)
    else:
        status_text = "■ SOURCE ENDED · analysis complete"
    return {
        # keep refreshing until done: the same conditions as _analysis_not_finished()
        "running":     src_running or od_busy or bool(vlm_waiting) or bool(motion_left),
        "source_ended": not src_running,
        "status_text": status_text,
        "pending":     bool(pending),
        "frame_seq":   _state.get("stream_frame_seq", 0),
        "frame_count": stream_mgr.status()["frame_count"],
        "chat_html":   "".join(chat_msgs),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routes — Phase D: Object tracking
# ─────────────────────────────────────────────────────────────────────────────

@rt("/track", methods=["POST"])
async def track(request: Request):
    """
    Dense object tracking over all mission frames.
    Body: {query: "track all vehicles", confidence: 0.15}
    Fires as a background task; progress streamed via /track_progress.
    """
    from starlette.responses import JSONResponse
    body  = await request.json()
    query = (body.get("query") or "").strip()
    conf  = float(body.get("confidence", 0.15))

    if not query:
        return JSONResponse({"ok": False, "error": "query required"})

    paths = _state.get("mission_paths")
    if not paths:
        return JSONResponse({"ok": False, "error": "No active mission"})

    if not _state.get("ingested"):
        return JSONResponse({"ok": False, "error": "Ingest video frames first"})

    _state["tracking"]      = True
    _state["track_progress"] = 0
    _state["track_total"]    = 0
    _state["track_query"]    = query

    import threading
    threading.Thread(
        target=_tracking_background,
        args=(query, conf, paths),
        daemon=True,
    ).start()

    return JSONResponse({"ok": True, "message": f"Tracking started for: {query}"})


def _tracking_background(query: str, confidence: float, paths) -> None:
    """Tracking is now integrated into run_detection_pipeline — this stub kept for
    backward-compat with the /start_tracking route."""
    logger.info(
        "Tracking is handled automatically by run_detection_pipeline. "
        "Re-run a query to detect and track objects across all frames."
    )
    return




@rt("/track_progress")
def track_progress():
    """Poll endpoint for tracking progress."""
    from starlette.responses import JSONResponse
    return JSONResponse({
        "running":   _state.get("tracking", False),
        "done":      _state.get("track_progress", 0),
        "total":     _state.get("track_total", 0),
        "n_tracks":  _state.get("track_done"),
        "error":     _state.get("track_error"),
        "query":     _state.get("track_query", ""),
    })


@rt("/track_clear", methods=["POST"])
def track_clear():
    """Remove tracks for the active mission and rebuild the map."""
    from starlette.responses import JSONResponse
    paths = _state.get("mission_paths")
    if paths:
        tf = paths.maps / "tracks.json"
        if tf.exists():
            tf.unlink()
    _build_map()
    for k in ("tracking", "track_progress", "track_total",
              "track_done", "track_error", "track_query"):
        _state.pop(k, None)
    return JSONResponse({"ok": True})

@rt("/serve_video")
def serve_video(filename: str = ""):
    """
    Range-aware video serving via query param: /serve_video?filename=foo.mp4
    NOTE: do not name the param 'f' — FastHTML uses 'f' internally in _handle().
    """
    logger.info("serve_video called: filename=%s", filename)
    if not filename:
        from starlette.responses import Response
        return Response("Missing filename", status_code=400)
    paths = _state.get("mission_paths")
    if paths is None:
        logger.warning("serve_video: mission_paths is None")
        from starlette.responses import Response
        return Response("No active mission", status_code=404)
    video_file = paths.uploads / Path(filename).name   # sanitise — no path traversal
    logger.info("serve_video: resolved=%s exists=%s", video_file, video_file.exists())
    if not video_file.exists():
        from starlette.responses import Response
        return Response("Video not found", status_code=404)
    suffix = video_file.suffix.lower()
    mime = {"mp4": "video/mp4", "mov": "video/quicktime",
            "avi": "video/x-msvideo", "mkv": "video/x-matroska"}.get(suffix[1:], "video/mp4")
    return FileResponse(str(video_file), media_type=mime,
                        headers={"Accept-Ranges": "bytes"})




@rt("/detections_ready")
def detections_ready():
    """Lightweight poll: returns True once background replay has populated detections."""
    from starlette.responses import JSONResponse
    return JSONResponse({
        "ready":  _state.get("detections_ready", len(_state["detections"]) > 0),
        "count":  len(_state["detections"]),
    })

@rt("/video_ping")
def video_ping():
    """Diagnostic: confirms the video route layer is reachable."""
    from starlette.responses import JSONResponse
    logger.info("video_ping hit")
    return JSONResponse({"ok": True, "videos": _state.get("video_files", [])})

@rt("/video_panel")
def video_panel_content():
    """HTMX: returns the video panel inner HTML for the active mission."""
    video_files = _state.get("video_files", [])
    paths       = _state.get("mission_paths")
    m           = _get_active_mission()
    src         = (m.source if m else "") or ""
    src_is_file = _is_local_video(src)

    if paths is None or not (video_files or src_is_file):
        if src and not src_is_file and _is_url(src):
            hint = "Source is a live URL: press Start to see it here."
        elif src:
            hint = _source_problem(src) or ""
        else:
            hint = "No Source for this mission yet: set one in Mission settings (⚙)."
        return (
            Div(
                Span("Video Playback",
                     style="font-family:var(--font-head);font-size:13px;font-weight:700;"
                           "color:var(--blue);letter-spacing:.06em"),
                Span("x", cls="video-panel-close", onclick="closeVideoPanel()"),
                cls="video-panel-header",
            ),
            Div(hint, cls="video-empty"),
        )

    if src_is_file:                       # the mission's Source (what Start runs)
        vpath   = Path(src)
        vfile   = vpath.name
        vurl    = f"/serve_source?v={int(vpath.stat().st_mtime)}"
    else:                                 # a video uploaded the older way
        vfile   = video_files[0]
        vpath   = paths.uploads / vfile
        vurl    = f"/serve_video?filename={vfile}"
    dur_msg = ""
    try:
        import cv2 as _cv
        cap  = _cv.VideoCapture(str(vpath))
        fps_v = cap.get(_cv.CAP_PROP_FPS) or 30
        nf    = cap.get(_cv.CAP_PROP_FRAME_COUNT) or 0
        secs  = int(nf / fps_v)
        dur_msg = f"{secs//60}:{secs%60:02d}"
        cap.release()
    except Exception:
        pass


    return (
        Div(
            Span(f"Video — {vfile[:26]}",
                 style="font-family:var(--font-head);font-size:13px;font-weight:700;"
                       "color:var(--blue);letter-spacing:.06em;overflow:hidden;"
                       "text-overflow:ellipsis;white-space:nowrap"),
            Span("x", cls="video-panel-close", onclick="closeVideoPanel()"),
            cls="video-panel-header",
        ),
        Div(
            NotStr(
                f'<video id="tae-video" controls preload="metadata"'
                f' src="{vurl}"'
                f' onloadedmetadata="onVideoMeta()"'
                f' ontimeupdate="onVideoTime()"'
                f' style="width:100%;display:block;max-height:280px;'
                f'object-fit:contain;background:#000">'
                f'Your browser does not support HTML5 video.</video>'
            ),
            Canvas(id="bbox-canvas", cls="bbox-overlay"),
            cls="video-wrap",
        ),
        Div(
            Div(
                Span("Timeline",
                     style="color:var(--muted);font-size:9px;letter-spacing:.1em;"
                           "text-transform:uppercase"),
                Span(dur_msg, id="vtime",
                     style="color:var(--muted);font-size:9px"),
                style="display:flex;justify-content:space-between;margin-bottom:5px",
            ),
            Canvas(
                id="timeline-canvas",
                cls="timeline-canvas",
                onclick="seekVideo(event)",
                style="width:100%;height:36px",
            ),
            cls="timeline-wrap",
        ),
    )

_motion_placeholder: bytes | None = None

@rt("/motion/frame")
def motion_frame():
    from starlette.responses import Response
    global _motion_placeholder
    frame_bytes = _state.get("motion_last_frame")
    if not frame_bytes:
        if _motion_placeholder is None:
            import numpy as _np
            _ok, _buf = cv2.imencode(".jpg", _np.zeros((2, 2, 3), dtype=_np.uint8))
            _motion_placeholder = _buf.tobytes() if _ok else b""
        frame_bytes = _motion_placeholder
    return Response(
        content=frame_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )

@rt("/motion/status")
def motion_status():
    """HTMX fragment: track count badge for Monitor panel footer."""
    n = len(_state.get("motion_tracks", {}))
    fc = _state.get("motion_frame_count", 0)
    return Span(f"{n} tracks · {fc} frames", id="monitor-track-count")

@rt("/video_detections")
def video_detections():
    """JSON: detections enriched with video timestamps for the timeline."""
    from starlette.responses import JSONResponse
    frame_ts = _state.get("frame_timestamps", {})
    result   = []
    for det_id, det in _state["detections"].items():
        source = det.get("source", "")
        ts_ms  = frame_ts.get(source)
        if ts_ms is None:
            parent = det.get("parent_path", "")
            ts_ms  = frame_ts.get(Path(parent).name)
        result.append({
            "id":           det_id,
            "timestamp_ms": ts_ms,
            "lat":          det.get("lat"),
            "lon":          det.get("lon"),
            "color":        det.get("color", "#4ade80"),
            "confirmed":    det.get("confirmed", False),
            "label":        det.get("label", "")[:60],
            "query":        det.get("query", "")[:60],
            "bbox":         det.get("bbox"),
            "tile_x":       det.get("tile_x", 0),
            "tile_y":       det.get("tile_y", 0),
            "tile_w":       det.get("tile_w", 640),
            "tile_h":       det.get("tile_h", 640),
        })
    return JSONResponse(result)



@rt("/detections_panel_content")
def detections_panel_content():
    """HTMX: renders the detection list for the Detection panel."""
    dets     = _state.get("detections", {})
    frame_ts = _state.get("frame_timestamps", {})

    if not dets:
        return Div(
            I(cls="fas fa-bullseye"),
            P("No detections yet — run a query.", cls="empty-txt"),
            cls="empty-state",
        )

    rows = []
    for det_id, det in dets.items():
        label     = det.get("label", "Unknown")[:52]
        color     = det.get("color", "#4ade80")
        lat       = det.get("lat", 0)
        lon       = det.get("lon", 0)
        confirmed = det.get("confirmed", False)
        source    = det.get("source", "")
        ts_ms     = frame_ts.get(source)
        if ts_ms is None:
            ts_ms = frame_ts.get(Path(det.get("parent_path", "")).name)

        ts_str = ""
        if ts_ms is not None:
            s = int(ts_ms / 1000)
            ts_str = f"{s // 60}:{s % 60:02d}"

        vst = det.get("vlm_status", "n/a")
        if vst == "confirmed":
            dot, dot_color = "●", color
            vlm_txt = f"VLM ✓ {det.get('vlm_confidence', 0.0):.2f}"
        elif vst in ("queued", "pending"):
            dot, dot_color = "◌", "#9ca3af"
            vlm_txt = "VLM pending"
        elif vst == "rejected":
            dot, dot_color = "✕", "#f87171"
            vlm_txt = f"VLM ✗ {det.get('vlm_confidence', 0.0):.2f}"
        elif vst == "error":
            dot, dot_color = "!", "#fbbf24"
            vlm_txt = "VLM error"
        else:
            dot, dot_color = ("●" if confirmed else "○"), color
            vlm_txt = ""
        n_frames = det.get("source_count", 1)
        meta = " · ".join(x for x in (ts_str or source[:24],
                                      f"{n_frames} frames" if n_frames and n_frames > 1 else "",
                                      vlm_txt) if x)
        onclick = (
            f"selectDetection('{det_id}',{lat},{lon},"
            + (str(ts_ms) if ts_ms is not None else "null")
            + ")"
        )

        rows.append(Div(
            Span(dot, style=f"color:{dot_color};font-size:14px;flex-shrink:0;line-height:1",
                 title=f"VLM: {vst}"),
            Div(
                Div(label, cls="det-row-label"),
                Div(meta, cls="det-row-meta"),
                style="flex:1;min-width:0",
            ),
            id=f"det-row-{det_id}",
            cls="det-row",
            onclick=onclick,
        ))

    return Div(*rows, cls="det-rows-wrap")


@rt("/set_map_focus")
def set_map_focus(det_id: str = ""):
    """Recentre map on a specific detection; called by selectDetection()."""
    from starlette.responses import JSONResponse
    det = _state.get("detections", {}).get(det_id)
    if det:
        _state["map_center"] = [det["lat"], det["lon"]]
        _state["map_zoom"]   = 18
        _build_map()
    return JSONResponse({"ok": bool(det)})

@rt("/map")
def serve_map():
    paths = _state.get("mission_paths")
    if paths is None:
        from starlette.responses import Response
        return Response("<html><body>No active mission</body></html>",
                        media_type="text/html")
    map_file = paths.maps / "map.html"
    if not map_file.exists():
        _build_map()
    from starlette.responses import Response
    # read the whole file, then send it: the map is rewritten every few seconds while
    # streaming, and FileResponse would send a size taken before the rewrite
    try:
        content = map_file.read_bytes()
    except OSError:
        return Response("Map not ready", status_code=503)
    return Response(content, media_type="text/html",
                    headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@rt("/map/version")
def map_version():
    """Version of the saved map (ms timestamp); the page reloads the map only when it changed."""
    return {"version": _state.get("map_version")}

@rt("/tile_img/{key}")
def serve_tile_img(key: str):
    from starlette.responses import Response
    data = _tile_img_cache.get(key)
    if data is None:
        return Response("Tile not in cache.", status_code=404)
    return Response(content=data, media_type="image/jpeg")


@rt("/frame_img/{det_id}")
def serve_frame_img(det_id: str):
    from starlette.responses import Response
    data = _frame_img_cache.get(det_id)
    if data is None:
        return Response("Frame not rendered yet.", status_code=404)
    return Response(content=data, media_type="image/jpeg")


@rt("/segments/{filename}")
def serve_segment(filename: str):
    """Serve segment visualisation images from the active mission's segments dir."""
    from starlette.responses import Response
    paths = _state.get("mission_paths")
    if paths is None:
        return Response("No active mission.", status_code=404)
    seg_file = paths.segments / filename
    if not seg_file.exists():
        return Response("Not found.", status_code=404)
    suffix = seg_file.suffix.lower()
    mime   = "image/png" if suffix == ".png" else "image/jpeg"
    return Response(content=seg_file.read_bytes(), media_type=mime)


# ─────────────────────────────────────────────────────────────────────────────
# Routes — missions
# ─────────────────────────────────────────────────────────────────────────────

@rt("/missions/{mission_id}/drawer")
def mission_settings_drawer(mission_id: str):
    """Return settings drawer content for an existing mission (or new-mission form)."""
    if mission_id == "new":
        return _settings_drawer_content(None, is_new=True)
    m = mission_mgr.get(mission_id)
    if not m:
        return P("Mission not found.", style="padding:16px;color:var(--danger)")
    return _settings_drawer_content(m, is_new=False)


@rt("/missions/new/drawer")
def mission_new_drawer():
    """Return settings drawer content for creating a new mission."""
    return _settings_drawer_content(None, is_new=True)


def _run_active() -> bool:
    """Anything still working for the active mission: the source, the detector, VLM
    track checks or motion detection on segments not processed yet (these keep
    going after the source ends)."""
    return (stream_mgr.running or not _od_worker.idle()
            or (_track_vlm.enabled and _track_vlm.pending() > 0)
            or _motion_worker.backlog() > 0)


def _end_run(reason: str) -> None:
    """End everything working for the active mission before it stops being active
    (switch, archive, delete).  Every worker writes into the *active* mission's state
    and folder, so a worker left running would write into the next mission.

    The source, the motion worker (which saves its tracks into its own folder) and
    the tile worker stop; queued detector frames and VLM checks are dropped; the
    frame being detected is allowed to finish (it belongs to this mission)."""
    if not (_run_active() or _motion_worker.active):   # an idle motion worker still
        return                                          # holds this mission's folder
    logger.info("Ending the run of mission '%s' (%s)", _state.get("mission_name"), reason)
    _run_epoch[0] += 1                  # detector jobs queued before now are dropped
    _od_worker.clear()
    _bg_worker.stop()
    if stream_mgr.running:
        stream_mgr.stop()
    _motion_worker.stop()
    if not _od_worker.wait_idle(timeout_s=60):
        logger.warning("Detector still busy after 60 s; its frame may be lost")
    _track_vlm.reset()                  # queued checks dropped, a running one discarded
    paths = _state.get("mission_paths")
    if paths:
        try:
            from core import confidence_stats as _cstats
            _cstats.finalize_run(paths.detections)
            _save_detections(paths.detections)
        except Exception as exc:
            logger.warning("Saving the ended run failed: %s", exc)


def _switch_mission(m: Mission) -> None:
    """Make `m` the active mission, ending the previous mission's run first."""
    if m.id != _state.get("mission_id"):
        _end_run(f"switching to '{m.name}'")
    _activate_mission(m)


@rt("/missions/{mission_id}/activate", methods=["POST"])
def mission_activate(mission_id: str):
    m = mission_mgr.get(mission_id)
    if m:
        _switch_mission(m)
    return ""   # caller reloads the page (missionActionDone)


@rt("/missions", methods=["POST"])
async def mission_create(request: Request):
    from starlette.responses import Response
    form    = await request.form()
    name    = (form.get("name") or "Unnamed").strip()
    intents = form.getlist("intents")
    source  = _strip_quotes(form.get("source") or "")
    problem = _source_problem(source)
    if problem:
        return Response(problem, status_code=400)
    mid   = uuid.uuid4().hex
    paths = MissionPaths.for_mission(settings.DATA_DIR, _mission_folder(name, mid))
    definition = (form.get("definition") or "").strip()
    m = mission_mgr.create(
        name             = name,
        upload_path      = str(paths.uploads),
        lancedb_path     = str(paths.lancedb),
        segments_db_path = str(paths.segments / "segments.db"),
        allowed_intents  = intents or ["object_detection"],
        mission_id       = mid,
    )
    if definition or source:
        mission_mgr.update(m.id, definition=definition or None, source=source or None)
        m = mission_mgr.get(m.id) or m
    # blocking work (LanceDB, map) runs off the event loop, so other requests keep flowing
    await run_in_threadpool(_switch_mission, m)
    return ""   # caller reloads the page (missionActionDone)


@rt("/missions/{mission_id}", methods=["PATCH"])
async def mission_update(mission_id: str, request: Request):
    from starlette.responses import Response
    form    = await request.form()
    name    = (form.get("name") or "").strip() or None
    intents = form.getlist("intents") or None
    # a field sent empty clears it; a field not sent is left as it is
    definition = (form.get("definition") or "").strip() if "definition" in form else None
    source     = _strip_quotes(form.get("source") or "") if "source" in form else None
    cur = mission_mgr.get(mission_id)
    if cur is None:
        return Response("Mission not found.", status_code=404)
    problem = _source_problem(source or "")
    if problem:
        return Response(problem, status_code=400)
    # what the run uses cannot change under it: refuse, rather than half-apply
    if mission_id == _state.get("mission_id") and _run_active():
        changed = [lbl for lbl, new, old in (
            ("intents",    intents,    cur.allowed_intents),
            ("definition", definition, cur.definition),
            ("source",     source,     cur.source)) if new is not None and new != old]
        if changed:
            return Response("Stop the run first: " + ", ".join(changed) +
                            " cannot change while the mission is running or finishing "
                            "its analysis. The name can.", status_code=409)
    mission_mgr.update(mission_id, name=name, allowed_intents=intents,
                       definition=definition, source=source)
    # Keep live state in sync if this is the active mission
    if mission_id == _state.get("mission_id") and (definition is not None or intents):
        m = mission_mgr.get(mission_id)
        if m:
            _state["mission_name"] = m.name
            _prepare_mission(m)
    # Update live display name if it's the active mission
    if mission_id == _state.get("mission_id"):
        if name:
            _state["mission_name"] = name
    return ""


@rt("/missions/{mission_id}/archive", methods=["POST"])
def mission_archive(mission_id: str):
    # If archiving the active mission, fall back to another active one
    if mission_id == _state.get("mission_id"):
        mission_mgr.archive(mission_id)
        others = mission_mgr.list_active()
        if others:
            _switch_mission(others[0])
    else:
        mission_mgr.archive(mission_id)
    return ""


@rt("/missions/{mission_id}/delete", methods=["POST"])
async def mission_delete(mission_id: str, request: Request):
    from starlette.responses import Response
    form         = await request.form()
    confirm_name = (form.get("del-confirm-input") or "").strip()
    m = mission_mgr.get(mission_id)
    if not m:
        return Response("Mission not found.", status_code=404)
    if confirm_name != m.name:
        logger.warning("Delete rejected: typed %r != %r", confirm_name, m.name)
        return Response(f'Type the mission name "{m.name}" exactly to delete it.',
                        status_code=400)
    await run_in_threadpool(_delete_mission, m)
    return ""   # caller reloads the page (missionActionDone)


def _delete_mission(m: Mission) -> None:
    """Delete a mission: leave it first (stream stopped, LanceDB switched to another
    mission), then drop its record, then its folders. Removing the folders of the
    active mission first fails on Windows, where its LanceDB files are still open."""
    mission_id = m.id
    folder     = _mission_dir(m)
    if mission_id == _state.get("mission_id"):
        others = [o for o in mission_mgr.list_active() if o.id != mission_id]
        if others:
            _switch_mission(others[0])
        else:
            # edge-case: no missions left → create Default
            _end_run("deleting the last mission")
            _mid   = uuid.uuid4().hex
            _paths = MissionPaths.for_mission(settings.DATA_DIR, _mission_folder("Default", _mid))
            new_m = mission_mgr.create(
                name             = "Default",
                upload_path      = str(_paths.uploads),
                lancedb_path     = str(_paths.lancedb),
                segments_db_path = str(_paths.segments / "segments.db"),
                allowed_intents  = ["object_detection"],
                mission_id       = _mid,
            )
            _activate_mission(new_m)
    mission_mgr.delete(mission_id)

    # Wipe data directory — name-based folder scheme, plus legacy bare-ID path
    data_root = Path(settings.DATA_DIR) / folder
    legacy    = Path(settings.DATA_DIR) / mission_id
    for d in {data_root, legacy}:
        if d.exists():
            failed: list[str] = []
            if sys.version_info >= (3, 12):
                shutil.rmtree(str(d), onexc=lambda _f, path, _e: failed.append(path))
            else:
                shutil.rmtree(str(d), onerror=lambda _f, path, _e: failed.append(path))
            if failed:
                logger.warning("Mission '%s' deleted, but %d file(s) could not be removed "
                               "from %s (still in use?): %s", m.name, len(failed), d,
                               failed[:3])


@rt("/missions/archived")
def missions_archived():
    """Append archived mission items into the dropdown."""
    archived = mission_mgr.list_archived()
    items = []
    for m in archived:
        items.append(
            Div(
                Span(cls="sdot", style="background:var(--muted)"),
                Span(m.name, cls="m-item-name", style="color:var(--muted)"),
                Span("archived", cls="m-item-date"),
                cls="m-item",
                hx_post=f"/missions/{m.id}/activate",
                **_MISSION_ACTION,
            )
        )
    return *items,


# ─────────────────────────────────────────────────────────────────────────────
# Routes — ingestion
# ─────────────────────────────────────────────────────────────────────────────
def _ingest_background(saved_images: list[str], meta_file: Path, meta: dict):
    from core.sim_provider import SimD3Environment
    from core.ingestion import run_ingestion
    try:
        db.initialize_table(vector_dim=settings.CLIP_DIM)
        sim   = SimD3Environment(str(meta_file))
        _m    = _get_active_mission()
        embed = needs_embeddings(_m.allowed_intents if _m else [])
        total = len(sim.frame_names)
        logger.info("Starting ingestion (%s rows, CLIP %s)…",
                    settings.OD_INPUT_MODE, "on" if embed else "off")

        def _on_frame(idx: int, name: str):
            _state["ingest_progress"] = f"frame {idx} of {total} — {name}"

        tiles_ok, frames_failed = run_ingestion(sim, spatial, _main_get_search_lib, db,
                                                on_frame=_on_frame, embed=embed)
        logger.info(f"Ingestion done — {tiles_ok} tiles, {frames_failed} failed.")

        try:
            df           = db.table.to_pandas()
            total_frames = df["parent_path"].nunique()
            lats = df.groupby("parent_path")["lat"].first().tolist()
            lons = df.groupby("parent_path")["lon"].first().tolist()
            if lats and lons:
                import statistics as _st
                _state["map_center"] = [_st.median(lats), _st.median(lons)]
                _state["map_zoom"]   = 16
        except Exception:
            total_frames = _state["frame_count"]

        _state["frame_count"] = total_frames
        _state["ingested"]    = True
        _state["tile_count"]  = tiles_ok
        _state["detections"]  = {}
        _build_map()

        # ── Auto-analysis against mission definition ──────────────────────────
        # Runs AFTER full ingestion — wrapped in its own try/except so a
        # failure here never masks a successful ingestion in the UI message.
        auto_summary = ""
        try:
            mid = _state.get("mission_id")
            if mid:
                m = mission_mgr.get(mid)
                if m and m.definition:
                    _state["ingest_progress"] = (
                        f"Auto-analyzing: '{m.definition[:50]}'..."
                    )
                    color = _MARKER_COLORS[
                        _state["query_color_idx"] % len(_MARKER_COLORS)
                    ]
                    _state["query_color_idx"] += 1
                    # Same parameters as a manual query — CLIP handles
                    # scanning the full index, VLM sees only the top matches.
                    _classified = intent_clf.classify(m.definition)
                    _tracks, _err = handle_object_detection(
                        m.definition, _classified.params, color, analyst, db
                    )
                    mission_mgr.update(mid, scene_context=m.definition)
                    _state["last_query"]       = m.definition
                    _state["detections_ready"] = True

                    if not _err and _tracks:
                        _new_det_ids = commit_tracks(_tracks, color)
                        flush_to_map(_new_det_ids, _tracks, color)
                        if _classified.params.intent == "object_detection":
                            _track_vlm.submit_tracks(_tracks, _classified.params)

                    snip = m.definition[:40] + (
                        "..." if len(m.definition) > 40 else ""
                    )
                    auto_summary = (
                        f"Auto-analysis: {len(_tracks)} object(s) found for '{snip}'."
                        if _tracks
                        else f"Auto-analysis complete — no objects confirmed for '{snip}'."
                    )
                    logger.info(auto_summary)
        except Exception as ae:
            logger.error("Auto-analysis failed (ingestion was successful): %s", ae)
            auto_summary = "Auto-analysis failed — you can still query manually."

        # Tracking is now integrated into run_detection_pipeline (query-time).
        # No separate post-ingestion tracking pass needed.

        _state["ingest_msg"] = (
            f"Indexed {total_frames} frame(s). "
            + (auto_summary if auto_summary else "Theater is ready — query below.")
        )
        _state["ingesting"]  = False   # signal poll to deliver the message
    except Exception as e:
        logger.error(f"Background ingestion failed: {e}", exc_info=True)
        _state["ingesting"]  = False
        _state["ingest_msg"] = f"Ingestion failed: {e}"


@rt("/upload", methods=["POST"])
async def upload(request: Request):
    from starlette.requests import ClientDisconnect
    paths = _state.get("mission_paths")
    if paths is None:
        return _msg("⚠️  No active mission — create one first.", "sys")
    wait_msg = _models_not_ready()
    if wait_msg:
        return _msg(f"⏳ {wait_msg}", "sys")

    try:
        form  = await request.form()
        files = form.getlist("files")
    except ClientDisconnect:
        return _msg(
            "⚠️  Upload failed: connection dropped. "
            "Try fewer images at once (10 max recommended).", "sys"
        )

    if not files or all(not f.filename for f in files):
        return _msg("⚠️  No files received.", "sys")

    # ── Save files, separate by type ────────────────────────────────────────
    saved_images: list[str] = []   # all JPEG paths entering the pipeline
    video_files:  list[Path] = []  # raw video files
    srt_files:    dict[str, Path] = {}  # stem.lower() → .SRT path
    meta: dict = {}  # pre-populated from SRT for video frames

    for f in files:
        if not f.filename:
            continue
        fname  = Path(f.filename).name
        suffix = Path(fname).suffix.lower()
        dest   = paths.uploads / fname
        dest.write_bytes(await f.read())
        if suffix == ".srt":
            srt_files[Path(fname).stem.lower()] = dest
            logger.info(f"SRT sidecar saved: {fname}")
        elif suffix in {".mp4", ".mov", ".avi", ".mkv"}:
            video_files.append(dest)
        elif suffix in {".jpg", ".jpeg", ".png"}:
            saved_images.append(str(dest))

    # ── Process video files with telemetry-aware sampler ─────────────────────
    for video_path in video_files:
        # Find matching SRT (uploaded in same batch or already on disk)
        srt_path = srt_files.get(video_path.stem.lower())
        if not srt_path:
            for ext in (".SRT", ".srt"):
                candidate = video_path.with_suffix(ext)
                if candidate.exists():
                    srt_path = candidate
                    break

        srt_frames = None
        if getattr(settings, "TELEMETRY_VIA_DRONGO", True):
            # drongo's readers first: they decode current DJI gimbal angles correctly
            try:
                from core.georef import srt_frames_from_video
                srt_frames = srt_frames_from_video(video_path, srt_path, step_ms=33)
                if srt_frames:
                    logger.info(f"Telemetry (drongo) for '{video_path.name}': {len(srt_frames)} frames")
            except Exception as e:
                logger.warning(f"drongo telemetry failed for {video_path.name}: {e}")
        if srt_frames:
            pass
        elif srt_path:
            try:
                srt_frames = _srt_parser.parse(srt_path)
                logger.info(
                    f"SRT loaded for '{video_path.name}': "
                    f"{len(srt_frames)} telemetry frames"
                )
            except Exception as e:
                logger.warning(f"SRT parse failed for {srt_path}: {e}")
        else:
            # No SRT sidecar — try direct protobuf decode of the djmd stream first
            # (per-frame, no exiftool), then fall back to exiftool single-fix.
            srt_frames = _proto_parser.parse(video_path)
            if srt_frames:
                logger.info(
                    f"djmd protobuf telemetry loaded for '{video_path.name}': "
                    f"{len(srt_frames)} frames"
                )
            else:
                # Proto parser failed (non-wm265e proto or extraction error);
                # exiftool gives at least a single GPS fix for all frames.
                srt_frames = _embedded_parser.parse(video_path)
                if srt_frames:
                    logger.info(
                        f"Embedded telemetry (exiftool) loaded for '{video_path.name}': "
                        f"{len(srt_frames)} frame(s)"
                    )
                else:
                    logger.warning(
                        f"No telemetry for '{video_path.name}' — "
                        f"no .SRT, no djmd stream, no exiftool data."
                    )

        try:
            frame_pairs = _video_sampler.sample_file(
                video_path         = video_path,
                out_dir            = paths.uploads,
                srt_frames         = srt_frames,
                interval_sec       = getattr(settings, "VIDEO_SAMPLE_INTERVAL_SEC", 2.0),
                adaptive           = getattr(settings, "VIDEO_ADAPTIVE_SAMPLING", True),
                target_overlap_pct = getattr(settings, "VIDEO_TARGET_OVERLAP_PCT", 60.0),
                sensor_w_mm        = settings.SENSOR_WIDTH_MM,
                focal_mm           = settings.FOCAL_LENGTH_MM,
            )
        except Exception as e:
            logger.error(f"Video sampling failed for {video_path}: {e}")
            continue

        # Track video file for playback panel
        if video_path.name not in _state["video_files"]:
            _state["video_files"].append(video_path.name)

        for jpeg_path, srt_frame in frame_pairs:
            saved_images.append(str(jpeg_path))
            if srt_frame is not None:
                # Store frame timestamp for timeline
                _state["frame_timestamps"][jpeg_path.name] = (
                    srt_frame.timestamp_ms
                )
                # Peek at image dimensions for the meta entry
                img = cv2.imread(str(jpeg_path))
                if img is not None:
                    h, w = img.shape[:2]
                    meta[jpeg_path.name] = _srt_parser.to_meta_entry(
                        srt_frame, jpeg_path, w, h
                    )

        # Persist timestamps so they survive server restarts
        if _state["frame_timestamps"]:
            ts_file = paths.uploads / "frame_timestamps.json"
            try:
                ts_file.write_text(
                    json.dumps(_state["frame_timestamps"]), encoding="utf-8"
                )
            except Exception as e:
                logger.warning("Could not save frame_timestamps.json: %s", e)

    if not saved_images:
        return _msg("⚠️  No processable files found in upload.", "sys")

    # ── Extract XMP metadata from still images not already covered by SRT ─────
    gen = TAESimGenerator(str(paths.uploads), str(paths.uploads))
    for img_path in saved_images:
        name = Path(img_path).name
        if name in meta:
            continue   # already populated from SRT
        try:
            entry = gen._extract_dji_data(Path(img_path))
            if entry:
                meta[name] = entry
        except Exception as e:
            logger.warning(f"XMP extraction failed for {img_path}: {e}")

    if not meta:
        return _msg(
            "⚠️  No telemetry found. For video, upload the .SRT sidecar file "
            "alongside the .MP4. For images, ensure DJI XMP metadata is present.",
            "sys"
        )

    meta_file = paths.sim_metadata
    meta_file.write_text(json.dumps(meta))

    lats = [v["lat"] for v in meta.values() if v.get("lat") not in (None, 0.0)]
    lons = [v["lon"] for v in meta.values() if v.get("lon") not in (None, 0.0)]
    if lats and lons:
        import statistics as _st
        _state["map_center"] = [_st.median(lats), _st.median(lons)]
        _state["map_zoom"]   = 16

    # Extract mean AGL altitude for shape-prior scaling in the detection pipeline
    alts = [v.get("alt_m") or v.get("z") or 0 for v in meta.values()]
    alts = [a for a in alts if isinstance(a, (int, float)) and a > 0]
    if alts:
        _state["mean_alt_m"] = sum(alts) / len(alts)
        logger.info("Mean AGL altitude: %.1f m", _state["mean_alt_m"])

    from starlette.background import BackgroundTasks
    _state["ingesting"]   = True
    _state["ingest_msg"]  = None
    _state["frame_count"] = len(meta)
    tasks = BackgroundTasks()
    tasks.add_task(_ingest_background, saved_images, meta_file, meta)

    # If video files are now present, activate the video panel immediately.
    # The panel div is already in the DOM but was rendered without "open"
    # (because video_files was empty at page load time).
    video_activation = Script(
        "showPanel('tae-video-panel');"
        "htmx.ajax('GET','/video_panel',"
        "  {target:'#video-panel',swap:'innerHTML'});"
    ) if _state.get("video_files") else ""

    return (
        _msg(f"{len(saved_images)} image(s) received. Indexing in background…", "sys"),
        Div(
            Span("Indexing... ", cls="pulse-txt"),
            hx_get="/upload_progress",
            hx_trigger="every 2s",
            hx_target="this",
            hx_swap="outerHTML",
        ),
        _status_badge(),
        video_activation,
    ), tasks


@rt("/upload_progress")
def upload_progress():
    if _state.get("ingesting"):
        progress = _state.get("ingest_progress", "")
        label    = f"Indexing {progress}…" if progress else "Indexing…"
        return (
            Div(
                Span(label, cls="pulse-txt"),
                hx_get="/upload_progress",
                hx_trigger="every 2s",
                hx_swap="outerHTML",
            ),
            Script("if(typeof refreshMap==='function') refreshMap();"),
        )

    # ── Ingestion finished (ingesting=False) ──────────────────────────────
    # Video panel load is UNCONDITIONAL — fires regardless of whether
    # ingest_msg is available (decoupled from the one-shot message delivery).
    video_act = Script(
        "showPanel('tae-video-panel');"
        "htmx.ajax('GET','/video_panel',"
        "  {target:'#video-panel',swap:'innerHTML'});"
    ) if _state.get("video_files") else ""

    msg = _state.pop("ingest_msg", None)   # one-shot: deliver message once
    if msg:
        return (
            _msg(msg, "sys"),
            _status_badge(),
            Script("""
                refreshMap();
                htmx.ajax('GET', '/detections_panel_content',
                    {target: '#detections-panel-content', swap: 'innerHTML'});
                if (typeof onVideoMeta === 'function') onVideoMeta();
            """),
            video_act,
        )

    # msg already consumed by a previous poll tick — still load the video panel
    return video_act

# ─────────────────────────────────────────────────────────────────────────────
# SAM2 segmentor (lazy singleton)
# ─────────────────────────────────────────────────────────────────────────────

_segmentor = None

def _get_segmentor():
    """Lazy-load SAM2Segmentor — avoids heavy model init at startup."""
    global _segmentor
    if _segmentor is None:
        from ai.segmentor import SAM2Segmentor
        _segmentor = SAM2Segmentor(
            api_key       = getattr(settings, "REPLICATE_API_KEY", ""),
            model_version = getattr(settings, "SAM_REPLICATE_MODEL", ""),
            max_dim       = getattr(settings, "SAM_MAX_DIM", 1024),
        )
    return _segmentor


# ─────────────────────────────────────────────────────────────────────────────
# Active mission helper
# ─────────────────────────────────────────────────────────────────────────────

def _get_active_mission():
    """Return the Mission object for the current mission_id, or None."""
    mid = _state.get("mission_id")
    if not mid:
        return None
    try:
        return mission_mgr.get(mid)
    except Exception:
        return None


# _handle_anomaly_query moved to ai/query_handlers.py as handle_anomaly_query

# ─────────────────────────────────────────────────────────────────────────────
# Routes — query
# ─────────────────────────────────────────────────────────────────────────────

@rt("/query", methods=["POST"])
async def query(message: str):

    if not message.strip():
        return ""

    user_bubble = _msg(message, "user")
    wait_msg = _models_not_ready()
    if wait_msg:
        return user_bubble, _msg(f"⏳ {wait_msg}", "sys")

    if not _state["ingested"] and db.row_count() == 0:
        return user_bubble, _msg("⚠️  No imagery indexed yet. Upload images first.", "sys")

    _state["ingested"]   = True
    _state["last_query"] = message
    mid = _state.get("mission_id")
    if mid:
        mission_mgr.update(mid, scene_context=message)

    color = _MARKER_COLORS[_state["query_color_idx"] % len(_MARKER_COLORS)]
    _state["query_color_idx"] += 1

    classified = intent_clf.classify(message)
    intent     = classified.params.intent
    logger.info(
        "Intent: %s | conf=%.2f | %s", intent, classified.confidence, classified.reasoning
    )

    mission = _state.get("mission") or _get_active_mission()
    if mission and not mission.allows(intent):
        allowed = ", ".join(mission.allowed_intents)
        return (
            user_bubble,
            _msg(
                f"⚠️ Intent <b>{intent}</b> not enabled for this mission.<br>"
                f"Allowed: <b>{allowed}</b>.",
                "sys",
            ),
        )

    # ── anomaly_detection ─────────────────────────────────────────────────────
    if intent == "anomaly_detection":
        det_ids, reply_text, use_html = handle_anomaly_query(
            message, classified.params, color, analyst, _main_get_search_lib(), db
        )
        return user_bubble, (_msg_html(reply_text) if use_html else _msg(reply_text, "sys"))

    # ── object_detection ─────────────────────────────────────────────────────
    params: ObjectDetectionParams = classified.params
    tracks, err = handle_object_detection(message, params, color, analyst, db)
    if err:
        return user_bubble, _msg(err, "sys")

    new_det_ids = commit_tracks(tracks, color)
    flush_to_map(new_det_ids, tracks, color)
    _track_vlm.submit_tracks(tracks, params)

    dot_solid  = f'<span style="color:{color};font-size:13px">&#9679;</span>'
    dot_hollow = f'<span style="color:{color};font-size:13px">&#9675;</span>'

    if tracks:
        n        = len(tracks)
        n_frames = len(set(d.parent_path for t in tracks for d in t.detections))
        vlm_note = (" The VLM checks each track in the background."
                    if _track_vlm.enabled else "")
        reply    = (
            f"{dot_solid} {n} instance{'s' if n > 1 else ''} found "
            f"across {n_frames} frame(s). Query: <i>{message}</i>.{vlm_note}"
        )
    else:
        reply = (
            f"{dot_hollow} No detections for: "
            f"<i>{message}</i>. "
            f"Try a more specific query or check that imagery is uploaded."
        )

    return user_bubble, _msg_html(reply)


# ─────────────────────────────────────────────────────────────────────────────
# Routes — detection view
# ─────────────────────────────────────────────────────────────────────────────

@rt("/toggle_chat")
def toggle_chat():
    return _chat_panel(collapsed=False)


@rt("/toggle_coverage")
def toggle_coverage():
    try:
        _state["show_coverage"] = not _state["show_coverage"]
        _build_map()
        state = "shown" if _state["show_coverage"] else "hidden"
        return _msg(f"Coverage polygon {state} (Ctrl+P to toggle).", "sys"), _status_badge()
    except Exception as e:
        logger.warning(f"toggle_coverage error: {e}")
        return ""


@rt("/images/{det_id}")
def images(det_id: str):
    det = _state["detections"].get(det_id)
    if not det:
        return (

            Div(P("Detection not found.", style="color:var(--danger);padding:20px"),
                cls="empty-state"),
        )
    fv_widget = frame_view(det_id, mode="tile")
    meta_div  = Div(
        Div(det["label"][:60], cls="label"),
        f"LAT {det['lat']:.6f}  ·  LON {det['lon']:.6f}",
        Br(),
        f"GSD {det.get('gsd', '—')} cm/px  ·  Source: {det['source']}",
        Br(),
        _vlm_status_line(det),
        cls="det-meta", style="margin:0 12px 12px",
    )
    safe_id = det_id.replace(" ", "_")
    ask = Div(
        Button("Ask VLM", hx_post=f"/vlm_describe/{det_id}", hx_target=f"#vlm-{safe_id}",
               hx_swap="innerHTML", hx_indicator=f"#vlm-wait-{safe_id}",
               style=("margin:0 12px 8px;padding:5px 14px;background:var(--bg4);"
                      "border:1px solid var(--border);border-radius:5px;cursor:pointer;"
                      "font-size:11px;font-family:var(--font-mono);color:var(--text);")),
        Span("asking the VLM… (local model: about 10–20 s)", id=f"vlm-wait-{safe_id}",
             cls="htmx-indicator", style="font-size:11px;color:var(--text-dim,#888)"),
        Div(id=f"vlm-{safe_id}", style="margin:0 12px 12px;font-size:12px"),
    )
    return (

        Div(fv_widget, meta_div, ask, cls="det-card"),
    )


def _vlm_status_line(det: dict) -> str:
    st = det.get("vlm_status", "")
    if not st or st == "n/a":
        return ""
    if st in ("queued", "pending"):
        return "VLM check: pending"
    attrs = det.get("vlm_attributes") or {}
    a = ("  ·  " + ", ".join(f"{k} {v:.2f}" for k, v in attrs.items())) if attrs else ""
    return f"VLM check: {st} (P={det.get('vlm_confidence', 0.0):.2f}){a}"


@rt("/vlm_describe/{det_id}", methods=["POST"])
async def vlm_describe(det_id: str):
    """On-click VLM: a one-sentence description of the clicked detection (jumps the queue)."""
    det = _state["detections"].get(det_id)
    if not det or not det.get("bbox"):
        return P("Detection not found.", style="color:var(--danger)")
    tx, ty = int(det.get("tile_x", 0)), int(det.get("tile_y", 0))
    b = det["bbox"]
    bbox_frame = [tx + b[0], ty + b[1], tx + b[2], ty + b[3]]
    res = await run_in_threadpool(_track_vlm.describe, det_id, det["parent_path"], bbox_frame)
    return Div(B("VLM: "), res.get("text", ""),
               Span(f"  ({res.get('ms', 0) / 1000:.1f} s)", style="color:var(--text-dim,#888)"))


@rt("/frame_view/{det_id}")
def frame_view(det_id: str, mode: str = "tile"):
    det = _state["detections"].get(det_id)
    if not det:
        return P("Detection not found.", style="color:var(--danger);padding:20px")

    # Sanitise for use in HTML id / CSS selector (spaces are illegal)
    safe_id = det_id.replace(" ", "_")

    parent_path = det.get("parent_path")
    tx, ty = det.get("tile_x", 0), det.get("tile_y", 0)
    tw, th = det.get("tile_w", 0), det.get("tile_h", 0)
    bbox   = det.get("bbox")

    if mode == "frame" and parent_path:
        img = cv2.imread(parent_path)
        if img is not None and tw >= img.shape[1] and th >= img.shape[0]:
            # frame mode: the "tile" is the whole frame, draw the box only
            if bbox and len(bbox) == 4:
                bx1 = tx+int(bbox[0]); by1 = ty+int(bbox[1])
                bx2 = tx+int(bbox[2]); by2 = ty+int(bbox[3])
                cv2.rectangle(img, (bx1,by1), (bx2,by2), (0,0,0), 10)
                cv2.rectangle(img, (bx1,by1), (bx2,by2), (74,222,128), 6)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return P("Failed to encode frame.", style="color:var(--danger);padding:12px")
            _frame_img_cache[det_id] = buf.tobytes()
            img_url = f"/frame_img/{det_id}"
            other_mode, other_label = "tile", "Close-up"
        elif img is not None:
            TILE_CLR = (180, 0, 255)
            overlay  = img.copy()
            cv2.rectangle(overlay, (tx, ty), (tx+tw, ty+th), TILE_CLR, -1)
            cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
            cv2.rectangle(img, (tx, ty), (tx+tw, ty+th), (0,0,0), 20)
            cv2.rectangle(img, (tx, ty), (tx+tw, ty+th), TILE_CLR, 12)
            cv2.putText(img, "TILE", (tx+8, ty+48),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,0,0), 8)
            cv2.putText(img, "TILE", (tx+8, ty+48),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, TILE_CLR, 3)
            if bbox and len(bbox) == 4:
                bx1 = tx+int(bbox[0]); by1 = ty+int(bbox[1])
                bx2 = tx+int(bbox[2]); by2 = ty+int(bbox[3])
                cv2.rectangle(img, (bx1,by1), (bx2,by2), (0,0,0), 10)
                cv2.rectangle(img, (bx1,by1), (bx2,by2), (74,222,128), 6)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return P("Failed to encode frame.", style="color:var(--danger);padding:12px")
            _frame_img_cache[det_id] = buf.tobytes()
            img_url = f"/frame_img/{det_id}"
            other_mode, other_label = "tile", "Tile view"
        else:
            return P("Could not load parent frame.", style="color:var(--danger);padding:12px")
    else:
        already_annotated = False
        stored = det["img_urls"][0] if det.get("img_urls") else None
        tile_data = None
        if stored and stored.startswith("/tile_img/"):
            key = stored.split("/")[-1]
            tile_data = _tile_img_cache.get(key)
            if tile_data:
                img_url = stored
                already_annotated = True   # img_urls tiles are pre-annotated
            else:
                img_url = None
        else:
            img_url = None
        if not img_url:
            img_url = _tile_to_static_url(det) or ""
            if img_url and img_url.startswith("/tile_img/"):
                tile_data = _tile_img_cache.get(img_url.split("/")[-1])
            # tile from _tile_to_static_url is unannotated → needs annotation

        # Annotate only if the tile was NOT already annotated by _annotate_and_save
        if not already_annotated and tile_data and bbox and len(bbox) == 4:
            import numpy as np
            arr = np.frombuffer(tile_data, np.uint8)
            tile_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if tile_img is not None:
                bx1, by1 = int(bbox[0]), int(bbox[1])
                bx2, by2 = int(bbox[2]), int(bbox[3])
                cv2.rectangle(tile_img, (bx1, by1), (bx2, by2), (0, 0, 0), 6)
                cv2.rectangle(tile_img, (bx1, by1), (bx2, by2), (74, 222, 128), 3)
                ok2, buf = cv2.imencode(".jpg", tile_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok2:
                    cache_key = det_id + "_tile"
                    _frame_img_cache[cache_key] = buf.tobytes()
                    img_url = f"/frame_img/{cache_key}"

        other_mode, other_label = "frame", "Full frame"

    toggle_btn = Button(
        other_label,
        hx_get=f"/frame_view/{det_id}?mode={other_mode}",
        hx_target=f"#fv-{safe_id}",
        hx_swap="outerHTML",
        style=("margin:8px 12px;padding:5px 14px;"
               "background:var(--bg4);border:1px solid var(--border);"
               "border-radius:5px;cursor:pointer;font-size:11px;"
               "font-family:var(--font-mono);color:var(--text);"),
    )
    return Div(
        toggle_btn,
        Img(src=img_url, style="width:100%;display:block", loading="lazy") if img_url else "",
        id=f"fv-{safe_id}",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Boot
# ─────────────────────────────────────────────────────────────────────────────

# Wire stream callbacks
def _index_stream_frame(jpeg_path, meta_entry: dict) -> int:
    """Write one live frame to the index (temp JSON -> SimD3Environment -> run_ingestion).
    CLIP only for anomaly missions.  Returns the rows written."""
    paths_obj = _state.get("mission_paths")
    tmp = paths_obj.uploads / f"_stmp_{jpeg_path.stem}.json"
    try:
        tmp.write_text(json.dumps({jpeg_path.name: meta_entry}))
        from core.sim_provider import SimD3Environment
        from core.ingestion   import run_ingestion
        m = _get_active_mission()
        rows, _ = run_ingestion(
            SimD3Environment(str(tmp)), spatial, _main_get_search_lib, db,
            embed=needs_embeddings(m.allowed_intents if m else []),
        )
    finally:
        tmp.unlink(missing_ok=True)
    _state['frame_count'] = _state.get('frame_count', 0) + 1
    _state['tile_count']  = _state.get('tile_count',  0) + rows
    _state['ingested']    = True
    _state["stream_current_frame"] = str(jpeg_path)
    _state["stream_frame_seq"] = _state.get("stream_frame_seq", 0) + 1   # video panel refresh
    return rows


def _stream_on_frames(paths, lat, lon):
    """Path A (no telemetry): index each new frame at the fixed anchor pose, then hand
    the newest one to the detector (it skips frames it cannot keep up with).
    Positions are for display only: the pose is assumed, not measured."""
    import cv2 as _cv2
    if not _state.get('mission_paths'):
        return
    alt = float(getattr(settings, "STREAM_ANCHOR_ALT_M", 80.0))
    newest = None
    for p in paths:
        img = _cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        meta = {
            "full_path": str(p), "lat": lat, "lon": lon, "z": alt,
            "gimbal_pitch": -90.0, "gimbal_yaw": 0.0, "gimbal_roll": 0.0,
            "img_w_px": w, "img_h_px": h,
        }
        # frame time from the ffmpeg sequence number (one frame per sampling interval)
        try:
            idx = int(p.stem.rsplit("_", 1)[-1])
        except ValueError:
            idx = _state.get('frame_count', 0)
        _state.setdefault("frame_timestamps", {})[p.name] = \
            idx * float(settings.VIDEO_SAMPLE_INTERVAL_SEC) * 1000.0
        _index_stream_frame(p, meta)
        newest = p
    if newest is not None:
        _t_sub = time.time()
        _od_submit(newest.name, lambda _p=newest, _la=lat, _lo=lon:
                          _stream_detect_frame(_p, _la, _lo, t_submit=_t_sub))
    logger.info('Stream (anchor): %d frame(s) indexed', len(paths))


def _get_active_track_positions() -> list[tuple[float, float]]:
    """
    Extract predicted (lat, lon) positions of active tracks.

    Used by the novelty tracker to promote tiles that contain tracked
    objects to foreground processing.  Uses the last known position
    (velocity prediction is handled by the tracker itself on reassignment).
    """
    positions = []
    for det in _state.get("detections", {}).values():
        lat = det.get("lat", 0.0)
        lon = det.get("lon", 0.0)
        if lat and lon:
            positions.append((lat, lon))
    return positions


def _bg_detect_callback(
    tiles:       list[dict],
    params,
    definition:  str,
    color:       str,
    actual_alt_m: float,
) -> None:
    """
    Run detection pipeline stages on background (seen) tiles.
    Called by BackgroundDetectionWorker in its daemon thread.
    """
    if not tiles:
        _novelty_tracker.mark_processed(tiles)
        return

    try:
        all_tracks, _ = stream_detect_and_commit(
            tiles        = tiles,
            params       = params,
            definition   = definition,
            color        = color,
            actual_alt_m = actual_alt_m,
            analyst      = analyst,
        )
        if all_tracks:
            # No recenter for background path (pass [] for new_det_ids)
            flush_to_map([], all_tracks, color)
            _state["_stream_updates_pending"] = True
            logger.info("BG map updated: %d track(s)", len(all_tracks))

    except Exception as exc:
        logger.error("BG detection error: %s", exc, exc_info=True)

    _novelty_tracker.mark_processed(tiles)


def _stream_on_frame_telem(jpeg_path, srt_frame):
    """
    Path B (djmd telemetry): called once per sampled frame, in temporal order.

      1. registers the frame timestamp (tracking, timeline)
      2. indexes the frame (one whole-frame row; CLIP only for anomaly missions)
      3. hands the frame to the detector worker, which always takes the newest
         frame when it is free (_stream_detect_frame)
    """
    import cv2 as _cv2

    if not _state.get('mission_paths'):
        return
    img = _cv2.imread(str(jpeg_path))
    if img is None:
        logger.warning("stream frame unreadable: %s", jpeg_path.name)
        return
    h, w = img.shape[:2]

    _state.setdefault("frame_timestamps", {})[jpeg_path.name] = srt_frame.timestamp_ms

    if not _state.get("_stream_map_centered") and srt_frame.lat and srt_frame.lon:
        _state["map_center"]        = [srt_frame.lat, srt_frame.lon]
        _state["map_zoom"]          = 16
        _state["_stream_map_centered"] = True
        _build_map()                                  # show the stream's area now,
        _state["_stream_updates_pending"] = True      # not at the next throttled rebuild

    meta_entry = _srt_parser.to_meta_entry(srt_frame, jpeg_path, w, h)
    t_idx = time.perf_counter()
    rows = _index_stream_frame(jpeg_path, meta_entry)
    _state["mean_alt_m"] = float(meta_entry.get("z") or _state.get("mean_alt_m", 80.0))
    logger.debug("Stream indexed: %s | %d row(s) | ts=%.1fs",
                 jpeg_path.name, rows, srt_frame.timestamp_ms / 1000.0)
    _trace.event("indexed", frame=jpeg_path.name, video_s=round(srt_frame.timestamp_ms / 1000.0, 2),
                 index_ms=round((time.perf_counter() - t_idx) * 1e3), rows=rows,
                 lat=srt_frame.lat, lon=srt_frame.lon, alt=meta_entry.get("z"))

    _t_sub = time.time()
    _od_submit(jpeg_path.name, lambda _p=jpeg_path, _la=srt_frame.lat, _lo=srt_frame.lon:
                      _stream_detect_frame(_p, _la, _lo, t_submit=_t_sub))


def _stream_detect_frame(jpeg_path, drone_lat: float, drone_lon: float,
                         t_submit: float | None = None) -> None:
    """Detect -> track -> commit for one stream frame (runs on the detector worker).

    frame mode: the whole frame in one detector call.
    tiles mode: tile novelty splits the tiles into new (now) and seen (background).
    New tracks are queued for the VLM check.
    """
    import time as _time
    _MAP_INTERVAL_S = 10.0    # minimum seconds between map rebuilds

    mid = _state.get('mission_id')
    m   = mission_mgr.get(mid) if mid else None
    if not (m and m.definition and "object_detection" in (m.allowed_intents or [])):
        return
    params = _od_params(m.definition)
    if params is None:
        return
    frame_rows = db.get_tiles_for_frame(str(jpeg_path))
    if not frame_rows:
        return

    from ai.detection_pipeline import detection_inputs
    inputs       = detection_inputs(frame_rows)
    color        = _MARKER_COLORS[_state.get('query_color_idx', 0) % len(_MARKER_COLORS)]
    actual_alt_m = _state.get("mean_alt_m", 100.0)

    if settings.OD_INPUT_MODE == "tiles":
        t0 = inputs[0]
        if t0.get("fp_nw_lat") and t0.get("fp_ne_lat"):
            from core.geo import haversine_m as _hav
            tile_w_m = _hav(t0["fp_nw_lat"], t0["fp_nw_lon"], t0["fp_ne_lat"], t0["fp_ne_lon"])
        else:
            tile_w_m = 0.0
        _novelty_tracker.update_threshold(drone_lat, drone_lon, tile_width_m=tile_w_m)
        foreground, background = _novelty_tracker.classify_tiles(
            inputs, track_positions=_get_active_track_positions(),
        )
        logger.info("Stream detect: %s | %d new + %d seen tiles | %s",
                    jpeg_path.name, len(foreground), len(background), params.object_classes)
        if background:
            _bg_worker.enqueue(
                background,
                lambda tiles, _p=params, _d=m.definition, _c=color, _a=actual_alt_m:
                    _bg_detect_callback(tiles, _p, _d, _c, _a),
            )
        _novelty_tracker.mark_processed(foreground)
        inputs = foreground
        if not inputs:
            return

    from ai.detection_pipeline import LAST_STATS
    wait_s = (time.time() - t_submit) if t_submit else 0.0
    LAST_STATS.update(detect_s=0.0, boxes=0, kept=0)
    all_tracks, new_det_ids = stream_detect_and_commit(
        tiles        = inputs,
        params       = params,
        definition   = m.definition,
        color        = color,
        actual_alt_m = actual_alt_m,
        analyst      = analyst,
    )
    ts_ms = _state.get("frame_timestamps", {}).get(jpeg_path.name)
    n_new = sum(1 for t in all_tracks if t.detections[0].parent_path == str(jpeg_path))
    _trace.frame_summary(jpeg_path.name, (ts_ms / 1000.0) if ts_ms is not None else None,
                         wait_s, LAST_STATS["detect_s"], LAST_STATS["boxes"], LAST_STATS["kept"],
                         len(all_tracks), n_new, _od_worker.skipped)
    if not all_tracks:
        return
    _track_vlm.submit_tracks(all_tracks, params)

    _recenter_on_detections(new_det_ids)

    # tracks that start in this frame (commit_tracks returns every id in the stream)
    fresh = [t for t in all_tracks if t.detections[0].parent_path == str(jpeg_path)]
    if fresh:
        ts_str  = datetime.now().strftime("%H:%M")
        from collections import Counter as _Counter
        counts  = _Counter(t.label for t in fresh)
        entries = ", ".join(f"{n} {lbl}" for lbl, n in counts.items())
        _state.setdefault("stream_chat_queue", []).append(
            f'<div class="msg sys"><span class="msg-time">{ts_str}</span>'
            f'<div class="msg-bubble">📡 New: {entries} · {len(all_tracks)} track(s) in total</div></div>'
        )

    now = _time.time()
    if now - _state.get("_stream_map_ts", 0.0) >= _MAP_INTERVAL_S:
        _state["_stream_map_ts"] = now
        _save_tracks(all_tracks, color)
        _build_map()
        p2 = _state.get("mission_paths")
        if p2:
            _save_detections(p2.detections)
        _state["_stream_updates_pending"] = True
        logger.debug("Stream map updated: %d track(s) | %d detection(s) | detector skipped %d frame(s)",
                    len(all_tracks), len(_state["detections"]), _od_worker.skipped)


def _stream_on_analyse():
    """
    Final map flush after a segment batch completes (Path B).

    Per-frame detection runs synchronously inside _stream_on_frame_telem, so
    _stream_on_analyse no longer runs the full detection pipeline.  Its only
    job is to ensure the map is saved with the latest confirmed detections,
    and to do the final _save_detections write that may have been skipped by
    the throttle.
    """
    confirmed = _state.get("stream_confirmed", [])
    if not confirmed:
        return
    color = _MARKER_COLORS[_state.get('query_color_idx', 0) % len(_MARKER_COLORS)]
    from ai.detection_pipeline import track_stage
    all_tracks = track_stage(confirmed, color=color)
    if all_tracks:
        flush_to_map([], all_tracks, color)
        logger.info(
            "Stream on_analyse flush: %d track(s) | %d detection(s)",
            len(all_tracks), len(_state["detections"]),
        )


stream_mgr.init(_stream_on_frames, _stream_on_analyse, _stream_on_frame_telem)


def _stream_on_end(frames: int) -> None:
    """The source ended (end of file, or the live feed dropped)."""
    threading.Thread(target=db.compact, name="db-compact", daemon=True).start()
    _trace.event("run_end", frames=frames, od_done=_od_worker.done, od_skipped=_od_worker.skipped,
                 vlm_waiting=_track_vlm.pending())
    ts_str = datetime.now().strftime("%H:%M")
    _state.setdefault("stream_chat_queue", []).append(
        f'<div class="msg sys"><span class="msg-time">{ts_str}</span>'
        f'<div class="msg-bubble">⏹ Source ended after {frames} frames · '
        f'{_od_worker.done} analysed, {_od_worker.skipped} skipped</div></div>'
    )
    _state["_stream_updates_pending"] = True


stream_mgr.set_on_end(_stream_on_end)

_startup()
_PORT = int(os.environ.get("PORT", 8000))
logger.info(f"Starting TAE on port {_PORT}")
serve(host="0.0.0.0", port=_PORT)
