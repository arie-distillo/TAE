import os
from pathlib import Path
from dataclasses import dataclass
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchor to the project root (parent of src/ where config.py lives)
_PROJECT_ROOT    = Path(__file__).parent.parent
_DEFAULT_DATA_DIR = str(_PROJECT_ROOT / "data")

# Model weights baked in at build time (deploy/prefetch_models.py) live in <root>/.hf.
# When that folder exists, Hugging Face reads it and never goes to the network.
# Set before any transformers / huggingface_hub import (config is imported first).
_BAKED_HF = _PROJECT_ROOT / ".hf"
if _BAKED_HF.is_dir():
    os.environ.setdefault("HF_HOME", str(_BAKED_HF))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# ─────────────────────────────────────────────────────────────────────────────
# Per-mission filesystem paths  (new — multi-mission support)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MissionPaths:
    """All filesystem paths scoped to a single mission."""
    root:         Path
    uploads:      Path   # original drone frames + pose_metadata.json
    lancedb:      Path   # LanceDB vector index
    segments:     Path   # segments.db + visualisation images
    detections:   Path   # reserved for future use
    maps:         Path   # generated map.html
    sim_metadata: Path   # uploads/pose_metadata.json
    motion_tracks: Path   # mission_root/motion_tracks/

    @classmethod
    def for_mission(cls, data_dir: str, mission_id: str) -> "MissionPaths":
        root = Path(data_dir) / mission_id
        return cls(
            root         = root,
            uploads      = root / "uploads",
            lancedb      = root / "lancedb",
            segments     = root / "segments",
            detections   = root / "detections",
            maps         = root / "maps",
            sim_metadata = root / "uploads" / "pose_metadata.json",
            motion_tracks = root / "motion_tracks",
        )

    def makedirs(self) -> None:
        for p in (self.uploads, self.lancedb, self.segments,
                  self.detections, self.maps, self.motion_tracks):
            p.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Application settings  (unchanged from original — all fields preserved)
# ─────────────────────────────────────────────────────────────────────────────

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",   # silently ignore any .env keys not declared below
    )

    # ── AI — VLM ─────────────────────────────────────────────────────────────
    AI_PROVIDER:        str        = "openrouter"
    OPENROUTER_API_KEY: str | None = None
    VLM_MODEL:          str        = "qwen/qwen2.5-vl-72b-instruct"
    INTENT_MODEL:       str | None = "anthropic/claude-haiku-4-5"

    # ── AI — CLIP ────────────────────────────────────────────────────────────
    CLIP_MODEL: str = "ViT-B/32"
    CLIP_DIM:   int = 512

    # ── AI — Object detection: local pipeline (see docs/od-pipeline-design.md) ──
    OD_DETECTOR:     str   = "omdet"   # omdet (local OmDet-Turbo, CPU) | gdino_replicate (cloud)
    OD_INPUT_MODE:   str   = "frame"   # frame: whole frame, one detector call per sampled frame
    #                                    tiles: 640 px tiles (small objects; novelty tiles apply)
    OD_MODEL_ID:     str   = "omlab/omdet-turbo-swin-tiny-hf"
    OD_THREADS:      int   = 8         # torch threads for the detector; 8 is fastest on the i5-13420H
    OD_NUM_QUERIES:  int   = 900       # decoder queries; 300 is ~17% faster for ~4 points of recall
    OD_CONFIDENCE:   float = 0.25      # one detector threshold (OmDet); replaces the difficulty levels
    OD_BOX_NMS_IOU:  float = 0.5       # class-agnostic NMS: one box per object, keeping its top class
    OD_VIEW_WINDOW_PX: int = 640       # in frame mode, detection crops shown in the UI use this window
    OD_MAX_BACKLOG_SEC: float = 10.0   # live streams: frames wait in order while clearing them takes at most
    #                                    this long (waiting frames x measured detector time); beyond it the
    #                                    oldest is dropped. Segments deliver frames in bursts. 0 = newest only
    # Verification: "track" = VLM once per new track (background, low priority);
    # "detection" = the old per-detection remote VLM batch (Grounding DINO era); "off".
    OD_VERIFY:       str   = "track"

    # ── AI — Per-track / on-click VLM ─────────────────────────────────────────
    TRACK_VLM_BACKEND:  str   = "local"    # local (transformers, Qwen3-VL-2B) | remote (VLM_MODEL via OpenRouter) | off
    LOCAL_VLM_MODEL:    str   = "Qwen/Qwen3-VL-2B-Instruct"
    LOCAL_VLM_THREADS:  int   = 8          # ~7 s per crop on the i5 at 8 threads; 4 was 3x slower.
    #                                        Checks wait for an idle detector, so they rarely overlap
    # float32 (~8 GB, any CPU) | bfloat16 (~half; fast only with AVX512-BF16/AMX) |
    # auto (bfloat16 where the CPU computes it natively, otherwise float32)
    LOCAL_VLM_DTYPE:    str   = "auto"
    TRACK_MAX_GAP_FRAMES: int  = 4         # tracks extrapolate motion over at most this many
    #                                        sampling intervals; after a longer gap only a
    #                                        detection at the same place (STATIC gate) joins
    # Tracker association.  "global": each frame's detections are matched to the open
    # tracks together (minimum total cost, Hungarian); "greedy": one detection at a
    # time takes its nearest track (the old behaviour).
    TRACK_ASSIGN:        str   = "global"
    # Appearance cues: a track's colour histogram and ground size must be compatible
    # with a detection for it to join, and they add to the matching cost.
    TRACK_APPEARANCE:    bool  = True
    TRACK_COLOUR_MAX:    float = 0.6       # colour distance above which a detection never joins
    #                                        (same dark car ≤ 0.5 in sun/shade; white vs dark > 0.6)
    TRACK_COLOUR_WEIGHT: float = 1.0       # weight of colour distance in the matching cost
    TRACK_SIZE_MAX_RATIO: float = 2.5      # ground-area ratio above which sizes never match
    TRACK_SIZE_WEIGHT:   float = 0.2       # weight of |log area ratio| in the matching cost
    TRACK_VLM_THRESHOLD: float = 0.5       # P(yes) at or above which a track is confirmed
    TRACK_VLM_MIN_DETECTIONS: int = 1      # detections a track needs before it is checked
    TRACK_VLM_HIDE_REJECTED:  bool = True  # drop rejected tracks from the map and panels
    TRACK_VLM_CROP_PAD:  float = 0.20      # crop = box + this share of its longer side (tight20)
    TRACK_VLM_QUEUE_MAX: int   = 50        # pending track checks; the oldest are dropped beyond this
    TRACK_VLM_IN_STREAM: str   = "defer"   # defer: track checks wait until the live source ends
    #                                        (a 30 s check would stop detection for 10 frames);
    #                                        interleave: run them between frames. Clicks always run.
    INTENT_KEEP_ALIVE:   str   = "10m"     # Ollama keeps the intent model this long after a request

    # ── AI — Mission intent ────────────────────────────────────────────────────
    INTENT_PROVIDER:     str   = "ollama"   # ollama (local text LLM) | openrouter (INTENT_MODEL)
    INTENT_SCHEMA:       str   = "slim"     # slim (6 fields) | full (legacy 22-field _FlatIntent; openrouter only)
    INTENT_OLLAMA_MODEL: str   = "qwen3.5:2b"
    OLLAMA_HOST:         str   = "http://localhost:11434"
    INTENT_TIMEOUT_S:    float = 90.0      # local model on CPU; keyword fallback after this
    INTENT_OLLAMA_THREADS: int = 0         # Ollama num_thread per request; 0 = Ollama's choice. Set it
    #                                        in containers: Ollama may count the host's cores, not the quota
    INTENT_OLLAMA_USE_MMAP: bool | None = None  # Ollama use_mmap per request; None = Ollama's choice.
    #                                        Ollama loads CPU models into one malloc'd buffer (mmap off);
    #                                        Railway's VMs refused that 1.9 GB block, a file mapping is not refused

    # ── Web access (deployment) ───────────────────────────────────────────────
    TAE_AUTH_USER:     str = ""   # HTTP basic auth for every route except /healthz; empty = off (laptop)
    TAE_AUTH_PASSWORD: str = ""
    SESSION_SECRET:    str = ""   # FastHTML session signing key; empty = .sesskey file (regenerated per container)

    # ── AI — Object detection (shared / Grounding DINO) ─────────────────────
    DETECTION_MIN_BBOX_PX: int = 8   # minimum detection bounding box side length in pixels
    DETECTION_CONFIDENCE: dict[str, float] = {
        "easy":   0.30,   # large, visually distinctive objects (buildings, vehicles)
        "medium": 0.20,   # medium objects with moderate camouflage (cows in grass)
        "hard":   0.03,   # small or highly camouflaged (people, stones, prone animals)
    }
    # VLM calibration priors, derived from the DETECTION_CONFIDENCE thresholds for each difficulty.
    # caution_confirm_below: if gdino_conf < this, VLM should be extra sceptical before confirming.
    # caution_reject_above:  if gdino_conf > this, VLM should require clear counter-evidence before rejecting.
    # Tune these relative to DETECTION_CONFIDENCE: confirm-below ≈ 1.5× threshold, reject-above ≈ 2× threshold.
    VLM_CONFIRMATION_GUIDANCE: dict[str, dict] = {
        "easy":   {"caution_confirm_below": 0.30, "caution_reject_above": 0.50},
        "medium": {"caution_confirm_below": 0.20, "caution_reject_above": 0.40},
        "hard":   {"caution_confirm_below": 0.05, "caution_reject_above": 0.08},
    }


    # ── AI — Anomaly detection ────────────────────────────────────────────────
    ANOMALY_SCORE_MARGIN: float = 0.05

    # ── AI — Segmentation (SAM2 via Replicate) ───────────────────────────────
    REPLICATE_API_KEY:   str = ""
    SAM_REPLICATE_MODEL: str = (
        "meta/sam-2:"
        "fe97b453a6455861e3bac769b441ca1f1086110da7466dbb65cf1eecfd60dc83"
    )
    SAM_MAX_DIM: int = 1024

    DETECTOR_REPLICATE_MODEL: str = (
        "adirik/grounding-dino:"
        "efd10a8ddc57ea28773327e881ce95e20cc1d734c589f7dd01d2036921ed78aa"
    )
    DETECTOR_TIMEOUT_S: int = 180   # max seconds to wait for all predictions to complete
    # Replicate throttling (HTTP 429). With < $5 credit an account gets 6 predictions/min,
    # burst 1. A throttled tile is retried after the wait Replicate names ("resets in ~10s");
    # the wait is shared by all detector threads so they do not keep hitting the limit.
    DETECTOR_MAX_RETRIES:         int   = 6     # retries per tile on 429 / 5xx
    DETECTOR_RETRY_WAIT_S:        float = 10.0  # wait when Replicate names none (doubles per retry)
    DETECTOR_RETRY_MAX_WAIT_S:    float = 60.0  # cap on one wait

    # Approximately 22 metres at mid-latitudes (0.0002° × 111,000 m/° ≈ 22 m). 
    # Two detections from different frames that are within 22 metres of each other in geo-coordinates get assigned to the same track. 
    # At typical survey altitudes (80–150 m AGL) with overlapping tiles, the same physical object will appear in adjacent frames within a few metres, so 22 m gives comfortable headroom without merging genuinely separate objects. 
    # Halve it to 0.0001 (~11 m) for dense urban surveys with closely spaced objects. 
    TRACKER_GEO_PROXIMITY_DEG: float = 0.0002

    # ── Motion detection ─────────────────────────────────────────────────────
    MOTION_MIN_CONTOUR_AREA:       int   = 300    # px² at native resolution
    MOTION_BLUR_KERNEL:            int   = 5      # Gaussian blur ksize (odd int)
    MOTION_LEARNING_RATE:          float = 0.02   # background model update rate (was 0.01)
    MOTION_TRACKER_GEO_PROXIMITY_DEG: float = 0.0003  # ~33 m; coarser than P2
    MOTION_VLM_SNAPSHOT_INTERVAL:  int   = 90     # frames between VLM calls
    MOTION_SHOW_CIRCLES:           bool  = False  # lines only by default; True adds start/end dots

    # Pipeline parameters; check changes with tests/motion_replay.py run + gate

    # ── Motion pipeline  ───────────────────────────────────────────────
    MOTION_MIN_OBJECT_M:      float = 0.2     # minimum object dimension gate (metres)
    MOTION_MAX_OBJECT_M:      float = 50.0    # maximum object dimension gate (metres)
    MOTION_ISOLATION_RADIUS_M: float = 0.0
    MOTION_MAX_RANGE_M:        float = 0.0
    MOTION_PERSIST_FRAMES:    int   = 16      # consecutive hits to confirm a track.
    #                                           Must be ≥ WF_MIN_SAMPLES (8) for the
    #                                           WF pre-filter to fire at confirmation.
    #                                           3 (old default) let parallax artefacts
    #                                           confirm before the WF test could run.
    MOTION_PROCESS_SCALE:     float = 0.5     # detect-resolution scale factor
    # Appearance check of movers (core/static_check.py): the local VLM is asked whether a
    # track that passed the geometric tests is part of the static scene (crane, tree, kerb...);
    # P(static) >= MOTION_STATIC_P hides it.  ~1.2 s of VLM time per track on Railway; off by
    # default (16 Dec 2026, 56 labelled tracks: hides ~40 % of clutter, no mover hidden, thin margin).
    MOTION_STATIC_CHECK: bool  = False
    MOTION_STATIC_P:     float = 0.7
    MOTION_MIN_CONFIDENCE:    float = 0.70 # minimum confidence to show a track in
    #                                        the Monitor panel / recorded video.
    #                                        Tracks below this are tracked and saved
    #                                        to JSON but not drawn on the overlay.
    MOTION_VLM_ENABLED:            bool  = False  # VLM semantic filter on/off
    MOTION_MIN_TRAJ_PTS:           int   = 8      # skip tracks shorter than this — matches WF_MIN_SAMPLES

    # ── Persistent storage root ───────────────────────────────────────────────
    DATA_DIR: str = _DEFAULT_DATA_DIR

    # Sub-paths — auto-derived from DATA_DIR in model_post_init unless
    # explicitly overridden in .env.  Still used by Phase-1 compat paths
    # (MissionManager.get_or_create_active) and any code not yet migrated
    # to per-mission MissionPaths.
    VECTOR_DB_PATH:    str = ""
    UPLOAD_PATH:       str = ""
    DETECTIONS_PATH:   str = ""
    MAP_PATH:          str = ""
    MISSIONS_DB_PATH:  str = ""
    SEGMENTS_DIR:      str = ""
    SIM_METADATA_FILE: str = ""

    # ── Camera (DJI Mini 2 defaults) ─────────────────────────────────────────
    SENSOR_WIDTH_MM:  float = 6.3
    SENSOR_HEIGHT_MM: float = 4.7
    FOCAL_LENGTH_MM:  float = 4.5

    # ── Camera model for drongo geometry (core/georef.py) ────────────────────
    # Only the ratio sensor width / focal length matters (horizontal field of
    # view); aspect ratio and pixel size follow the actual frame size.
    TELEMETRY_VIA_DRONGO:  bool  = True   # video telemetry for frame sampling / detection from drongo's readers
    OD_DRONGO_FOOTPRINTS:  bool  = True   # tile footprints from drongo (gimbal pitch/roll), not the nadir quad
    OD_MAX_GROUND_RANGE_M: float = 3000.0 # tile corners farther than this (or above the horizon) are pulled in
    CAMERA_PRESET:      str   = "equiv_24mm"  # drongo preset; empty = the two values below. 24 mm
    #                                    full-frame equivalent (HFOV 73.7 deg) fits the Mavic 3E wide
    #                                    camera: measured on city1-25-40 from image vs telemetry pitch rate
    CAMERA_SENSOR_W_MM: float = 6.3
    CAMERA_FOCAL_MM:    float = 4.5
    TELEMETRY_TIME_OFFSET_MS: int = 0  # telemetry clock vs video (drongo run_video measures it)
    MOTION_ATTITUDE_REFINE: bool  = True   # refine gimbal angles from the image (core/attitude.py)
    MOTION_ATTITUDE_TAU_S:  float = 5.0    # seconds over which the refinement decays to telemetry
    # ── World-fixed (static tall object) test: fixed point on camera rays (core/motion_geo.py) ──
    MOTION_TERRAIN:          str   = "urban"  # urban | open_flat | open_mountain: allowed heights of fixed points
    MOTION_TERRAIN_RELIEF_M: float = 300.0    # open_mountain: terrain within +- this of the takeoff point
    MOTION_WF_H_MIN_M: float | None = None    # override the terrain profile's height range
    MOTION_WF_H_MAX_M: float | None = None
    MOTION_WF_CLEARANCE_M:   float = 10.0     # fixed points must be this far below the camera
    MOTION_WF_P:             float = 0.99     # chi-square quantile a fixed point stays below
    MOTION_MIN_TARGET_SPEED_MS: float = 1.0   # "static" needs a span a mover this fast would show in
    MOTION_CENTROID_SIGMA_PX: float = 2.0     # blob-centre jitter, full-resolution px (to be calibrated)
    MOTION_POSE_JITTER_DEG:  float = 0.01     # angle error after image refinement (0.2 px at 4K)
    MOTION_POSE_JITTER_POS_M: float = 0.1     # frame-to-frame GPS position error
    MOTION_SHOW_UNVERIFIED:  bool  = True     # show tracks that could not be tested (no telemetry), in their own colour
    MOTION_SAVE_VIDEO:       bool  = True     # write the annotated motion video (motion_tracks/motion_annotated.mp4)
    MOTION_SAVE_VIDEO_LIVE:  bool  = False    # also for live (non-file) streams, which have no end
    STREAM_ANCHOR_ALT_M:     float = 80.0     # assumed altitude of the fixed anchor pose (streams without telemetry)
    MOTION_PROCESS_FPS:      float = 0.0      # limit the frames per second motion processes (0 = all). Costs
    #                                           detection quality: at 10 fps the bird in city1-25-40 is lost
    # ── Differencing gap (slow or uniform targets give only a sliver at one frame) ──
    MOTION_DIFF_GAP_MAX_S:   float = 0.5      # longest gap; 0 = always one frame (old behaviour)
    MOTION_DIFF_MIN_PX:      float = 3.0      # gap chosen so a MOTION_MIN_TARGET_SPEED_MS target moves this far
    MOTION_DIFF_DOUBLE:      bool  = True     # min of the gap-k and gap-2k differences: removes the ghost
    MOTION_DIFF_OBJECT_M:    float = 4.0      # typical target length (a car)
    MOTION_DIFF_LARGE_OBJECT_PX: float = 24.0 # longer gap only when that target spans at least this many detection px (close range)
    MOTION_DIFF_THRESHOLD:   int   = 25       # grey levels; gap differences are thresholded, not fed to MOG2
    MOTION_DIFF_NOISE_K:     float = 4.0      # threshold raised to median + K robust sigma of the difference
    MOTION_BLOB_MERGE_M:     float = 1.5      # join blobs closer than this (pieces of one object); 0 = off
    # ── Vegetation gate: leaves in the wind and tall crowns near a low drone ──
    MOTION_VEGETATION_GATE:  bool  = True     # drop blobs whose foreground pixels are mostly green (colour video only)
    MOTION_VEGETATION_EXG:   float = 0.08     # excess-green chromaticity (2G-R-B)/(R+G+B) counted as vegetation
    MOTION_VEGETATION_MAX_FRAC: float = 0.8   # blob dropped above this green share of its foreground pixels
    # ── Residual-motion test (plane + parallax, core/residual_motion.py) ──────
    MOTION_RESIDUAL_TEST:    bool  = True     # second test after the fixed-point test: can make movers static
    MOTION_RES_GAP_MAX:      int   = 4        # longest frame gap for the residual-motion measurement
    MOTION_RES_PARALLAX_MAX_PX: float = 3.0   # gap chosen so a static point would show at most this parallax
    MOTION_RES_KAPPA:        float = 0.1      # LK error share of the displacement (repetitive structure)
    MOTION_RES_STATIC:       float = 1.5      # median chi2 at or below this: content under the blob is static
    MOTION_RES_LOCK:         float = 0.0      # >0: median chi2 of a recent window above this locks a mover (off: LK bursts on cranes)
    MOTION_RES_WINDOW:       int   = 15       # samples in that window
    MOTION_RES_MIN_SAMPLES:  int   = 10       # samples before the test decides
    MOTION_RES_H_HINT_M:     float = 30.0     # height assumed for choosing the gap before the fixed-point fit
    MOTION_MIN_BLOB_AREA_PX: float = 10.0  # smallest blob (px at half-resolution 4K) taken as a detection;
    #                                        below it MOG2 output is mostly pixel noise. 10 px matches the
    #                                        effective floor of the pre-drongo code on 4K footage.

    # ── Video ingestion ──────────────────────────────────────────────────────
    # One sampling setting for all paths: uploaded videos, live streams with telemetry
    # and live streams without it. In streams the detector also paces itself: it takes
    # the newest sampled frame when it is free and skips the ones in between.
    VIDEO_SAMPLE_INTERVAL_SEC: float = 3.0   # seconds between frames given to object detection
    VIDEO_ADAPTIVE_SAMPLING:   bool  = False # True: interval from telemetry altitude + speed (overlap target)
    VIDEO_TARGET_OVERLAP_PCT:  float = 60.0  # target ground overlap between samples

    def model_post_init(self, __context):
        """Resolve empty sub-path fields relative to DATA_DIR."""
        defaults = {
            "VECTOR_DB_PATH":    "lancedb",
            "UPLOAD_PATH":       "uploads",
            "DETECTIONS_PATH":   "detections",
            "MAP_PATH":          "maps",
            "MISSIONS_DB_PATH":  "missions.db",
            "SEGMENTS_DIR":      "segments",
            "SIM_METADATA_FILE": "uploads/pose_metadata.json",
        }
        for field, subdir in defaults.items():
            if not getattr(self, field):
                object.__setattr__(
                    self, field, os.path.join(self.DATA_DIR, subdir)
                )


settings = Settings()