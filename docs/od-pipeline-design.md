# TAE local object detection pipeline — architecture and software design

13 Dec 2026 · Arie Genkin (with Claude)

## Purpose and scope

TAE's object detection (OD) now runs on the operator's CPU (i5-13420H, no NVIDIA GPU): one OmDet-Turbo call per sampled frame, about 2 s on the i5, with no cloud call on the detection path. The previous pipeline sent every frame through CLIP, Grounding DINO on Replicate and a 72B VLM on OpenRouter per detection.

The design is implemented on branch `feature/local-od` (off `main` = `stable` at 58afb35). It covers the OD path only; motion detection is unchanged and anomaly detection keeps its current path.

**Goals**

- Near-real-time OD on the i5: a result for every sampled frame (default every 3 s) while a live stream plays.
- No per-frame network dependency: detector, intent parser and VLM can all run locally.
- One sampling setting for every input path.
- Exact geolocation for oblique frames, now that a whole frame is one detector input.
- The VLM used where it adds value: once per new track (class and attributes) and when the operator clicks a detection.

**Constraints**

- CPU only: 4 performance + 4 efficiency cores, 12 threads, no AVX-512, so bfloat16 is slow and models run in float32.
- Open models with permissive licences, not via Ultralytics: OmDet-Turbo (Apache-2.0), Qwen3-VL-2B and Qwen3.5-2B (Apache-2.0).
- Downstream code (NMS, geolocation, tracking, map, panels) keeps its tile-based interfaces.

## Architecture overview

```mermaid
flowchart TB
  U[Uploaded video] --> S
  B[Live stream, telemetry<br/>Path B] --> S
  A[Live stream, no telemetry<br/>Path A] --> S
  S["Sampler: one frame every VIDEO_SAMPLE_INTERVAL_SEC (3 s)"] --> I["Frame index (LanceDB)<br/>one row per frame + footprint; CLIP only for anomaly missions"]
  M["Mission setup (once)<br/>intent via Ollama qwen3.5:2b; detector + VLM warm-up"] --> D
  I --> D["Detector worker: OmDet-Turbo<br/>newest frame, whole frame, ~2 s on the i5"]
  D --> P["NMS, homography geolocation, tracker"]
  P --> R["Detections, map, panels"]
  P -- new tracks --> V["Track VLM (low priority)<br/>Qwen3-VL-2B, once per track; clicks first"]
  V -- verdict --> R
```

Three input paths feed one sampler and one frame index. The detector takes one frame at a time; boxes become geolocated tracks, and only new tracks go to the VLM. Mission intent is parsed once at setup, not per frame. Nothing on the per-frame path calls the network.

## Processing paths

All three inputs end in the same detector call; they differ in how frames arrive and whether results stream.

| Path | Frames from | Pose | Detection runs |
| --- | --- | --- | --- |
| Uploaded video (`/upload`; no longer in the UI, kept for `tools/stream_to_tae.py`) | `VideoSampler.sample_file` over the whole file | per-frame telemetry (SRT, djmd or exiftool) | after indexing, over all frames (`run_detection_pipeline`), then auto-analysis results go to the map |
| Mission Source with telemetry (Path B): a file with a `.srt` sidecar or embedded djmd | 5 s MP4 segments, sampled in order with the cadence carried over | telemetry parsed once from the source (drongo: sidecar first, then embedded; TAE's djmd parser as fallback) | per frame on the detector worker (`_stream_detect_frame`) |
| Mission Source without telemetry (Path A): a live URL, or a file without telemetry | ffmpeg JPEGs at one per interval | fixed anchor (operator's point, `STREAM_ANCHOR_ALT_M`, nadir); positions for display only | per frame on the detector worker; it was index-only before |
| Chat query | frames already indexed | as indexed | over all frames, like an upload |

```mermaid
sequenceDiagram
  participant L as Segment loop
  participant D as Detector worker
  participant V as Track VLM worker
  participant M as Map and panels
  L->>L: sample frame (every 3 s) + index row
  L->>D: submit (replaces any waiting frame)
  D->>D: OmDet-Turbo, NMS, geolocate, track
  D->>M: commit records (map at most every 10 s)
  D->>V: new tracks
  V->>V: wait for idle detector (max 15 s), ask P(yes)
  V->>M: verdict: confirm or remove
  M->>V: Ask VLM click (jumps the queue)
  V-->>M: one-sentence description
```

Indexing is fast without CLIP, so the segment loop indexes every sampled frame; the detector worker skips frames when it falls behind. In a stream, records are rebuilt from the whole track history after each frame and each track's VLM verdict is kept.

## Stage-by-stage design

Each stage below names its module and the choice behind it.

### 1. Mission intent, once per mission (`ai/intent.py`)

The mission definition is parsed once into a six-field `SlimIntent`: `intent`, `object_classes`, `canonical_label`, `attributes`, `scene_context`, `anomaly_hint`. The default provider is Ollama with `qwen3.5:2b` (29/30 in `tools/intent_eval`; the legacy 22-field schema scored 18–24/30 and ran 5–7 times slower).

- The Ollama call constrains the JSON output with the schema and turns thinking off.
- Fallback chain: Ollama, then OpenRouter (if a key is set), then keywords. The keyword fallback now strips request words and splits qualifiers ("find all red cars" gives class `car`, attribute `red`).
- Results are cached per request text; a keyword-fallback result is reused for 5 minutes, then the LLM is retried.
- `slim_to_classified()` fills the legacy `ObjectDetectionParams` fields with defaults, so the anomaly path and the old per-detection VLM mode keep working.

Classes are plain nouns; qualifiers go to `attributes`. A colour in the detector prompt does not filter ("orange car" alone boxed yellow cars at 0.45–0.68), so attributes are decided per track by the VLM.

### 2. Mission setup warm-up (`main._prepare_mission`)

When a mission is activated or its definition or intents change, a background thread classifies the definition, loads OmDet-Turbo and encodes the class names (`OmDetTurboDetector.prepare`), then loads the local VLM. OmDet-Turbo keeps class-name embeddings in an LRU cache (100 entries), so after setup each frame pays only the image cost.

### 3. Sampling (`core/video.py`, `core/streaming.py`)

`VIDEO_SAMPLE_INTERVAL_SEC` (default 3.0 s) now drives all three paths; `VIDEO_ADAPTIVE_SAMPLING` (default off) applies to all paths with telemetry.

- **Uploaded video:** `VideoSampler.sample_file` with the setting, as before.
- **Live stream with telemetry (Path B):** the segment loop passes the setting and a new `first_ms` phase, so the cadence runs across 5 s segments instead of restarting at 0 in each.
- **Live stream without telemetry (Path A):** ffmpeg extracts one frame per interval (`fps=1/interval`); it was hard-coded at 2 s and these frames were never sent to detection.

### 4. Frame index (`core/ingestion.py`)

Each sampled frame becomes one LanceDB row covering the whole frame, with the ground footprint of its four pixel corners from drongo. A frame whose corners reach the horizon or beyond `OD_MAX_GROUND_RANGE_M` keeps 640 px tile rows instead (see stage 7). The row schema is unchanged.

CLIP vectors are computed only for missions that allow `anomaly_detection` (`needs_embeddings`), the only reader of them. Other rows carry a zero vector, and CLIP is no longer loaded for OD-only missions.

### 5. Detector inputs (`detection_inputs`)

`OD_INPUT_MODE` selects `frame` (default) or `tiles`. In frame mode the whole frame is passed as one "tile" at (0, 0), so NMS, geolocation, tracking and the UI keep their tile interfaces. The function adapts to whatever the index holds:

- frame mode on old tile rows: one frame record is built, its corners taken from the corner tiles;
- tiles mode on frame rows: the frame is split into 640 px tiles (64 px overlap), each footprint projected through the frame homography.

Tile novelty and the background tile worker apply only in tiles mode.

### 6. Detector (`ai/detectors.py`)

`OmDetTurboDetector` wraps `omlab/omdet-turbo-swin-tiny-hf` (transformers), shared by all callers behind a lock.

- Threshold: one value, `OD_CONFIDENCE` = 0.25, replacing the easy/medium/hard table (kept for Grounding DINO).
- One box per object: a class-agnostic NMS at IoU 0.5 keeps the top class when OmDet returns the same box for two classes.
- Decoder queries: 900. Cutting to 300 saves about 17% for 4 points of recall, mostly on non-COCO objects.
- `_fix_meta_buffers` repairs the Swin attention mask that transformers < 4.52 with timm ≥ 1.0.20 leaves on the meta device.
- A `busy` event is set during each call; the VLM queue waits on it.

`OD_DETECTOR = gdino_replicate` restores the Replicate path unchanged.

### 7. NMS, size filter, geolocation (`detect_candidates`)

Cross-tile NMS and the minimum box side (8 px) are unchanged. Geolocation changed: a box centre is placed through the plane homography fitted to the four footprint corners, not bilinear interpolation. On flat ground a pinhole camera maps pixels to ground by exactly such a homography, so four corners fix it. Bilinear was exact only at nadir: over a whole frame it is off by 12 m at −60° pitch and 58 m at −40°; the homography is off by under 1 mm. A collapsed footprint falls back to bilinear. In a frame stored as tiles, a box is placed through the tile that contains it.

### 8. Tracking (`track_stage`)

Velocity-aware association per `canonical_label`, with track IDs derived from each track's first detection, so the IDs stay stable when the stream rebuilds the tracks after each frame. Motion is extrapolated over at most `TRACK_MAX_GAP_FRAMES` (4) sampling intervals; after a longer gap a track is matched only where it was last seen (5 m). Without this limit the cold-start gate (30 m/s × gap) linked different parked cars seen 69 s apart.

A detection may join a track when it lies inside the track's gate around the predicted position and, with `TRACK_APPEARANCE`, looks compatible:

- **Colour signature** of the box's inner 70 %: the share of bright (L > 200) and dark (L < 70) pixels and the median a/b in Lab. Full colour histograms did not work: the same dark car in sun and in shade differed as much as two different cars. The share of very bright pixels separates white/silver from dark reliably; a/b separates coloured objects and vegetation. A distance above `TRACK_COLOUR_MAX` (0.6) forbids the pair.
- **Ground area** of the box from its four corners on the footprint. Axis-aligned boxes around oblique, rotated objects overstate it 4–6×, so it only rules out gross mismatches (ratio above `TRACK_SIZE_MAX_RATIO`); boxes touching the frame edge have no area.

With `TRACK_ASSIGN = global`, all detections of one frame are paired with the open tracks at once (Hungarian, `scipy.optimize.linear_sum_assignment`), minimising the sum of distance/gate plus the weighted appearance terms; `greedy` keeps the old one-detection-at-a-time behaviour. Nothing in this logic depends on the object class.

`tools/replay_tracks.py <mission>` re-runs only the tracker on a finished mission's saved detections (about a second), for comparing settings on real data. On the `cars` mission it fixed the white/dark car swap and kept a grass false positive out of a car track, which let the VLM reject it. It cannot separate two similar dark cars when one slows and turns between frames 9 s apart; shorter intervals between analysed frames are the remedy.

### 9. Per-track VLM (`ai/track_vlm.py`)

With `OD_VERIFY = track` (default) detections are not checked one by one. Each new track with at least `TRACK_VLM_MIN_DETECTIONS` detections is queued once:

1. Crop: its best detection, box + 20% of its longer side ("tight20", the best crop in the verifier tests), cut from the full frame.
2. Class question: "Target: car, truck. Is the object at the centre of the image a match? Answer Yes or No." Score = P(yes) from the first answer token's logits; no text is generated.
3. Attribute questions, one per mission attribute, only if the class passes.
4. Confirmed if every P(yes) ≥ `TRACK_VLM_THRESHOLD` (0.5); otherwise rejected, and with `TRACK_VLM_HIDE_REJECTED` the track leaves the map and panels.

Backends: `local` (Qwen3-VL-2B-Instruct, transformers, float32 on the i5) or `remote` (the OpenRouter VLM, answer read as yes/no). `off` leaves tracks unverified. `OD_VERIFY = detection` restores the old per-detection remote batch.

### 10. On-click VLM

The detection card has an **Ask VLM** button (`POST /vlm_describe/{det_id}`). It queues a one-sentence description of the same tight crop at top priority, ahead of track checks, and the route waits for the answer (up to 180 s).

## Concurrency and scheduling

One detector call at a time, one VLM job at a time, and no queue that can grow without bound.

| Thread | Owner | Queue | Policy |
| --- | --- | --- | --- |
| Segment loop / Path A frame poller | `StreamManager` | none | samples and indexes every frame, in order |
| Detector worker | `LatestFrameWorker` (`core/od_worker.py`) | one slot | a new frame replaces the waiting one; skipped frames stay indexed |
| Track VLM worker | `TrackVLMWorker` (`ai/track_vlm.py`) | priority heap, ≤ 50 track jobs | clicks first; a track job starts when the detector is idle (waits at most 15 s); oldest track jobs dropped beyond the cap |
| Mission preparation | `_prepare_mission` | none | one background thread per mission change |
| Background tiles (tiles mode only) | `BackgroundDetectionWorker` | unbounded (existing) | unchanged |

The detector and the VLM never compute at the same time (`COMPUTE_LOCK` in `ai/detectors.py`): two torch calls in parallel threads of one process each start their own OpenMP thread team, and both then ran 5–60× slower (a 2 s detector call took 6–15 s, a 7 s check 59–110 s). A track check starts when no frame is running or waiting, and cannot be interrupted. While a live source runs, track checks are deferred to its end (`TRACK_VLM_IN_STREAM = defer`): in the first i5 run each check took 27–45 s and held up detection for 10–15 frames, which broke tracks apart. Clicks still run at once. A file source is read at its native rate (`ffmpeg -re`), and the end of the source is detected: the video panel header switches to "Stream ended", its footer counts the remaining track checks, and the navbar button shows "Analysing…" (disabled) until the last frame and every check are done; `/stream/start` is refused meanwhile. Without the deferral the schedule would be:

```
time (s)        0     3     6     9     12
frame sampled   ◆     ◆     ◆     ◆     ◆
detector call   [==]  [==]  [==]  [==]
track check       [================]          ← one 6–7 s check overlaps two detector calls
```

At 3 s sampling the detector leaves about 1 s free per interval, so a backlog of new tracks drains at roughly one per 7–10 s. A faster VLM build (TODO) or a longer interval shortens it.

## Configuration reference

All settings live in `src/config.py` and can be overridden in `.env`. Settings removed or renamed: none. Defaults changed: `VIDEO_SAMPLE_INTERVAL_SEC` 2.0 → 3.0, `VIDEO_ADAPTIVE_SAMPLING` True → False.

| Setting | Default | Meaning |
| --- | --- | --- |
| `OD_DETECTOR` | `omdet` | `omdet` (local) or `gdino_replicate` (cloud, old path) |
| `OD_INPUT_MODE` | `frame` | `frame`: one detector call per frame; `tiles`: 640 px tiles with novelty |
| `OD_MODEL_ID` | `omlab/omdet-turbo-swin-tiny-hf` | Detector checkpoint |
| `OD_THREADS` | 8 | Torch threads per detector call (8 fastest on the i5) |
| `OD_NUM_QUERIES` | 900 | Decoder queries; 300 is \~17% faster, \~4 points less recall |
| `OD_CONFIDENCE` | 0.25 | Detector score threshold (OmDet) |
| `OD_BOX_NMS_IOU` | 0.5 | Class-agnostic NMS: one box per object |
| `OD_VIEW_WINDOW_PX` | 640 | Crop window for UI images in frame mode |
| `OD_VERIFY` | `track` | `track`, `detection` (old per-detection VLM) or `off` |
| `TRACK_VLM_BACKEND` | `local` | `local` (Qwen3-VL-2B), `remote` (OpenRouter `VLM_MODEL`) or `off` |
| `LOCAL_VLM_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | Local VLM checkpoint |
| `LOCAL_VLM_THREADS` | 8 | Torch threads for the VLM (it never runs beside the detector) |
| `LOCAL_VLM_DTYPE` | `auto` | `float32`, `bfloat16` (fast only with AVX512-BF16 / AMX), or `auto`: bfloat16 where the CPU has it natively, else float32 |
| `TRACK_MAX_GAP_FRAMES` | 4 | Sampling intervals over which a track's motion is extrapolated |
| `TRACK_ASSIGN` | `global` | `global`: per-frame minimum-cost assignment; `greedy`: old nearest-first |
| `TRACK_APPEARANCE` | True | Colour and ground-size cues in association |
| `TRACK_COLOUR_MAX` | 0.6 | Colour distance above which a detection never joins a track |
| `TRACK_COLOUR_WEIGHT` | 1.0 | Weight of colour distance in the cost |
| `TRACK_SIZE_MAX_RATIO` | 2.5 | Ground-area ratio above which a detection never joins |
| `TRACK_SIZE_WEIGHT` | 0.2 | Weight of \|log area ratio\| in the cost |
| `TRACK_VLM_THRESHOLD` | 0.5 | P(yes) needed to confirm a track or attribute |
| `TRACK_VLM_MIN_DETECTIONS` | 1 | Detections a track needs before it is checked |
| `TRACK_VLM_HIDE_REJECTED` | True | Rejected tracks leave the map and panels |
| `TRACK_VLM_CROP_PAD` | 0.20 | Crop margin as a share of the box's longer side |
| `TRACK_VLM_QUEUE_MAX` | 50 | Pending track checks; the oldest are dropped first |
| `TRACK_VLM_IN_STREAM` | `defer` | `defer`: track checks wait until a live source ends; `interleave`: between frames |
| `INTENT_KEEP_ALIVE` | `10m` | How long Ollama keeps the intent model loaded after a request |
| `INTENT_PROVIDER` | `ollama` | `ollama` or `openrouter` |
| `INTENT_SCHEMA` | `slim` | `slim` or `full` (legacy, OpenRouter only) |
| `INTENT_OLLAMA_MODEL` | `qwen3.5:2b` | Local intent model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `INTENT_TIMEOUT_S` | 90 | Intent call timeout before the fallback |
| `VIDEO_SAMPLE_INTERVAL_SEC` | 3.0 | Seconds between frames given to OD, all paths |
| `VIDEO_ADAPTIVE_SAMPLING` | False | Interval from altitude and speed (overlap target) |

## Modules and interfaces

Three modules are new; six are changed. The LanceDB row schema and the `_state["detections"]` record keep all their fields; the record gains three.

| Module | Status | Public interface |
| --- | --- | --- |
| `ai/detectors.py` | new | `get_detector()`, `OmDetTurboDetector.detect(img, classes, threshold)` → `[{bbox, score, label}]`, `.prepare(classes)`, `.busy`; `detector_busy()`; `box_nms()` |
| `ai/track_vlm.py` | new | `TrackVLMWorker.submit_tracks(tracks, params)`, `.describe(det_id, parent_path, bbox_frame)`, `.warm_up()`, `.reset()`; `LocalVLM`, `RemoteVLM` (`p_yes`, `describe`); `crop_box()` |
| `core/od_worker.py` | new | `LatestFrameWorker.submit(key, fn)`, `.clear()`, `.skipped`, `.done` |
| `ai/detection_pipeline.py` | changed | `detection_inputs(rows, mode)`, `detect_candidates(...)`, `run_local_detector_stage(...)`, `pixel_to_geo(tile, u, v)`, `footprint_homography(tile)`, `detector_threshold(params)`; `run_detection_pipeline` signature unchanged; CLIP pre-filter removed |
| `ai/detection_session.py` | changed | `stream_detect_and_commit` calls `detect_candidates`; `view_window(det)`; `commit_tracks` skips rejected tracks |
| `ai/intent.py` | changed | `SlimIntent`, `SLIM_PROMPT`, `slim_to_classified()`; `IntentClassifier(provider, schema, ...)` with Ollama, cache, `cached()` |
| `core/ingestion.py` | changed | `run_ingestion(..., embed, mode)`, `needs_embeddings(intents)` |
| `core/streaming.py`, `core/video.py` | changed | one sampling setting; `sample_file(..., first_ms)` |
| `main.py` | changed | `_prepare_mission`, `_stream_detect_frame`, `_index_stream_frame`, `_on_track_vlm_result`, route `POST /vlm_describe/{det_id}` |

**New detection record fields**

- `vlm_status`: `queued`, `pending`, `confirmed`, `rejected`, `error` or `n/a`.
- `vlm_attributes`: `{attribute: P(yes)}`.
- `confirmed`: now false for a rejected track that is kept (`TRACK_VLM_HIDE_REJECTED = False`).
- `vlm_confidence` holds the track's P(yes).

`gdino_confidence` keeps its name and holds the detector score, whichever detector ran.

**Shared state.** `_state["track_vlm"]` maps `track_id` to the check result. It is cleared on mission switch and stream start, and it is read by `build_detection_record`, so the per-frame rebuild in streaming keeps each track's verdict.

## Measurements and validation

The pipeline ran end to end through the app's own routes on the ActiveTrack clip (72 s, 1458 × 820, DJI telemetry), with 16 new unit tests and the existing suite passing (38 + 11 od\_verifier tests). The runs used the cloud workspace (2 vCPU Xeon with AMX), not the i5; i5 figures come from the earlier native benchmarks.

| Measure | Cloud, 2 threads | i5-13420H, 8 threads |
| --- | --- | --- |
| OmDet-Turbo, one whole frame | 1.0 s (2.2–3.1 s with ffmpeg running beside it) | 2.0 s |
| OmDet-Turbo model load | 2.6–17.7 s (disk cache) | not measured |
| Qwen3-VL-2B, one track check | 0.9–2.5 s (bfloat16, AMX); first call 7.7 s | 6–7 s (float32) |
| On-click description | 3.7 s | not measured |
| Intent, Qwen3.5-2B via llama.cpp | 11 s median | not measured |

**Uploaded clip (query path).** 25 frames sampled at 3 s; 53 boxes; 51 after NMS; 8 tracks. Upload, indexing and auto-analysis took 76 s, of which the detector stage took 62 s. The VLM then checked all 8 tracks in 22 s: 7 confirmed (P(yes) 0.83–0.98), 1 rejected (0.41). The rejected track was two low-score boxes (0.27 and 0.33) on grass at the frame edges; the VLM was right.

**Live stream (Path B, the same file as source).** The sampling cadence continued across segments (frames at 0, 3, 6 … 39 s). ffmpeg read the file faster than real time, so the detector worker skipped 20 of 25 frames and always processed the newest one, as designed. Track checks ran between detector calls; one track of four was rejected.

**Geolocation.** Against drongo's ray projection over a 3840 × 2160 frame at 85 m: homography error under 1 mm at −90°, −60° and −40° pitch; bilinear interpolation error 0, 12 and 58 m.

**Per-frame trace.** Each stream run writes `<mission>/trace.jsonl` (run_start, indexed, od_skipped, od_done with wait and detector times, vlm_queued, vlm_done, vlm_click), and the console shows one line per processed frame (`TAE.Trace`); per-step lines are now DEBUG.

**i5 runs of the whole app (`cars` mission).** Detector 3–15 s per frame and VLM checks 27–41 s for the first ones, falling to 7 s, with RSS rising from 1.3 to 8.3 GB: Windows had paged the idle float32 VLM out, with 0.07–1.8 GB of the 16 GB free during runs. Memory, not CPU, set these times.

**VLM precision** (`tools/vlm_dtype_check.py`, 233 labelled crops, cloud CPU with AVX512-BF16, 2 cores): bfloat16 187/233 correct at 1.5 s per crop; torch dynamic int8 (per-tensor or per-channel, with or without the vision tower) 136/233, changing 101 verdicts, so int8 is not offered.

**Found and fixed during the runs.** With Ollama unreachable, the intent fallback chain was retried on every stream frame, adding 2–4 s each; keyword-fallback results are now reused for 5 minutes.

## Limitations, risks and TODO

The main open risk is the VLM's cost on the i5: at 6–7 s per check it keeps up with new tracks only at a moderate rate, it shares cores with the detector, and at 8 GB in float32 it is paged out when memory is short.

- **Small objects.** A 4K frame is resized to the detector's input size; objects under about 20 px may be missed. `OD_INPUT_MODE = tiles` is the fallback, at about 1.7 s per tile.
- **CPU sharing.** The detector and the VLM take turns (`COMPUTE_LOCK`). A running track check cannot be interrupted, so it can delay the next frame by up to 7 s on the i5.
- **Flat-ground assumption.** The homography assumes a plane through the footprint corners; relief and tall objects shift positions, as before.
- **Speed from geolocation noise.** Parked cars showed 0.4–2.3 m/s, so `is_moving` (threshold 1 m/s) is unreliable for parked objects. This predates the change.
- **Untested.** Attribute (colour) questions on real footage; the remote VLM backend for track checks; Path A (no telemetry) end to end; the native i5 run of the whole app.
- **Anomaly path.** Unchanged, except that it now retrieves frames by a whole-frame CLIP vector in frame mode, which is coarser than per-tile retrieval.

**TODO (also in `src/TODO.md`)**

- [ ] Smaller/faster local VLM for CPUs without native bfloat16: llama.cpp GGUF Q8_0 server with logprobs (torch dynamic int8 measured and rejected)
- [ ] Check the tracker's colour limits on other missions (grey and silver vehicles) with `tools/replay_tracks.py`
- [ ] Measure attribute questions on real footage
- [ ] Real footage with non-COCO objects, for the detector and the VLM
- [ ] Native i5 timing of the intent parser with Ollama `qwen3.5:2b`
- [ ] Tiny-object detection beyond tiles mode
