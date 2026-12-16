# TODO

## Dec 2026

- [] Need to improve the whole area of Mission configuration / Missions dropdown. Look for better UX / usability concept to manage missions (create / update / remove / start / stop). Some proecific issues (which may be irrelevant in case of concept revamp)
  - Mission configuration panel not closing after action on it done, e.g. new mission defined, or a mission deleted
  - Missions dropdown not refreshed after an action (a mission added or removed) done on mission configuration panel. Screen refresh required
  - Missions dropdown captions occasionally become right aligned rather than left aligned
- [v] On mission config panel, in streaming video path, should accept a path in quotes, and remove quotes
- [v] When mission starts, a map of previous / unrelated mission is shown on a Map panel - until a new relevant map
- [v] "Stop stream" button on Video panel is not needed, there is a Stop button on navbar
- [v] When mission starts, Video panel shows a sign of broken link - until first indexed frame is displayed
- [v] 2026-12-11 12:34:00,794 | WARNING | TAE.Tracker | Detector failed tile(576,576): ReplicateError Details: status: 429   detail: Request was throttled. Your rate limit for creating  redictions is reduced to 6 requests per minute with a burst of 1 requests while you have less than $5.0 in credit. Your rate limit resets in ~10s.
- 2026-12-11 12:34:02,294 | INFO | httpx2 | HTTP Request: POST https://openrouter.ai/api/v1/chat/completions "HTTP/1.1 429 Too Many Requests"  → [v] already retried (OpenAI SDK 2× honouring Retry-After, then tenacity up to 4×); no change


## Operations

- [] add detailed logging at each step
- [1] audit
- [] Streaming a file from a local disk - what is the right behaviour at the end of the file? Can TAE stop at the end of a file?

## Misc

- [] Improve startup message if something already uploaded `_msg("TAE ready. Upload imagery to build the theater index, ""then query in natural language.", "sys"),`
- [] Optimizing novelty tile processing with pixel-wise comparison (Clause chat)

## Refactoring

- [-] Split into two services - on-edge server and cloud server

## Object detection

- [] detection of tiny objects (for now: `OD_INPUT_MODE=tiles` runs OmDet on 640 px tiles)
- [] Faster local VLM for the per-track check: Qwen3-VL-2B int8/int4 via OpenVINO or llama.cpp's own server (2-4x plausible, not measured; now ~7 s per crop on the i5 in float32)
  - 2026-12-14, measured with tools/vlm_dtype_check.py on the 233-crop verifier set (cloud CPU with AVX512-BF16, 2 cores):
    bfloat16 187/233 correct, 1.5 s/crop; torch dynamic int8 (per-tensor and per-channel, with or without the vision tower) 136/233, flips 101 verdicts -> unusable (activation outliers).
    LOCAL_VLM_DTYPE=auto now picks bfloat16 on such CPUs. For the i5 (no native bf16), next candidate: llama.cpp GGUF Q8_0 server with logprobs (block-wise quantization handles outliers).
- [] Colour / attribute questions of the per-track VLM: not yet measured on real footage
- [] Real footage with non-COCO objects, for the detector and the VLM
- [] Native i5 timing of the intent parser with Ollama `qwen3.5:2b`

## Motion detection

- [] Find suitable set of parameters for "2 cars 2m.mp4" Clause `Real-time detection of moving objects`

## VLM

- [] add context
- [] agentic intent detection
  - [v] object search intent
  - [v] anomaly detection intent
  - [] moving object intent
- [v] persistent queries
- [] VLM should confirm tracks, to keep "same" object instance as a track, and break a candiadet track of different object instances
  
## Python libraries to manipulate / seacrh geo object

- [>] see Gemini chat

## UI

- [x] have panels resizeable (and movable?). By default a large video panel takes a central place
- [x] Today clicking on Feed button on navbar opens an input panel (within Video panel) with Upload file and Stream url option and "Start stream" button. Please reorganize this as following: (1) the feed input panel should become a part of mission configuration, but without  (2) On the navbar instead of "Feed" should be a "Start/Stop stream" button. It should say Start when video is not streaming, and should say "Stop" when video is streaming 
- [] Sometimes (I noticed this after mission finishes) a Missions dropdown looks corrupted (attached)
- [check_detections] Today map is updated when there are detections. Before any detections found, on when Object detection disabled the map is not being updated at all. Please ensure periodic map updates. BTW it would be good to have a more smooth visual effect of map update
- [] When Motion detection option is on on mission configuration - Monitor panel should be visible as default. 
- [] Video panel mistakenly shows "Stop"  button alongside with "Stop" button on the navbar -it's a residue of old behaviour and should be removed
- [] Rename Video panel as Analysis. Video / Analysis panel should be visible as default only when Object or Anomaly detection options are on on mission configuration.
- [] Restore timiline and detected objects highlogh on this panel (this worked in the past)
- [] Some panels are being erratically resized and/or repositionned after certain actions
- [] Motion tracks on the map - make tooltip more meaningful. Show confidence, remove non-important data
- [] Motion tracks on the map - show only tracks with confidence above threshold (default = 70%) 
- [] Motion tracks on the map - colour by what is actually known, not by `confidence`: one colour for tracks the static check (MOTION_STATIC_CHECK) kept, another for tracks not checked yet; confidence only in the tooltip. Today green / amber / orange-red = confidence ≥0.85 / 0.60-0.85 / <0.60 (`_track_to_dict` in core/motion_shim.py), and it is miscalibrated: the city1 bird is amber (0.78), most clutter is amber or green, the ActiveTrack followed car is green. Confidence comes mostly from the fixed-point chi-square test, whose noise model is ~40x too optimistic (claude/motion-false-alarms.md). Revisit the 70% threshold above for the same reason.
- [] Refactor Create Mission drawer

## Deployment

- [] Runpod

## Defects

- [v] Delete mission doesn't work
- [v] Mission directories under DATA_DIR should be named after mission name, not mission id. The latter only as a fallback if name not defined
- [v] video playback doesn't work
- [v] polyline missing - last message in Claude `Synthetic drone video generation and streaming simulation`
- [v] video panel stall after ingestion / processing
- [] update the anomaly path to be in sync with all the changes in object detection path

## Cleanup

- [v] code duplication in `_bg_detect_callback` `_stream_on_frame_telem` and `run_detection_pipeline` → shared `detect_candidates()` (Dec 2026)
- [] migrate the map renderer to read from detections.json (as you suggested) so we can reitire tracks.json
- [] two different usages of term   `segment` - (1) image segmentation with SAM2, and (2) video segmentations. Confusing
- [] clean up capabilities per intent - Claude chat "Feature toggles"

## Geospatial

- [v] Need to have retry on detector (Grounding DINO via Replicate) calls - fix for _run_detector_on_tile in ai/detection_pipeline.py  (see Claude)
