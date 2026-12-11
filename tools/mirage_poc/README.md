# Mirage OD PoC — step 1 (offline harness)

Measures whether Cactus Mirage can replace CLIP pre-filter + Grounding DINO + VLM verification
in the object-detection pipeline. Nothing here is wired into the app. It imports TAE's tiling,
`Detection`, NMS and context-crop code from `src/`, so run it from the TAE environment.

    pip install -U cactus-compute        # engine + weights download on first use

Below, `<clip>` is the video path and `M` is `python tools/mirage_poc/mirage_poc.py`.

## What the first probe showed (2026-12-10, dji_overlay_activetrack.mp4)

- Output keys are `name`, `bbox` (`[x1, y1, x2, y2]`, 0–1000), `score`; form fields return
  `{"value", "probabilities"}`. The parser matches.
- Every call took 1.8–3.2 s. Speed is the main open question: run `speed`.
- Mirage's own name is not reliable from above: one SUV came back as "cylindrical object".
  The enum verify call still said "car". So `run` now verifies every box, not only named ones.
- The yes/no presence form was near chance. It is off by default (`--presence` to measure it).

## Commands

    M speed   --classes car --video <clip>
    M boxform --classes car --video <clip>
    M run     --classes "car:vehicle|suv|van|truck" --video <clip> --out out/activetrack ^
              --tile-sizes 1458,640 --interval 4
    M eval    --out out/activetrack --labels labels.json

| Command | What it does |
|---|---|
| `speed` | Times one tile at several engine thread counts, input sizes and options. Writes `speed.md`. |
| `boxform` | Tries ~35 spellings of the undocumented box form field. A rejected form costs under 1 ms. |
| `probe` | Prints raw JSON for the centre tile of a few frames. |
| `run` | Full pass. Writes `report.md`, `overlays/`, `detections.json`, `raw.jsonl`, `frames/`. |
| `eval` | Re-scores a finished run against labels or a TAE `detections.json`; no model calls. |

## How `run` maps to the current pipeline

| Call | Replaces | What it does |
|---|---|---|
| `describe` (objects, bbox, score) | Grounding DINO | Every box is a proposal |
| `extract` enum (classes + "other") on a context crop | Qwen verification | Confirms or rejects a proposal |
| `extract` presence + count form (`--presence`) | CLIP pre-filter | "Is there a car in this tile?" |

A box is *named* when Mirage's name matches a `--classes` synonym and *confirmed* when the enum
call picks the class. The report scores three ways of using that: name only, name + verify,
verify only. `--verify all|matched|none` chooses which boxes get the enum call; unnamed boxes
larger than `--max-area` (half the tile) are treated as background and skipped.

Overlays: green = named and confirmed, yellow = confirmed under another name, red = named but
rejected, white = reference.

Expect roughly 30 minutes for the `run` line above at ~2.5 s per call.

## Scoring

Hand labels: open `labeler.html` in a browser, choose the images in `<out>/frames`, draw boxes,
save `labels.json`, then run `eval`. To compare with the current pipeline, run the clip as a TAE
mission and use `--frames-dir <mission>/frames --baseline <mission>/detections.json` so file
names match. Matching uses TAE's `_iou` (standard or containment, whichever is larger) at 0.5.

## Limits

- `test_mirage_poc.py` uses a stand-in model; only `probe` has run against the real engine.
- s/frame covers all tiles and all calls. The live pipeline would send novel tiles only.
- Calls are serialized by the Cactus runtime; the thread count is fixed when the model loads.

## Other detectors (added 2026-12-10)

`--backend` on `run` selects another detector; see `detectors.py` for the spec strings
(`yolox:<onnx>`, `yoloe:<onnx>`, `omdet`, `owlv2`, `gdino`). The text-prompted ones need
`pip install torch transformers timm`.

    python tools/mirage_poc/bench.py --frames-dir out/activetrack/frames --classes car omdet
    python tools/mirage_poc/compare.py --labels out/od_compare/labels.json --classes "car:truck|bus" out/od_compare/runs/omdet ...

Results so far: `out/od_compare/comparison.md`.
