# Motion detection

Finds things that move on the ground (vehicles, people, birds) in drone video taken
from a moving camera, and puts them on the map. Georeferencing comes from
[drongo](https://github.com/mistabra-labs/drongo) (`drongo-geo` on PyPI).

## Pipeline (per frame, `src/core/motion_worker.py`)

1. **Geometry.** `GeoContext` (`src/core/georef.py`) reads the telemetry with drongo
   (SRT sidecar first, then embedded DJI metadata) and gives a `FrameGeometry` per frame.
   The camera is `CAMERA_*`, or `<video name>.camera.json` next to the video or one
   folder up (`{"sensor_w_mm": .., "focal_mm": ..}`, e.g. for cropped clips).
   Gimbal angles are refined from the image (`src/core/attitude.py`): DJI writes them in
   0.1° steps, about 5 px at 4K.
2. **Foreground.** Ground motion between frames (KLT homography) is removed and the
   difference thresholded (MOG2). Close-range footage (a 4 m target spans ≥ 24 detection
   px) also differences over several frames near candidates, so a slow, uniform car is
   not reduced to edge slivers.
3. **Blobs.** Size gate in metres, pieces within 1.5 m merged, blobs whose changed
   pixels are mostly green dropped (leaves in the wind).
4. **Tracks.** Confirmed after `MOTION_PERSIST_FRAMES` consecutive hits.
5. **Is it static?** Two tests, both must leave a track as a mover:
   - *Fixed point* (`src/core/motion_geo.py`): is there one point, at some height in the
     terrain range, that explains all camera rays to the blob? Chi-square test with the
     pixel and pose errors.
   - *Residual motion* (`src/core/residual_motion.py`): after removing the ground motion,
     a static object at any height can only shift along one direction (the epipolar line);
     motion across it means the object moves.

## Statuses

| status | meaning | on the map |
|---|---|---|
| `clear` | moving | yes |
| `world_fixed` | static (`suppressed_by`: `world_fixed` or `parallax`) | no |
| `unverifiable` | no telemetry: camera motion unknown | yes, colour `#7a7aff` (`MOTION_SHOW_UNVERIFIED`) |
| `unlocatable` | above the horizon | no |
| `pending` | not decided yet | no |

## Main settings (`src/config.py`)

| setting | default | |
|---|---|---|
| `MOTION_TERRAIN` | `urban` | height range for static objects: `urban` −10…150 m, `open_flat` −10…40 m, `open_mountain` ± `MOTION_TERRAIN_RELIEF_M` |
| `MOTION_MIN_TARGET_SPEED_MS` | 1.0 | slowest target that must be seen as moving |
| `MOTION_SHOW_UNVERIFIED` | True | show tracks of streams without telemetry |
| `MOTION_VEGETATION_GATE` | True | drop green blobs (colour video only) |
| `MOTION_RESIDUAL_TEST` | True | the residual-motion test |
| `MOTION_PROCESS_FPS` | 0 | limit processed frames per second (0 = all); costs quality |
| `MOTION_SAVE_VIDEO` / `_LIVE` | True / False | annotated video in `motion_tracks/` (files / live streams) |
| `STREAM_ANCHOR_ALT_M` | 80 | assumed altitude for streams without telemetry |

## Streams

Every source is cut into video segments for the motion worker; a segment is deleted
when the telemetry loop and the motion worker are both done with it. Without telemetry
the operator's lat/lon is used as a fixed camera position and tracks are `unverifiable`.

## Testing

```
python tests/motion_replay.py run --video input/city1-25-40.mov --telemetry auto --out output/motion_replay/<name>
python tests/motion_replay.py gate output/motion_replay/<name>/*_auto
```

`run` writes `summary.json`, `motion_tracks.json`, `fixtures.json` and `motion.mp4` to
`<out>/<clip>_<telemetry>/`. `gate` checks each run folder against `tests/motion_gate.json`
(the bird in city1-25-40, both cars in `2 cars 2m`, the followed car in
`dji_overlay_activetrack`; a cap on shown movers per clip).

## Performance (i5-13420H)

4K: about 9 processed frames per second; 1458×820: about 26. Live 4K therefore lags;
a 1080p feed keeps up.
