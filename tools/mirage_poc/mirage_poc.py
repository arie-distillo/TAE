"""
tools/mirage_poc/mirage_poc.py — offline evaluation of Cactus Mirage as the
object-detection backend (step 1 of the Mirage PoC).

Nothing here is wired into the app.  The harness reuses TAE's own tiling,
Detection record, NMS and context-crop code from src/, so its results are
directly comparable with the current CLIP -> Grounding DINO -> VLM pipeline.

Commands
    probe   run a handful of centre tiles and print Mirage's raw JSON.
    speed   time one tile at several engine thread counts and input sizes.
    boxform try spellings of the undocumented box form field.
    run     full pass over sampled frames, for one or more tile sizes.
            Writes raw.jsonl, detections.json, overlays/ and report.md.
    eval    re-score an existing run against hand labels and/or a TAE
            detections.json, without calling the model again.

Examples (from the repo root)
    python tools/mirage_poc/mirage_poc.py probe --video clip.mp4 --classes car
    python tools/mirage_poc/mirage_poc.py run --video clip.mp4 --out out/activetrack \
        --classes "car:vehicle|sedan|suv|van|hatchback" --tile-sizes 640,320
    python tools/mirage_poc/mirage_poc.py eval --out out/activetrack --labels labels.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.ingestion import TILE_OVERLAP, _iter_tiles                      # noqa: E402
from ai.detection_pipeline import (                                       # noqa: E402
    Detection, _iou, _nms_frame, _padded_upscaled_crop,
)

MODEL_INPUT_PX = 512          # Mirage input side (Cactus blog)
MODEL_GRID     = 16           # Mirage feature grid side (Cactus blog)

# Mirage's JSON key names are undocumented: accept the plausible spellings.
_NAME_KEYS  = ("name", "label", "class", "category", "noun", "text")
_SCORE_KEYS = ("score", "confidence", "conf", "probability", "prob")
_BOX_KEYS   = ("bbox", "box", "bboxes", "boxes", "instances")


# ─────────────────────────────────────────────────────────────────────────────
# Classes
# ─────────────────────────────────────────────────────────────────────────────

def parse_classes(spec: str) -> dict[str, list[str]]:
    """'car:vehicle|van,person' -> {'car': ['car','vehicle','van'], 'person': ['person']}"""
    out: dict[str, list[str]] = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, syn = part.partition(":")
        name = name.strip().lower()
        out[name] = [name] + [s.strip().lower() for s in syn.split("|") if s.strip()]
    if not out:
        raise SystemExit("--classes is empty")
    return out


def match_class(obj_name: str, classes: dict[str, list[str]]) -> str | None:
    """Canonical class whose term appears as a whole word in Mirage's object name."""
    words = set(re.findall(r"[a-z]+", obj_name.lower()))
    words |= {w[:-1] for w in words if w.endswith("s")}          # crude plural
    for canon, terms in classes.items():
        if any(set(t.split()) <= words for t in terms):
            return canon
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Frames
# ─────────────────────────────────────────────────────────────────────────────

def sample_video(video: Path, interval_s: float, out_dir: Path,
                 start_s: float = 0.0, end_s: float | None = None) -> list[Path]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s    = n_frames / fps if n_frames else 0.0
    end_s    = min(end_s, dur_s) if end_s else dur_s
    paths, t = [], start_s
    while t <= end_s + 1e-6:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        p = out_dir / f"{video.stem}_t{int(round(t * 1000)):07d}.jpg"
        cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
        t += interval_s
    cap.release()
    if not paths:
        raise SystemExit(f"no frames read from {video}")
    return paths


def list_frames(frames_dir: Path) -> list[Path]:
    paths = sorted(p for p in frames_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        raise SystemExit(f"no images in {frames_dir}")
    return paths


def frames_from_args(args, out: Path) -> list[Path]:
    if args.frames_dir:
        return list_frames(Path(args.frames_dir))
    if not args.video:
        raise SystemExit("give --video or --frames-dir")
    return sample_video(Path(args.video), args.interval, out / "frames", args.start, args.end)


# ─────────────────────────────────────────────────────────────────────────────
# Model access
# ─────────────────────────────────────────────────────────────────────────────

def load_model(threads: int = 0, backend: str = "mirage", classes: dict | None = None):
    """Load Mirage (calls are serialized by the Cactus runtime), or another detector backend."""
    if backend != "mirage":
        from detectors import load_backend
        return load_backend(backend, classes or {}, threads)
    try:
        import cactus
    except ImportError as exc:
        raise SystemExit("pip install -U cactus-compute") from exc
    if threads:
        cactus.set_threads(threads)
    return cactus.Mirage()


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    try:
        res = fn(*a, **kw)
    except Exception as exc:                        # engine errors are data here
        res = {"_error": f"{type(exc).__name__}: {exc}"}
    return res, (time.perf_counter() - t0) * 1000.0


# ─────────────────────────────────────────────────────────────────────────────
# Tolerant parsing of Mirage output
# ─────────────────────────────────────────────────────────────────────────────

def _first(d: dict, keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _one_box(b, order: str):
    """One box in 0-1000 units -> [x1,y1,x2,y2] in 0-1 units, or None."""
    if isinstance(b, dict):
        if isinstance(_first(b, _BOX_KEYS), (list, tuple, dict)):
            return _one_box(_first(b, _BOX_KEYS), order)
        x1 = _first(b, ("x1", "xmin", "left", "x"));  y1 = _first(b, ("y1", "ymin", "top", "y"))
        x2 = _first(b, ("x2", "xmax", "right"));      y2 = _first(b, ("y2", "ymax", "bottom"))
        if x2 is None and b.get("w") is not None and x1 is not None:
            x2, y2 = x1 + b["w"], y1 + b["h"]
        vals = [x1, y1, x2, y2]
    elif isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
        a = [float(v) for v in b]
        vals = {"xyxy": a, "yxyx": [a[1], a[0], a[3], a[2]],
                "xywh": [a[0], a[1], a[0] + a[2], a[1] + a[3]]}[order]
    else:
        return None
    if any(v is None for v in vals):
        return None
    x1, y1, x2, y2 = (min(1.0, max(0.0, float(v) / 1000.0)) for v in vals)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def parse_objects(result: dict, order: str = "xyxy") -> list[dict]:
    """
    Flatten Mirage's `objects` into one entry per box:
        {"name", "score", "box": [x1,y1,x2,y2] in 0-1, "entity_id"}
    An entity covering several instances may carry several boxes.
    """
    objs = result.get("objects") if isinstance(result, dict) else None
    out: list[dict] = []
    for o in objs or []:
        if not isinstance(o, dict):
            continue
        name  = str(_first(o, _NAME_KEYS) or "")
        score = _first(o, _SCORE_KEYS)
        raw   = _first(o, _BOX_KEYS)
        many  = raw if (isinstance(raw, (list, tuple)) and raw
                        and isinstance(raw[0], (list, tuple, dict))) else [raw]
        for b in many:
            box = _one_box(b, order)
            if box is None:
                continue
            s = b.get("score") if isinstance(b, dict) and b.get("score") is not None else score
            out.append({"name": name, "box": box, "entity_id": o.get("id"),
                        "score": float(s) if isinstance(s, (int, float)) else 1.0})
    return out


def form_value(result: dict, field: str):
    """Value of a form field.  Mirage returns {"value": .., "probabilities": {..}} per field."""
    form = result.get("form") if isinstance(result, dict) else None
    v = form.get(field) if isinstance(form, dict) else None
    if isinstance(v, dict):
        v = _first(v, ("value", "choice", "selected", "answer"))
    return v


def form_prob(result: dict, field: str, value) -> float | None:
    """Probability Mirage gave to `value` for a form field ('-' is its abstain option)."""
    form = result.get("form") if isinstance(result, dict) else None
    v = form.get(field) if isinstance(form, dict) else None
    probs = v.get("probabilities") if isinstance(v, dict) else None
    p = probs.get(str(value)) if isinstance(probs, dict) else None
    return float(p) if isinstance(p, (int, float)) else None


# ─────────────────────────────────────────────────────────────────────────────
# Core pass
# ─────────────────────────────────────────────────────────────────────────────

def presence_form(classes: dict[str, list[str]], max_count: int) -> dict:
    form: dict = {}
    for c in classes:
        k = c.replace(" ", "_")
        form[f"{k}_present"] = {"enum": ["yes", "no"]}
        form[f"{k}_count"]   = {"type": "integer", "minimum": 0, "maximum": max_count}
    return form


def verify_form(classes: dict[str, list[str]]) -> dict:
    return {"object": {"enum": list(classes) + ["other"]}}


def run_pass(model, frames: list[Path], classes: dict[str, list[str]], tile_size: int,
             raw_fh, order: str, do_presence: bool, verify: str,
             max_count: int, min_score: float, max_area: float) -> tuple[list[Detection], dict]:
    """
    One tile size over all frames.  Returns (detections after NMS, stats).

    Every box Mirage returns is a proposal.  A proposal is "named" when Mirage's own
    name matches a class synonym, and "confirmed" when the verify call (an enum of the
    classes plus "other", asked on a context crop) picks a class.
    verify = "all"      verify every proposal smaller than max_area of the tile
             "matched"  verify only named proposals
             "none"     no verify calls; named proposals count as confirmed
    """
    overlap = max(16, round(TILE_OVERLAP * tile_size / 640))     # keep TAE's 10 % ratio
    p_form  = presence_form(classes, max_count)
    v_form  = verify_form(classes)
    ms      = defaultdict(list)                                  # call -> [ms]
    names   = Counter()                                          # every name Mirage emits
    verdicts = Counter()                                         # (name, verdict) for verified boxes
    presence = []                                                # per-tile agreement rows
    frame_s, tiles_per_frame, errors = [], [], Counter()
    all_dets: list[Detection] = []

    def log(frame, tile, call, took, result):
        raw_fh.write(json.dumps({"frame": frame.name, "tile_size": tile_size, "tile": tile,
                                 "call": call, "ms": round(took, 2), "result": result},
                                ensure_ascii=False) + "\n")
        raw_fh.flush()
        ms[call].append(took)
        if isinstance(result, dict) and "_error" in result:
            errors[f"{call}: {result['_error'][:120]}"] += 1

    for fi, frame in enumerate(frames):
        img = cv2.imread(str(frame))
        if img is None:
            errors[f"unreadable frame {frame.name}"] += 1
            continue
        t_frame, n_tiles, frame_dets = time.perf_counter(), 0, []
        for tile_img, tx, ty, tw, th in _iter_tiles(img, tile_size, overlap):
            if tw < tile_size // 4 or th < tile_size // 4:       # sliver at the frame edge
                continue
            n_tiles += 1
            tile = [tx, ty, tw, th]
            res, took = timed(model.describe, _rgb(tile_img),
                              sections=["objects"], fields=["bbox", "score"])
            log(frame, tile, "describe", took, res)

            found = Counter()
            for o in parse_objects(res, order):
                names[o["name"].lower()] += 1
                x1, y1, x2, y2 = o["box"]
                canon = match_class(o["name"], classes)
                named = canon is not None
                if o["score"] < min_score:
                    continue
                want_verify = verify == "all" or (verify == "matched" and named)
                if not named and (not want_verify or (x2 - x1) * (y2 - y1) > max_area):
                    continue                                     # background such as road, grass
                bt = [round(x1 * tw), round(y1 * th), round(x2 * tw), round(y2 * th)]
                det = Detection(
                    det_id=uuid.uuid4().hex[:10], parent_path=str(frame),
                    tile_x=tx, tile_y=ty, tile_w=tw, tile_h=th,
                    bbox_tile=bt, bbox_frame=[bt[0] + tx, bt[1] + ty, bt[2] + tx, bt[3] + ty],
                    label=o["name"], confidence=o["score"], canonical_label=canon or "",
                )
                verdict = prob = None
                if want_verify:
                    crop = _padded_upscaled_crop(tile_img, bt)
                    vres, vtook = timed(model.extract, _rgb(crop), v_form)
                    log(frame, tile, "verify", vtook, vres)
                    verdict = form_value(vres, "object")
                    prob    = form_prob(vres, "object", verdict)
                    verdicts[(o["name"].lower(), str(verdict))] += 1
                    det.confirmed = verdict in classes
                    if not named:
                        det.canonical_label = verdict if verdict in classes else ""
                else:
                    det.confirmed = named
                det.vlm_report     = {"named": named, "verdict": verdict, "p": prob}
                det.vlm_confidence = prob or 0.0
                if det.canonical_label:
                    found[det.canonical_label] += named
                    frame_dets.append(det)

            if do_presence:
                pres, ptook = timed(model.extract, _rgb(tile_img), p_form)
                log(frame, tile, "presence", ptook, pres)
                for c in classes:
                    k = c.replace(" ", "_")
                    presence.append({"cls": c, "boxes": found[c],
                                     "present": form_value(pres, f"{k}_present"),
                                     "count": form_value(pres, f"{k}_count")})

        kept = []                                                # NMS per class, as TAE does per frame
        for c in classes:
            kept += _nms_frame([d for d in frame_dets if d.canonical_label == c], 0.50)
        all_dets += kept
        frame_s.append(time.perf_counter() - t_frame)
        tiles_per_frame.append(n_tiles)
        print(f"  tile {tile_size}: frame {fi + 1}/{len(frames)}  {n_tiles} tiles  "
              f"{frame_s[-1]:.1f}s  {len(kept)} detections", flush=True)

    stats = {"tile_size": tile_size, "overlap": overlap, "frames": len(frame_s),
             "tiles_per_frame": tiles_per_frame, "frame_s": frame_s, "ms": dict(ms),
             "names": names.most_common(40), "presence": presence, "errors": dict(errors),
             "verdicts": [[n, v, k] for (n, v), k in verdicts.most_common(60)]}
    return all_dets, stats


def det_to_dict(d: Detection, tile_size: int) -> dict:
    return {"frame": Path(d.parent_path).name, "tile_size": tile_size, "class": d.canonical_label,
            "name": d.label, "score": round(d.confidence, 4), "bbox": d.bbox_frame,
            "tile": [d.tile_x, d.tile_y, d.tile_w, d.tile_h], "bbox_tile": d.bbox_tile,
            "named": bool(d.vlm_report.get("named")), "confirmed": d.confirmed,
            "verdict": d.vlm_report.get("verdict"), "p": d.vlm_report.get("p")}


# ─────────────────────────────────────────────────────────────────────────────
# References: hand labels and TAE's own detections.json
# ─────────────────────────────────────────────────────────────────────────────

def load_labels(path: Path, classes: dict[str, list[str]]) -> dict[str, list[dict]]:
    """{frame_file_name: [{"label", "bbox": [x1,y1,x2,y2] frame px}]}  (labeler.html output)"""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for frame, items in data.items():
        out[Path(frame).name] = [
            {"class": match_class(i["label"], classes) or i["label"].lower(), "bbox": i["bbox"]}
            for i in items]
    return out


def load_tae_detections(path: Path, classes: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Per-frame boxes from a mission's detections.json (confirmed tracks, every sighting)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = data.values() if isinstance(data, dict) else data
    out: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if not isinstance(r, dict):
            continue
        canon = match_class(str(r.get("label", "")), classes) or str(r.get("label", "")).lower()
        for s in r.get("trajectory") or [r]:
            b = s.get("bbox")
            if not b or s.get("tile_x") is None:
                continue
            out[str(s.get("source", ""))].append({
                "class": canon,
                "bbox": [b[0] + s["tile_x"], b[1] + s["tile_y"], b[2] + s["tile_x"], b[3] + s["tile_y"]]})
    return dict(out)


STAGES = {                                     # which boxes count as detections
    "name only":     lambda d: d["named"],
    "name + verify": lambda d: d["named"] and d["confirmed"],
    "verify only":   lambda d: d["confirmed"],
}


def score(dets: list[dict], ref: dict[str, list[dict]], classes, iou_thr: float,
          stage: str = "verify only") -> dict[str, dict]:
    """Greedy matching per frame and class.  Only frames present in `ref` are scored."""
    res = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}
    keep = STAGES[stage]
    by_frame = defaultdict(list)
    for d in dets:
        if keep(d):
            by_frame[d["frame"]].append(d)
    for frame, gts in ref.items():
        for c in classes:
            g_boxes = [g["bbox"] for g in gts if g["class"] == c]
            preds   = sorted((d for d in by_frame.get(frame, []) if d["class"] == c),
                             key=lambda d: -d["score"])
            used = set()
            for p in preds:
                best, bj = 0.0, -1
                for j, g in enumerate(g_boxes):
                    if j not in used and (v := _iou(p["bbox"], g)) > best:
                        best, bj = v, j
                if best >= iou_thr:
                    used.add(bj); res[c]["tp"] += 1
                else:
                    res[c]["fp"] += 1
            res[c]["fn"] += len(g_boxes) - len(used)
    for r in res.values():
        r["precision"] = r["tp"] / (r["tp"] + r["fp"]) if r["tp"] + r["fp"] else None
        r["recall"]    = r["tp"] / (r["tp"] + r["fn"]) if r["tp"] + r["fn"] else None
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def write_overlays(dets: list[dict], frames_by_name: dict[str, Path], out_dir: Path,
                   ref: dict[str, list[dict]] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_frame = defaultdict(list)
    for d in dets:
        by_frame[d["frame"]].append(d)
    for name, path in frames_by_name.items():
        img = cv2.imread(str(path))
        if img is None:
            continue
        s = max(1, round(img.shape[1] / 960))
        for g in (ref or {}).get(name, []):                      # reference: white
            x1, y1, x2, y2 = map(int, g["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), s)
        for d in by_frame.get(name, []):       # green: named+confirmed, yellow: verify only, red: rejected
            x1, y1, x2, y2 = map(int, d["bbox"])
            col = ((80, 220, 80) if d["named"] else (0, 220, 255)) if d["confirmed"] else (60, 60, 230)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 * s)
            cv2.putText(img, f'{d["name"]} {d["score"]:.2f}', (x1, max(12 * s, y1 - 4 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, col, s, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _pct(v):
    return "n/a" if v is None else f"{100 * v:.0f}%"


def _q(vals, q):
    return float(np.percentile(vals, q)) if vals else 0.0


def write_report(out: Path, meta: dict, stats: list[dict], dets: list[dict],
                 refs: dict[str, dict], iou_thr: float) -> None:
    classes = meta["classes"]
    L = [f"# OD PoC ({meta.get('backend', 'mirage')}) — {meta['source']}", "",
         f"- Frames: {meta['n_frames']} ({meta['frame_w']}x{meta['frame_h']} px), "
         f"sampled every {meta['interval']} s",
         "- Classes: " + ", ".join(c + " (" + "|".join(t) + ")" for c, t in classes.items()),
         f"- Verify stage: {meta['verify']}; presence form: "
         f"{'on' if meta['presence'] else 'off'}; bbox order assumed: {meta['bbox_order']}", ""]

    L += ["## Speed", "",
          "| Tile px | Tiles/frame | describe ms (median / p90) | presence ms | verify ms | "
          "s/frame (median) | Keeps up with sampling? |", "|---|---|---|---|---|---|---|"]
    for s in stats:
        m = s["ms"]
        fs = _q(s["frame_s"], 50)
        L.append(f"| {s['tile_size']} | {_q(s['tiles_per_frame'], 50):.0f} | "
                 f"{_q(m.get('describe', []), 50):.0f} / {_q(m.get('describe', []), 90):.0f} | "
                 f"{_q(m.get('presence', []), 50):.0f} | {_q(m.get('verify', []), 50):.0f} | "
                 f"{fs:.2f} | {'yes' if fs <= meta['interval'] else 'no'} |")
    L += ["", "s/frame includes every call made per frame (describe, presence, verify) and all "
              "tiles; the live pipeline would send only novel tiles.", ""]

    stages = [k for k in STAGES if meta["verify"] != "none" or k == "name only"]
    L += ["## Detections", "",
          "Named = Mirage's own name matches a class synonym. Confirmed = the verify call picked the class.", "",
          "| Tile px | Class | Named | Named and confirmed | Confirmed under another name | "
          "Frames with a confirmed box |", "|---|---|---|---|---|---|"]
    for s in stats:
        for c in classes:
            d = [x for x in dets if x["tile_size"] == s["tile_size"] and x["class"] == c]
            L.append(f"| {s['tile_size']} | {c} | {sum(x['named'] for x in d)} | "
                     f"{sum(x['named'] and x['confirmed'] for x in d)} | "
                     f"{sum(x['confirmed'] and not x['named'] for x in d)} | "
                     f"{len({x['frame'] for x in d if x['confirmed']})}/{s['frames']} |")
    L.append("")

    for ref_name, ref in refs.items():
        n = sum(len(v) for v in ref.values())
        L += [f"## Against {ref_name} ({n} boxes on {len(ref)} frames, IoU >= {iou_thr})", "",
              "| Tile px | Class | Stage | Precision | Recall | TP | FP | FN |", "|---|---|---|---|---|---|---|---|"]
        for s in stats:
            sub = [x for x in dets if x["tile_size"] == s["tile_size"]]
            for stage in stages:
                for c, r in score(sub, ref, classes, iou_thr, stage).items():
                    L.append(f"| {s['tile_size']} | {c} | {stage} | {_pct(r['precision'])} | "
                             f"{_pct(r['recall'])} | {r['tp']} | {r['fp']} | {r['fn']} |")
        L.append("")
    if not refs:
        L += ["## Accuracy", "", "No reference given. Label frames with labeler.html, then run "
              "`eval --labels labels.json` (and/or `--baseline <mission>/detections.json`).", ""]

    if meta["presence"]:
        L += ["## Presence form vs boxes (per tile)", "",
              "| Tile px | Class | Tiles | Form says yes | Has a box | Agree | Count equals boxes |",
              "|---|---|---|---|---|---|---|"]
        for s in stats:
            for c in classes:
                rows = [r for r in s["presence"] if r["cls"] == c]
                if not rows:
                    continue
                yes   = sum(r["present"] == "yes" for r in rows)
                box   = sum(r["boxes"] > 0 for r in rows)
                agree = sum((r["present"] == "yes") == (r["boxes"] > 0) for r in rows)
                cnt   = sum(r["count"] == r["boxes"] for r in rows)
                L.append(f"| {s['tile_size']} | {c} | {len(rows)} | {yes} | {box} | "
                         f"{_pct(agree / len(rows))} | {_pct(cnt / len(rows))} |")
        L.append("")

    if any(s.get("verdicts") for s in stats):
        L += ["## Verify verdict by Mirage name", "",
              "Shows what the verify call rescues (a target under another name) and what it wrongly "
              "confirms (a non-target called a class).", "",
              "| Tile px | Mirage name | Verdict | Boxes |", "|---|---|---|---|"]
        for s in stats:
            L += [f"| {s['tile_size']} | {n or '(empty)'} | {v} | {k} |" for n, v, k in s["verdicts"][:25]]
        L.append("")

    L += ["## What Mirage calls things (top names, all objects)", ""]
    for s in stats:
        L.append(f"- **{s['tile_size']} px:** " +
                 (", ".join(f"{n or '(empty)'} x{k}" for n, k in s["names"]) or "no objects parsed"))
    L.append("")
    L += ["If a target appears here under a name missing from the --classes synonyms, "
          "add the name and re-run `run`: class matching happens at run time.", ""]

    errs = {k: v for s in stats for k, v in s["errors"].items()}
    if errs:
        L += ["## Errors", ""] + [f"- {k} (x{v})" for k, v in errs.items()] + [""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────────────────

def _refs(args, classes) -> dict[str, dict]:
    refs = {}
    if args.labels:
        refs["hand labels"] = load_labels(Path(args.labels), classes)
    if args.baseline:
        refs["TAE detections.json"] = load_tae_detections(Path(args.baseline), classes)
    return refs


def cmd_run(args) -> None:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    classes = parse_classes(args.classes)
    frames  = frames_from_args(args, out)
    sizes   = [int(s) for s in args.tile_sizes.split(",")]
    h, w    = cv2.imread(str(frames[0])).shape[:2]
    print(f"{len(frames)} frames, {w}x{h}; tile sizes {sizes}; classes {list(classes)}")
    for ts in sizes:
        cell = ts / MODEL_GRID
        print(f"  tile {ts}px -> x{MODEL_INPUT_PX / ts:.2f} at model input; one grid cell = {cell:.0f} frame px")

    if args.backend != "mirage":                    # plain detectors: boxes with class names only
        args.verify, args.presence = "none", False
    model = load_model(args.threads, args.backend, classes)
    dets, stats = [], []
    with open(out / "raw.jsonl", "w", encoding="utf-8") as fh:
        for ts in sizes:
            d, s = run_pass(model, frames, classes, ts, fh, args.bbox_order, args.presence,
                            args.verify, args.max_count, args.min_score, args.max_area)
            dets += [det_to_dict(x, ts) for x in d]
            stats.append(s)

    meta = {"backend": args.backend, "source": args.video or args.frames_dir, "n_frames": len(frames), "frame_w": w,
            "frame_h": h, "interval": args.interval, "classes": classes,
            "verify": args.verify, "presence": args.presence,
            "bbox_order": args.bbox_order, "frames": {p.name: str(p) for p in frames}}
    (out / "detections.json").write_text(json.dumps(dets, indent=1), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"meta": meta, "stats": stats}), encoding="utf-8")
    _finish(out, meta, stats, dets, _refs(args, classes), args.iou)


def cmd_eval(args) -> None:
    out  = Path(args.out)
    run  = json.loads((out / "run.json").read_text(encoding="utf-8"))
    dets = json.loads((out / "detections.json").read_text(encoding="utf-8"))
    _finish(out, run["meta"], run["stats"], dets, _refs(args, run["meta"]["classes"]), args.iou)


def _finish(out, meta, stats, dets, refs, iou) -> None:
    ref_draw = next(iter(refs.values()), None)
    frames = {n: Path(p) for n, p in meta["frames"].items()}
    for s in stats:
        write_overlays([d for d in dets if d["tile_size"] == s["tile_size"]], frames,
                       out / "overlays" / str(s["tile_size"]), ref_draw)
    write_report(out, meta, stats, dets, refs, iou)
    print(f"\nreport: {out / 'report.md'}\noverlays: {out / 'overlays'}")


# The box field is undocumented.  Known from the engine's own errors: a field with
# "x-source": "bbox" is read as a box field, and it "must point at an earlier choice field".
# How it points is unknown, so `boxform` tries the plausible spellings; a rejected form
# costs under a millisecond and the error text narrows the search.
def _box_form_candidates(cls: str) -> list[dict]:
    kind = {"enum": [cls, "none"]}
    out = [{"kind": kind, "where": {"x-source": "bbox"}}]
    for v in ("kind.bbox", "bbox.kind", "kind:bbox", "bbox:kind", "kind/bbox", "bbox/kind",
              "#/kind/bbox", "bbox(kind)", "kind bbox", "bbox kind"):
        out.append({"kind": kind, "where": {"x-source": v}})
    for k in ("x-field", "x-ref", "x-target", "x-choice", "x-of", "x-for", "x-from", "x-object",
              "field", "ref", "$ref", "of", "for", "from", "target", "choice", "source", "object"):
        out.append({"kind": kind, "where": {"x-source": "bbox", k: "kind"}})
    out += [{"kind": kind, "where": {"x-source": ["kind", "bbox"]}},
            {"kind": kind, "where": {"x-source": {"bbox": "kind"}}},
            {"kind": kind, "where": {"x-source": {"field": "kind", "type": "bbox"}}},
            {"kind": kind, "where": {"type": "bbox", "x-source": "kind"}},
            {"kind": kind, "where": {"type": "array", "x-source": "bbox"}},
            {"kind": kind, "kind_bbox": {"x-source": "bbox"}}]
    return out


def _centre_tile(frame: Path, ts: int) -> np.ndarray:
    img = cv2.imread(str(frame))
    h, w = img.shape[:2]
    cy, cx = max(0, (h - ts) // 2), max(0, (w - ts) // 2)        # ActiveTrack keeps the subject central
    return img[cy:cy + ts, cx:cx + ts]


def cmd_boxform(args) -> None:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    classes = parse_classes(args.classes)
    frame   = frames_from_args(args, out)[0]
    tile    = _rgb(_centre_tile(frame, args.tile_size))
    model   = load_model(args.threads)
    errors, accepted = Counter(), []
    for form in _box_form_candidates(next(iter(classes))):
        res, took = timed(model.extract, tile, form)
        if isinstance(res, dict) and "_error" in res:
            errors[res["_error"]] += 1
            print(f"rejected  {json.dumps(form['where'] if 'where' in form else form)}\n          {res['_error']}")
        else:
            accepted.append({"form": form, "ms": round(took, 1), "result": res})
            print(f"ACCEPTED  {json.dumps(form)}  ({took:.0f} ms)\n{json.dumps(res, indent=1)[:1500]}")
    print("\ndistinct errors:")
    for e, k in errors.most_common():
        print(f"  x{k}  {e}")
    (out / "boxform.json").write_text(json.dumps({"accepted": accepted, "errors": dict(errors)},
                                                 indent=1), encoding="utf-8")
    print(f"\n{len(accepted)} accepted; saved {out / 'boxform.json'}")


# ─────────────────────────────────────────────────────────────────────────────
# Speed: where do the ~2 s per call go?
# ─────────────────────────────────────────────────────────────────────────────

def _bench_once(args) -> None:
    """Runs in a child process: the engine's thread count is fixed when the model loads."""
    frame = Path(args.frame)
    img   = cv2.imread(str(frame))
    tile  = _centre_tile(frame, 640)
    obj   = dict(sections=["objects"], fields=["bbox", "score"])
    sq    = lambda px: cv2.resize(tile, (px, px), interpolation=cv2.INTER_AREA)
    form  = verify_form(parse_classes(args.classes))
    t0    = time.perf_counter()
    model = load_model(args.threads)
    rows  = [{"case": "load model", "ms": [(time.perf_counter() - t0) * 1000.0]}]
    cases = [
        ("describe, 640 tile",                 lambda: model.describe(_rgb(tile), **obj)),
        ("describe, 640 tile, max_tokens=24",  lambda: model.describe(_rgb(tile), max_tokens=24, **obj)),
        ("describe, 640 tile, max_objects=3",  lambda: model.describe(_rgb(tile), max_objects=3, **obj)),
        ("describe, tile resized to 512",      lambda: model.describe(_rgb(sq(512)), **obj)),
        ("describe, tile resized to 256",      lambda: model.describe(_rgb(sq(256)), **obj)),
        ("describe, whole frame",              lambda: model.describe(_rgb(img), **obj)),
        ("extract enum, 640 tile",             lambda: model.extract(_rgb(tile), form)),
        ("extract enum, 128 px crop",          lambda: model.extract(_rgb(sq(128)), form)),
    ]
    for name, fn in cases:
        times, err = [], None
        for _ in range(args.reps):
            res, took = timed(fn)
            if isinstance(res, dict) and "_error" in res:
                err = res["_error"]; break
            times.append(took)
        rows.append({"case": name, "ms": times, "error": err})
    print("BENCH " + json.dumps(rows))


def cmd_speed(args) -> None:
    import os
    import subprocess
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    frame = frames_from_args(args, out)[0]
    table: dict[str, dict[str, str]] = defaultdict(dict)
    threads = [t.strip() for t in args.threads_list.split(",")]
    for t in threads:
        print(f"threads={t} ...", flush=True)
        r = subprocess.run([sys.executable, __file__, "_bench", "--frame", str(frame), "--threads", t,
                            "--classes", args.classes, "--reps", str(args.reps)],
                           capture_output=True, text=True)
        line = next((l for l in r.stdout.splitlines() if l.startswith("BENCH ")), None)
        if line is None:
            print(r.stdout[-500:], r.stderr[-1500:]); continue
        for row in json.loads(line[6:]):
            table[row["case"]][t] = (f"{min(row['ms']):.0f}" if row["ms"] else
                                     f"error: {(row.get('error') or '')[:60]}")
    L = [f"# Mirage speed — {os.cpu_count()} logical CPUs, best of {args.reps} runs, ms", "",
         "| Case | " + " | ".join(f"threads={t}" for t in threads) + " |",
         "|---|" + "---|" * len(threads)]
    L += [f"| {c} | " + " | ".join(v.get(t, "") for t in threads) + " |" for c, v in table.items()]
    L += ["", "threads=0 lets the engine choose."]
    (out / "speed.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L) + f"\n\nsaved {out / 'speed.md'}")


def cmd_probe(args) -> None:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    classes = parse_classes(args.classes)
    frames  = frames_from_args(args, out)
    frames  = frames[:: max(1, len(frames) // args.frames)][: args.frames]
    model   = load_model(args.threads)
    dump: list[dict] = []

    def show(title, res, took):
        print(f"\n--- {title}  ({took:.0f} ms)")
        print(json.dumps(res, ensure_ascii=False, indent=1)[:2500])
        dump.append({"call": title, "ms": round(took, 1), "result": res})

    for frame in frames:
        tile = _rgb(_centre_tile(frame, args.tile_size))
        print(f"\n===== {frame.name}  centre tile {args.tile_size}px")
        show("describe (defaults)", *timed(model.describe, tile))
        show("describe objects+bbox+score", *timed(model.describe, tile, sections=["objects"],
                                                   fields=["bbox", "score"]))
        show("extract presence+count", *timed(model.extract, tile, presence_form(classes, args.max_count)))
        show("extract verify enum", *timed(model.extract, tile, verify_form(classes)))
    (out / "probe.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out / 'probe.json'}")


def main(argv=None) -> None:
    ap  = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--video", help="clip to sample frames from")
        p.add_argument("--frames-dir", help="use existing frames (e.g. a TAE mission's frames, "
                                            "so names match its detections.json)")
        p.add_argument("--interval", type=float, default=2.0, help="seconds between sampled frames")
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float, default=None)
        p.add_argument("--classes", required=True, help='"car:vehicle|van,person:pedestrian"')
        p.add_argument("--threads", type=int, default=0, help="CPU threads for the engine (0 = all)")
        p.add_argument("--max-count", type=int, default=20)
        p.add_argument("--backend", default="mirage",
                       help="mirage | yolox:<onnx> | yoloe:<onnx> | omdet | owlv2 | gdino (see detectors.py)")

    p = sub.add_parser("probe"); common(p)
    p.add_argument("--out", default="out/mirage_probe")
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--tile-size", type=int, default=640)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("run"); common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--tile-sizes", default="640,320")
    p.add_argument("--bbox-order", choices=["xyxy", "yxyx", "xywh"], default="xyxy")
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--verify", choices=["all", "matched", "none"], default="all",
                   help="which boxes get the enum verify call (default: every proposal)")
    p.add_argument("--max-area", type=float, default=0.5,
                   help="unnamed boxes larger than this fraction of the tile are background")
    p.add_argument("--presence", action="store_true", help="also ask the per-tile presence/count form")
    for q in (p, sub.add_parser("eval")):
        q.add_argument("--labels", help="hand labels from labeler.html")
        q.add_argument("--baseline", help="a TAE mission's detections.json")
        q.add_argument("--iou", type=float, default=0.5)
    p.set_defaults(fn=cmd_run)
    sub.choices["eval"].add_argument("--out", required=True)
    sub.choices["eval"].set_defaults(fn=cmd_eval)

    p = sub.add_parser("boxform"); common(p)
    p.add_argument("--out", default="out/mirage_probe")
    p.add_argument("--tile-size", type=int, default=640)
    p.set_defaults(fn=cmd_boxform)

    p = sub.add_parser("speed"); common(p)
    p.add_argument("--out", default="out/mirage_probe")
    p.add_argument("--threads-list", default="1,2,4,8,0")
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=cmd_speed)

    p = sub.add_parser("_bench")
    p.add_argument("--frame", required=True); p.add_argument("--threads", type=int, default=0)
    p.add_argument("--classes", required=True); p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=_bench_once)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
