#!/usr/bin/env python
"""
ollama_check.py — find where an Ollama vision model is slow or stuck.

    python tools/od_verifier/ollama_check.py qwen3-vl:2b
    python tools/od_verifier/ollama_check.py qwen3-vl:2b --data tools/od_verifier/data/omdet_wf --timeout 300

Sends crops from the dataset in steps, each with its own timeout: text only,
thinking off, an image, a second image (Ollama reuses the cached prompt for a
repeated image, so this is the real cost per crop), the JSON schema, logprobs.
The first step that is slow, empty or failing is the cause.  Also prints what
`ollama ps` reports (model size, CPU/GPU split, context length).
"""
from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from odv.crops import make_crop                                  # noqa: E402
from odv.dataset import Dataset                                  # noqa: E402
from odv.verifiers.ollama import SCHEMA, build_question          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data" / "omdet_wf"))
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--crop", default="tight20")
    a = ap.parse_args()

    import ollama
    client = ollama.Client(host=a.host, timeout=a.timeout)
    try:
        print("Ollama server", client._client.get("/api/version").json().get("version"))
    except Exception as e:
        print("cannot reach Ollama:", e); return

    ds = Dataset.load(a.data)
    pos = [c for c in ds.candidates if c.teacher]
    def enc(c):
        crop = make_crop(ds.tile_image(c), c.bbox, a.crop)
        return crop, base64.b64encode(cv2.imencode(".jpg", crop)[1].tobytes()).decode()
    c, c2 = pos[0], pos[len(pos) // 2]
    crop, img = enc(c)
    _, img2 = enc(c2)
    q = build_question(ds.queries.get(c.query_id, {}), boxed=a.crop.endswith("box"))
    q2 = build_question(ds.queries.get(c2.query_id, {}), boxed=a.crop.endswith("box"))
    try:
        from importlib.metadata import version
        print("ollama Python package", version("ollama"), "(logprobs need 0.6.1+)")
    except Exception:
        pass
    print(f"crop {c.id}: {crop.shape[1]}x{crop.shape[0]} px, reference '{c.teacher_label}'\n")

    opts = {"temperature": 0, "num_predict": 48}
    msg = lambda text, im: [{"role": "user", "content": text, "images": [im]}]
    steps = [
        ("text only", dict(messages=[{"role": "user", "content": "Say OK."}])),
        ("text, think=False", dict(messages=[{"role": "user", "content": "Say OK."}], think=False)),
        ("image, think=False", dict(messages=msg(q, img), think=False)),
        ("other image (uncached)", dict(messages=msg(q2, img2), think=False)),
        ("+ JSON schema", dict(messages=msg(q, img), think=False, format=SCHEMA)),
        ("+ logprobs", dict(messages=msg(q, img), think=False, format=SCHEMA, logprobs=True, top_logprobs=5)),
    ]
    for name, kw in steps:
        t0 = time.perf_counter()
        try:
            r = client.chat(model=a.model, options=opts, keep_alive="30m", **kw)
            dt = time.perf_counter() - t0
            m = r["message"]
            text = (m.get("content") or "").replace("\n", " ")[:100]
            think = (m.get("thinking") or "")
            extra = f" | thinking {len(think)} chars" if think else ""
            ns = lambda k: (r.get(k) or 0) / 1e9
            evals = (f"{r.get('eval_count')} tokens out, prompt {r.get('prompt_eval_count')} tokens; "
                     f"load {ns('load_duration'):.1f} s, prompt {ns('prompt_eval_duration'):.1f} s, "
                     f"answer {ns('eval_duration'):.1f} s")
            print(f"{name:22s} {dt:6.1f} s  ({evals}){extra}\n{'':22s} -> {text}")
        except Exception as e:
            print(f"{name:22s} FAILED after {time.perf_counter() - t0:.1f} s: {type(e).__name__}: {str(e)[:150]}")
        try:
            for m in client.ps().get("models", []):
                if m.get("name", "").startswith(a.model.split(":")[0]):
                    vram, size = m.get("size_vram", 0), m.get("size", 0)
                    where = "CPU" if not vram else ("GPU" if vram >= size else f"{100 * vram // max(size, 1)}% GPU")
                    print(f"{'':22s}    loaded: {size / 1e9:.1f} GB, {where}, context {m.get('context_length', '?')}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
