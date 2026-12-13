"""
Local VLM through Ollama: one question per crop, structured JSON answer.

    ollama:qwen3-vl:2b          ollama:qwen3-vl:4b          ollama:qwen3-vl:8b
    ollama:qwen3.5:2b           (any Ollama model that accepts images)

The crop goes to Ollama's chat API with a JSON schema (`format=`):

    {"answer": "yes" | "no", "object": "<1-3 words>", "colour": "<one word>"}

Scores:
  p_yes   P(yes) from the token log-probabilities at the answer position
          (Ollama 0.12.11+; falls back to 1/0 when logprobs are not returned)
  yes     the answer itself, 1/0

The object and colour answers are kept per crop (`answers`); evaluate.py writes
them to <out>/answers_<backend>_<crop>.jsonl, and colour_report.py scores the
colour against reference labels such as "yellow car".

Thinking is switched off (think=False), but plain `qwen3-vl:2b` / `:4b` are the
thinking builds and ignore it: use `qwen3-vl:2b-instruct` / `:4b-instruct`. Logprobs need
the ollama Python package 0.6.1+ (pip install -U ollama) and server 0.12.11+;
without them p_yes equals the yes/no answer.
"""
from __future__ import annotations

import base64
import math
import time

import cv2
import numpy as np

from .base import RunOutput, Verifier

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": ["yes", "no"]},
        "object": {"type": "string"},
        "colour": {"type": "string"},
    },
    "required": ["answer", "object", "colour"],
}


def build_question(q: dict, boxed: bool) -> str:
    classes = q.get("object_classes") or [q.get("canonical_label") or "the target object"]
    target = " or ".join(classes)
    where = "inside the green box" if boxed else "at the centre of the image"
    return (
        "This is a crop from a drone video, seen from above at an angle. "
        f"Look at the object {where}. Is it a {target}? "
        "Reply in JSON: answer (yes or no), object (what it is, 1 to 3 words), "
        "colour (its main colour, one word)."
    )


def _p_yes(logprobs) -> float | None:
    """P(yes) at the first token that spells yes/no, from its top alternatives."""
    if not logprobs:
        return None
    for lp in logprobs:
        tok = (lp.get("token") if isinstance(lp, dict) else lp.token) or ""
        if tok.strip(' "').lower() in ("yes", "no", "y", "n", "ye"):
            tops = (lp.get("top_logprobs") if isinstance(lp, dict) else lp.top_logprobs) or []
            p = {"yes": 0.0, "no": 0.0}
            for t in tops:
                tt = ((t.get("token") if isinstance(t, dict) else t.token) or "").strip(' "').lower()
                lv = t.get("logprob") if isinstance(t, dict) else t.logprob
                for k in p:
                    if tt and k.startswith(tt):
                        p[k] += math.exp(lv)
            s = p["yes"] + p["no"]
            return p["yes"] / s if s > 0 else None
    return None


class OllamaVerifier(Verifier):
    has_embeddings = False

    def __init__(self, model: str, host: str = "http://localhost:11434", threads: int = 0,
                 num_predict: int = 48, timeout_s: float = 180.0) -> None:
        if not model:
            raise ValueError("ollama spec needs a model: ollama:<model>, e.g. ollama:qwen3-vl:4b")
        self.model, self.host, self.threads, self.num_predict = model, host, threads, num_predict
        self.timeout_s = timeout_s
        self.name = f"ollama/{model}"
        self.boxed = True
        self.answers: list[dict] = []
        self._use_logprobs, self._use_think_off = True, True
        self._notes: set[str] = set()

    def load(self) -> None:
        import ollama
        # A timeout per call, so a stalled request fails instead of waiting for ever.
        self._client = ollama.Client(host=self.host, timeout=self.timeout_s)
        # Load the model now so the first timed call does not include it.
        self._client.generate(model=self.model, prompt="", keep_alive="30m")

    def _chat(self, kw: dict):
        """chat() with logprobs and think=False when the client and model allow them.
        What works is learned on the first call and kept."""
        while True:
            extra = {}
            if self._use_logprobs:
                extra.update(logprobs=True, top_logprobs=5)
            if self._use_think_off:
                extra["think"] = False
            try:
                return self._client.chat(**kw, **extra)
            except TypeError as e:              # Python client older than 0.6.1: no logprobs argument
                if "logprobs" in str(e) and self._use_logprobs:
                    self._use_logprobs = False
                    self._notes.add("The ollama Python package is too old for logprobs "
                                    "(pip install -U ollama); p_yes equals the yes/no answer.")
                    continue
                raise
            except Exception as e:
                msg = str(e).lower()
                if "timed out" in msg or type(e).__name__ in ("ReadTimeout", "TimeoutException"):
                    raise TimeoutError(f"{self.model}: no answer within {self.timeout_s:.0f} s "
                                       "(see ollama_check.py)") from e
                if "think" in msg and self._use_think_off:        # model without a thinking switch
                    self._use_think_off = False
                    continue
                if "logprob" in msg and self._use_logprobs:       # server without logprobs
                    self._use_logprobs = False
                    self._notes.add("This Ollama server returns no logprobs (needs 0.12.11+).")
                    continue
                raise

    def _ask(self, crop: np.ndarray, q: dict) -> dict:
        import json
        ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        opts = {"temperature": 0, "num_predict": self.num_predict}
        if self.threads:
            opts["num_thread"] = self.threads
        r = self._chat(dict(model=self.model, format=SCHEMA, keep_alive="30m", options=opts,
                            messages=[{"role": "user", "content": build_question(q, self.boxed),
                                       "images": [base64.b64encode(jpg.tobytes()).decode()]}]))
        msg = r["message"]
        raw = msg.get("content") or ""
        try:
            ans = json.loads(raw)
        except ValueError:
            why = "thinking used up the token limit" if (msg.get("thinking") and not raw.strip()) else "not JSON"
            self._notes.add(f"Some answers were not usable ({why}); counted as 'no'.")
            ans = {"answer": "no", "object": "", "colour": "", "error": why}
        yes = 1.0 if str(ans.get("answer", "")).lower().startswith("y") else 0.0
        lps = r.get("logprobs") if isinstance(r, dict) else getattr(r, "logprobs", None)
        if lps is None:
            try:
                lps = r["logprobs"]
            except Exception:
                lps = None
        p = _p_yes(lps)
        return {"yes": yes, "p_yes": yes if p is None else p, "object": ans.get("object", ""),
                "colour": ans.get("colour", ""), "has_logprobs": p is not None,
                "prompt_tokens": _get(r, "prompt_eval_count"),
                "crop_px": [int(crop.shape[1]), int(crop.shape[0])],
                # Ollama's own timings, seconds: model load, prompt (image) processing, answer
                "load_s": _sec(_get(r, "load_duration")),
                "prompt_s": _sec(_get(r, "prompt_eval_duration")),
                "answer_s": _sec(_get(r, "eval_duration")),
                "error": ans.get("error")}

    def run(self, crops, cands, queries, batch: int = 1) -> RunOutput:
        n = len(crops)
        yes = np.zeros(n, np.float32); p = np.zeros(n, np.float32)
        self.answers = []
        t0 = time.perf_counter()
        for i, (crop, c) in enumerate(zip(crops, cands)):
            a = self._ask(crop, queries.get(c.query_id, {}))
            yes[i], p[i] = a["yes"], a["p_yes"]
            self.answers.append({"id": c.id, **a})
            _progress(self.model, i + 1, n, t0)
        notes = sorted(self._notes)
        if not any(a["has_logprobs"] for a in self.answers) and not notes:
            notes.append("Ollama returned no logprobs: p_yes equals the yes/no answer.")
        return RunOutput(scores={"p_yes": p, "yes": yes},
                         model_ms=(time.perf_counter() - t0) * 1e3, notes=notes)

    def time_single(self, crops, cands, queries) -> list[float]:
        out = []
        for crop, c in zip(crops, cands):
            t0 = time.perf_counter()
            self._last = self._ask(crop, queries.get(c.query_id, {}))
            out.append((time.perf_counter() - t0) * 1e3)
            a = self._last
            print(f"  [{self.model}] latency sample {len(out)}/{len(crops)}: {out[-1] / 1e3:.1f} s "
                  f"(load {a.get('load_s')}, image+prompt {a.get('prompt_s')}, answer {a.get('answer_s')} s; "
                  f"crop {a.get('crop_px')}, {a.get('prompt_tokens')} prompt tokens)", flush=True)
        return out


def _get(r, key):
    try:
        return r.get(key) if hasattr(r, "get") else getattr(r, key, None)
    except Exception:
        return None


def _sec(ns) -> float | None:
    return round(ns / 1e9, 2) if ns else None


def _progress(model: str, done: int, n: int, t0: float) -> None:
    el = time.perf_counter() - t0
    if done == 1 or done % 10 == 0 or done == n or el / done > 10:   # every crop when slow
        print(f"  [{model}] {done}/{n} crops, {el / done:.1f} s per crop, "
              f"about {el / done * (n - done) / 60:.0f} min left", flush=True)
