"""
tools/intent_eval/eval_intent.py — score mission-intent extraction by small local LLMs.

Two schemas are tested:
  full  TAE's current _FlatIntent and _SYSTEM_PROMPT (imported from src/ai/intent.py)
  slim  a reduced schema for the OmDet pipeline (SlimIntent below)

The output is constrained to the JSON schema (structured outputs), which is what
pydantic-ai's NativeOutput does (TAE's IntentClassifier
currently uses pydantic-ai's default, a tool call). Two ways to run the model:

  Ollama (pip install ollama; the server must be running and the model pulled):
    python tools/intent_eval/eval_intent.py --schema slim --ollama qwen3.5:2b --no-think
    python tools/intent_eval/eval_intent.py --schema full --ollama gemma3:4b

  llama.cpp in-process (pip install llama-cpp-python), from a GGUF file:
    python tools/intent_eval/eval_intent.py --schema slim --gguf models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf

Writes a JSON lines file per run (--out) and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))


# ── slim schema (proposal) ────────────────────────────────────────────────────

class SlimIntent(BaseModel):
    intent: Literal["object_detection", "anomaly_detection"]
    object_classes: list[str] = Field(default_factory=list)
    canonical_label: str = ""
    attributes: list[str] = Field(default_factory=list)
    scene_context: str = ""
    anomaly_hint: str = ""


SLIM_PROMPT = """\
You turn a drone operator's mission request into JSON for an aerial object detector.
The request may be in any language; always answer in English.

intent:
  "object_detection"  - the operator names things to find, locate or count.
  "anomaly_detection" - the operator describes a normal scene and asks for anything
                        unusual, out of place or that doesn't belong.

For object_detection:
  object_classes  - 1 to 6 short, concrete, singular nouns the detector can see from above.
                    Expand group words: "animals" -> cow, horse, sheep, goat, dog;
                    "vehicles" -> car, truck, van, bus, motorcycle; "people" -> person.
                    Do not put colours or sizes here.
  canonical_label - one singular noun covering all classes, e.g. vehicle, animal, person.
  attributes      - qualifiers the operator gave: colour, size, state
                    (e.g. "red", "large", "camouflaged", "parked"). Empty if none.

For anomaly_detection:
  scene_context   - what the normal scene is (e.g. "olive grove").
  anomaly_hint    - what counts as unusual, if the operator said; else "anything out of place".
  Leave object_classes empty.

Examples:
"Where is the red truck?" -> {"intent":"object_detection","object_classes":["truck"],"canonical_label":"truck","attributes":["red"],"scene_context":"","anomaly_hint":""}
"Find all animals" -> {"intent":"object_detection","object_classes":["cow","horse","sheep","goat","dog"],"canonical_label":"animal","attributes":[],"scene_context":"","anomaly_hint":""}
"What doesn't belong in this forest?" -> {"intent":"anomaly_detection","object_classes":[],"canonical_label":"","attributes":[],"scene_context":"forest","anomaly_hint":"anything out of place"}
"""


def schemas(name: str):
    if name == "slim":
        return SlimIntent, SLIM_PROMPT, 256
    from ai.intent import _FlatIntent, _SYSTEM_PROMPT   # noqa: E402
    return _FlatIntent, _SYSTEM_PROMPT, 1024


# ── model backends ────────────────────────────────────────────────────────────

class OllamaBackend:
    """Ollama's native API: format=<JSON schema> constrains the output; think=False for
    hybrid thinking models (Qwen3.5) when --no-think is given."""
    def __init__(self, model: str, host: str, no_think: bool):
        import ollama
        self.client, self.model, self.no_think = ollama.Client(host=host), model, no_think

    def chat(self, system: str, user: str, schema: dict, max_tokens: int) -> str:
        kw = {"think": False} if self.no_think else {}
        r = self.client.chat(
            model=self.model, format=schema, keep_alive="30m",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            options={"temperature": 0, "num_predict": max_tokens}, **kw,
        )
        return r["message"]["content"]


class LlamaCppBackend:
    def __init__(self, gguf: str, threads: int, no_think: bool):
        from llama_cpp import Llama
        self.llm = Llama(model_path=gguf, n_ctx=4096, n_threads=threads or None, verbose=False)
        self.no_think = no_think

    def chat(self, system: str, user: str, schema: dict, max_tokens: int) -> str:
        if self.no_think:                      # Qwen3 / Qwen3.5 hybrid models
            user = user + " /no_think"
        r = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object", "schema": schema},
            temperature=0, max_tokens=max_tokens,
        )
        return r["choices"][0]["message"]["content"]


# ── scoring ───────────────────────────────────────────────────────────────────

def _has(words, texts) -> bool:
    texts = [t.lower() for t in texts]
    return any(w.lower() in t for w in words for t in texts)


_QUALIFIERS = {"red", "white", "black", "blue", "green", "yellow", "orange", "grey", "gray", "brown",
               "large", "small", "big", "tiny", "camouflaged", "parked", "moving"}
_FILLER = {"the", "a", "an", "near", "of", "on", "in", "at", "to", "with"}


def _clean(out: dict, schema: str) -> bool:
    """Output a detector can use as is: no empty strings, no qualifiers or filler words
    as classes, at most 8 classes, English only."""
    classes = out.get("object_classes") or []
    attrs = out.get("attributes") or []
    texts = classes + attrs + [out.get("canonical_label") or "", out.get("scene_context") or "",
                               out.get("anomaly_hint") or ""]
    if any(not t.strip() for t in classes + attrs):
        return False
    if any(w in _QUALIFIERS | _FILLER for c in classes for w in c.lower().split()):
        return False
    if any(a.lower().strip() in _FILLER for a in attrs):
        return False
    if len(classes) > 8 or any(not t.isascii() for t in texts):
        return False
    if out.get("intent") == "object_detection" and not (out.get("canonical_label") or "").strip():
        return False
    return True


def score(case: dict, out: dict, schema: str) -> dict:
    s = {"intent": out.get("intent") == case["intent"]}
    s["clean"] = _clean(out, schema)
    if case["intent"] == "anomaly_detection":
        s["fields"] = bool((out.get("scene_context") or "").strip() or (out.get("anomaly_hint") or "").strip())
    else:
        classes = out.get("object_classes") or []
        s["classes"] = all(_has(g, classes) for g in case.get("need", []))
        if "canon" in case:
            s["canon"] = _has(case["canon"], [out.get("canonical_label") or ""])
        if "attr" in case:
            attrs = (out.get("attributes") or []) if schema == "slim" else \
                [out.get("colour_hint") or "", out.get("size_qualifier") or ""]
            s["attr"] = _has(case["attr"], attrs)
    s["ok"] = all(s.values())
    return s


def summary(name: str, schema: str, rows: list[dict]) -> str:
    n = len(rows)
    ok = sum(r["score"].get("ok", False) for r in rows)
    intent_ok = sum(r["score"].get("intent", False) for r in rows)
    clean = sum(r["score"].get("clean", False) for r in rows)
    valid = sum(r["error"] is None for r in rows)
    secs = sorted(r["seconds"] for r in rows)
    return (f"{name} | schema {schema} | all checks {ok}/{n} | intent {intent_ok}/{n} | clean {clean}/{n} "
            f"| valid JSON {valid}/{n} | median {secs[n // 2]:.1f}s, max {secs[-1]:.1f}s per query")


def rescore(files: list[str], cases_path: str) -> None:
    cases = {c["q"]: c for c in yaml.safe_load(Path(cases_path).read_text(encoding="utf-8"))}
    for f in files:
        rows = [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
        schema = "full" if Path(f).name.startswith("full") else "slim"
        for r in rows:
            r["score"] = score(cases[r["q"]], r["output"], schema) if r["output"] else {"ok": False}
        print(summary(Path(f).stem, schema, rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", choices=["slim", "full"], default="slim")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ollama", metavar="MODEL", help="Ollama model name, e.g. qwen3.5:2b")
    g.add_argument("--gguf", metavar="FILE", help="GGUF file, run with llama-cpp-python")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama server")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-think", action="store_true", help="turn thinking off (Qwen3.5 and other hybrid models)")
    ap.add_argument("--cases", default=str(HERE / "cases.yaml"))
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rescore", metavar="JSONL", nargs="+", help="re-score saved runs, no model calls")
    if "--rescore" in sys.argv:
        a = ap.parse_args([x for x in sys.argv[1:] if x not in ("--ollama", "--gguf")] + ["--gguf", "-"])
        rescore(a.rescore, a.cases)
        return
    a = ap.parse_args()

    model_cls, prompt, max_tokens = schemas(a.schema)
    schema = model_cls.model_json_schema()
    be = OllamaBackend(a.ollama, a.host, a.no_think) if a.ollama else LlamaCppBackend(a.gguf, a.threads, a.no_think)
    name = a.ollama or Path(a.gguf).stem
    cases = yaml.safe_load(Path(a.cases).read_text(encoding="utf-8"))[: a.limit or None]
    out_f = open(a.out or f"intent_{a.schema}_{name.replace(':', '_').replace('/', '_')}.jsonl", "w", encoding="utf-8")

    rows = []
    for c in cases:
        t0 = time.perf_counter()
        try:
            raw = be.chat(prompt, c["q"], schema, max_tokens)
            err = None
        except Exception as e:                 # server error, timeout
            raw, err = "", f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        try:
            out = model_cls.model_validate_json(raw).model_dump()
        except (ValidationError, ValueError) as e:
            out, err = {}, err or f"invalid: {str(e)[:120]}"
        s = score(c, out, a.schema) if out else {"ok": False}
        row = {"q": c["q"], "lang": c.get("lang", "en"), "expected": c["intent"], "seconds": round(dt, 1),
               "score": s, "error": err, "output": out}
        rows.append(row)
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()
        flag = "ok " if s.get("ok") else "BAD"
        print(f"{flag} {dt:5.1f}s  {c['q'][:50]:50s}  {json.dumps({k: out.get(k) for k in ('intent', 'object_classes', 'canonical_label', 'attributes', 'colour_hint', 'size_qualifier') if k in out}, ensure_ascii=False)[:150]}"
              + (f"  [{err}]" if err else ""), flush=True)

    print("\n" + summary(name, a.schema, rows))


if __name__ == "__main__":
    main()
