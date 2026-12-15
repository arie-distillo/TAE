# Mission-intent test for small local LLMs

Scores how well a local model turns an operator's mission request into the
detector's parameters. 30 requests in `cases.yaml`: 22 English and 3 Hebrew
object-detection requests, 4 English and 1 Hebrew anomaly requests.

Two schemas:

- `full`: TAE's current `_FlatIntent` (22 fields) and `_SYSTEM_PROMPT`, imported from `src/ai/intent.py`
- `slim`: a 6-field proposal for the OmDet pipeline (`SlimIntent` in `eval_intent.py`)

The model output is constrained to the schema (structured outputs).

## Run with Ollama

    pip install ollama
    ollama pull qwen3.5:2b
    python tools/intent_eval/eval_intent.py --schema slim --ollama qwen3.5:2b --no-think

`--no-think` turns thinking off for hybrid models such as Qwen3.5. Other models tested:
`gemma3:4b`, `qwen3.5:4b`, `llama3.2:3b`.

## Run with llama.cpp from a GGUF file

    pip install llama-cpp-python
    python tools/intent_eval/eval_intent.py --schema slim --gguf models/Qwen3.5-2B-Q4_K_M.gguf --no-think

## Checks per request

- `intent`: the right intent
- `classes`: every required object is among `object_classes` (see `need` in `cases.yaml`)
- `canon`: an acceptable `canonical_label`
- `attr`: the colour or size qualifier was captured
- `clean`: usable as is: no empty strings, no colours, sizes or filler words as classes, English only
- anomaly requests: a non-empty `scene_context` or `anomaly_hint`

Each run writes a `.jsonl` file with every output. Re-score saved runs without calling a model:

    python tools/intent_eval/eval_intent.py --rescore intent_slim_*.jsonl
