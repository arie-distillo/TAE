"""
ai/intent.py — TAE query intent classification + structured parameter extraction
================================================================================
Single LLM call produces a fully-structured query descriptor that every
downstream stage (YOLO, SAM, VLM) consumes directly — no stage re-interprets
free text.

Intent taxonomy (v2)
--------------------
  object_detection  — find ALL instances of a specified object class across
                      every tile; always followed by object tracking
  anomaly_detection — find what is out of place relative to a described normal scene

`object_search` and `moving_object` are retired.
Tracking is unconditional — not a separate intent.

Usage
-----
    from ai.intent import IntentClassifier, ObjectDetectionParams, AnomalyDetectionParams

    clf    = IntentClassifier(api_key="sk-or-...", model_name="...")
    result = clf.classify("find all animals in the field")

    match result.params.intent:
        case "object_detection":  handle_object_detection(result.params)
        case "anomaly_detection": handle_anomaly(result.params)
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from openai import AsyncOpenAI

logger = logging.getLogger("IntentClassifier")

import config
settings = config.Settings()


# ---------------------------------------------------------------------------
# Shape priors — altitude-normalised
# ---------------------------------------------------------------------------

class ShapePriors(BaseModel):
    """
    Expected visual appearance of the target from directly above (nadir view),
    expressed at a reference altitude of 100 m AGL.

    Area bounds are scaled by (actual_alt / 100)² at runtime.
    Fill ratio and aspect ratio are scale-invariant (dimensionless ratios).

    Typical values
    --------------
    Object          min_area  max_area  fill        aspect (h/w)
    Person          150       800       0.30–0.55   1.5–5.0
    Cow / horse     600       5000      0.40–0.70   0.4–3.0
    Small stone     30        300       0.65–0.92   0.6–1.4
    Car / truck     1500      10000     0.70–0.90   1.2–3.5
    Building        5000      200000   0.80–0.97   0.4–4.0
    Tree canopy     2000      40000    0.60–0.88   0.7–1.3
    """
    min_area_px:   int   = Field(200,   description="Minimum expected footprint in px² at 100 m AGL")
    max_area_px:   int   = Field(50000, description="Maximum expected footprint in px² at 100 m AGL")
    min_fill:      float = Field(0.25,  description="Min mask-area / bbox-area ratio (compactness)")
    max_fill:      float = Field(0.97,  description="Max mask-area / bbox-area ratio")
    min_aspect:    float = Field(0.2,   description="Min height/width ratio")
    max_aspect:    float = Field(6.0,   description="Max height/width ratio")
    expected_count: str  = Field("unknown", description="'one' | 'few' | 'many' | 'unknown'")


def scale_shape_priors(priors: ShapePriors, actual_alt_m: float) -> ShapePriors:
    """Scale area bounds for the actual flight altitude. Ratios are unchanged."""
    if actual_alt_m <= 0:
        return priors
    scale = (100.0 / actual_alt_m) ** 2
    return ShapePriors(
        min_area_px    = max(30,  int(priors.min_area_px * scale)),
        max_area_px    = max(200, int(priors.max_area_px * scale)),
        min_fill       = priors.min_fill,
        max_fill       = priors.max_fill,
        min_aspect     = priors.min_aspect,
        max_aspect     = priors.max_aspect,
        expected_count = priors.expected_count,
    )


# ---------------------------------------------------------------------------
# Intent parameter models
# ---------------------------------------------------------------------------

class ObjectDetectionParams(BaseModel):
    """
    Operator wants to find and track ALL instances of a specified object class.

    Downstream pipeline
    -------------------
    YOLO-World (all tiles, parallel)
      → Cross-tile NMS
        → SAM box-prompted refinement + shape filter
          → VLM verification on masked crop
            → Geo-location via tile footprint
              → Tracking across frames
    """
    intent: Literal["object_detection"] = "object_detection"

    # ── YOLO-World ────────────────────────────────────────────────────────────
    # Specific visually-grounded class names derived from the user query.
    # Limited to ≤8 terms to avoid diluting YOLO-World's text embeddings.
    # "find all animals" → ["cow", "horse", "sheep", "goat", "dog", "deer", "bird"]
    # "find red vehicle" → ["car", "truck", "van", "pickup"]
    # "find people"      → ["person", "human", "pedestrian"]
    object_classes: list[str] = Field(
        description=(
            "Specific, visually grounded YOLO-World class names derived from the query. "
            "Use concrete visual categories, not abstract collective nouns. "
            "Maximum 8 terms."
        )
    )
    canonical_label: str = Field(
        description=(
            "Single generic noun encompassing all object_classes — used for cross-frame tracking. "
            "Must group all object_classes under one term so detections of the same physical object "
            "are linked regardless of which specific subtype the detector assigns. "
            "Examples: 'vehicles'→'vehicle', 'cow,horse,sheep'→'animal', 'person'→'person'."
        )
    )

    # ── CLIP (semantic search, used for map queries and large-scale pre-filtering) ──
    clip_query: str = Field(
        default="",
        description=(
            "Semantic search string for CLIP tile retrieval. "
            "May be broader or more descriptive than object_classes. "
            "Aerial context prefix will be added automatically."
        )
    )

    # ── VLM ───────────────────────────────────────────────────────────────────
    vlm_verification_criteria: str = Field(
        default="",
        description=(
            "What the VLM should confirm to accept a detection. "
            "Example: 'confirm this is a living animal, not a shadow, rock, or vegetation pattern'."
        )
    )
    vlm_reporting_fields: list[str] = Field(
        default_factory=lambda: ["description"],
        description=(
            "Structured fields the VLM should populate for each confirmed detection. "
            "Examples: ['species', 'count', 'behaviour', 'health'], "
            "['vehicle_type', 'colour', 'orientation'], ['size_estimate', 'material']."
        )
    )

    # ── SAM / shape filtering ─────────────────────────────────────────────────
    shape_priors: ShapePriors = Field(default_factory=ShapePriors)

    # ── Confidence calibration ────────────────────────────────────────────────
    # "easy"   → YOLO confidence 0.15  (large, distinctive objects)
    # "medium" → YOLO confidence 0.07  (medium objects, some camouflage)
    # "hard"   → YOLO confidence 0.03  (small / highly camouflaged)
    expected_difficulty: Literal["easy", "medium", "hard"] = Field(
        default="medium",
        description=(
            "Detection difficulty given object size, camouflage, and nadir view. "
            "Drives YOLO confidence threshold and tile coverage strategy."
        )
    )

    # ── Query modifiers ───────────────────────────────────────────────────────
    requires_counting: bool = Field(
        default=False,
        description="True when the user asked for a count ('how many', 'count all').",
    )
    spatial_relation: str | None = Field(
        default=None,
        description="Geographic constraint if specified, e.g. 'near the fence', 'inside the building'.",
    )
    colour_hint: str | None = Field(
        default=None,
        description="Colour qualifier if specified, e.g. 'red', 'white'. Used as VLM filter.",
    )
    size_qualifier: str | None = Field(
        default=None,
        description="Size qualifier if specified, e.g. 'large', 'small'. Modifies area thresholds.",
    )
    # Slim intent: qualifiers ("red", "large", "parked") decided per track by the VLM,
    # never put in the detector prompt (an attribute in the prompt does not filter).
    attributes: list[str] = Field(default_factory=list)

    @property
    def object_confidence(self) -> float:
        return settings.DETECTION_CONFIDENCE[self.expected_difficulty]


class AnomalyDetectionParams(BaseModel):
    """
    Operator describes a NORMAL scene and asks what is out of place.

    Downstream pipeline (unchanged from v1)
    ----------------------------------------
    CLIP scene retrieval → SAM auto-segment → CLIP segment scoring → VLM verify
    """
    intent: Literal["anomaly_detection"] = "anomaly_detection"

    scene_context: str = Field(
        description=(
            "The expected/normal scene — what should be there. "
            "Examples: 'open grass field', 'wheat crop', 'empty tarmac', 'forest canopy'."
        )
    )
    anomaly_hint: str = Field(
        description=(
            "What makes something anomalous — colour, texture, shape, or foreign category. "
            "Examples: 'non-vegetation objects', 'discoloured patches', 'vehicles on footpath'."
        )
    )
    clip_query: str = Field(
        default="",
        description="CLIP semantic search string for scene baseline retrieval."
    )
    vlm_verification_criteria: str = Field(
        default="",
        description="What the VLM should confirm to accept an anomaly."
    )
    vlm_reporting_fields: list[str] = Field(
        default_factory=lambda: ["anomaly_type", "estimated_size", "severity"],
        description="Structured fields the VLM should return per confirmed anomaly.",
    )
    expected_difficulty: Literal["easy", "medium", "hard"] = "medium"


# Public type alias
IntentParams = Annotated[
    Union[ObjectDetectionParams, AnomalyDetectionParams],
    Field(discriminator="intent"),
]


class ClassifiedQuery(BaseModel):
    """Structured output of the intent classification agent."""
    params:     IntentParams
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning:  str


# ---------------------------------------------------------------------------
# Flat schema used inside the LLM agent (avoids discriminated-union issues)
# ---------------------------------------------------------------------------

class _FlatIntent(BaseModel):
    """
    Flat representation returned by the LLM agent.
    Reconstructed into ClassifiedQuery with proper discriminated params after.
    """
    # Common
    intent:             Literal["object_detection", "anomaly_detection"]
    confidence:         float = Field(ge=0.0, le=1.0)
    reasoning:          str

    # object_detection fields
    object_classes:               list[str] = Field(default_factory=list)
    canonical_label:            str       = ""
    clip_query:                 str       = ""
    vlm_verification_criteria:  str       = ""
    vlm_reporting_fields:       list[str] = Field(default_factory=list)
    expected_difficulty:        str       = "medium"  # "easy"|"medium"|"hard"
    requires_counting:          bool      = False
    spatial_relation:           str | None = None
    colour_hint:                str | None = None
    size_qualifier:             str | None = None

    # shape_priors fields (flattened)
    sp_min_area_px:    int   = 500
    sp_max_area_px:    int   = 50000
    sp_min_fill:       float = 0.30
    sp_max_fill:       float = 0.95
    sp_min_aspect:     float = 0.3
    sp_max_aspect:     float = 5.0
    sp_expected_count: str   = "unknown"

    # anomaly_detection fields
    scene_context: str = ""
    anomaly_hint:  str = ""


# ---------------------------------------------------------------------------
# Slim schema (default): six fields, small enough for a 2B local model
# ---------------------------------------------------------------------------

class SlimIntent(BaseModel):
    """What the OmDet pipeline needs from a mission request (tools/intent_eval:
    Qwen3.5-2B 29/30 correct with this schema; the 22-field _FlatIntent is 5-7x
    slower on a local model and less reliable)."""
    intent:          Literal["object_detection", "anomaly_detection"]
    object_classes:  list[str] = Field(default_factory=list)
    canonical_label: str       = ""
    attributes:      list[str] = Field(default_factory=list)
    scene_context:   str       = ""
    anomaly_hint:    str       = ""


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


def _clean_classes(classes: list[str]) -> list[str]:
    """Detector-ready class names: lower case, spaces not underscores, no duplicates."""
    out: list[str] = []
    for c in classes or []:
        c = " ".join(str(c).replace("_", " ").split()).strip().lower()
        if c and c not in out:
            out.append(c)
    return out[:8]


_COLOURS = {"red", "white", "black", "blue", "green", "yellow", "orange", "grey", "gray",
            "brown", "silver", "purple", "pink", "beige", "tan"}
_SIZES   = {"large", "small", "big", "tiny", "huge"}


def slim_to_classified(slim: SlimIntent, user_query: str) -> ClassifiedQuery:
    """SlimIntent -> the parameter objects the rest of TAE reads (unused legacy
    fields get defaults; VLM criteria are derived from classes and attributes)."""
    if slim.intent == "object_detection":
        classes = _clean_classes(slim.object_classes) or _clean_classes([slim.canonical_label]) \
            or [user_query.strip().lower()[:40]]
        attrs   = [a.strip().lower() for a in slim.attributes if a and a.strip()]
        canon   = (slim.canonical_label or classes[0]).strip().lower()
        target  = " ".join(attrs + [", ".join(classes)])
        params = ObjectDetectionParams(
            object_classes            = classes,
            canonical_label           = canon,
            attributes                = attrs,
            clip_query                = target,
            vlm_verification_criteria = f"Confirm the object is a {target}, not a shadow, rock or vegetation.",
            vlm_reporting_fields      = ["description", "colour"],
            colour_hint               = next((a for a in attrs if a in _COLOURS), None),
            size_qualifier            = next((a for a in attrs if a in _SIZES), None),
        )
        reasoning = f"slim intent: classes={classes} attributes={attrs}"
    else:
        scene = slim.scene_context or "unknown scene"
        hint  = slim.anomaly_hint or "anything out of place"
        params = AnomalyDetectionParams(
            scene_context             = scene,
            anomaly_hint              = hint,
            clip_query                = scene,
            vlm_verification_criteria = f"Confirm this is out of place in a {scene}: {hint}.",
        )
        reasoning = f"slim intent: anomaly in {scene!r} ({hint})"
    return ClassifiedQuery(params=params, confidence=0.9, reasoning=reasoning)


# ---------------------------------------------------------------------------
# LLM agent system prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a tactical UAV query intent classifier and parameter extractor for TAE
(Tactical Awareness Engine). Operators query aerial drone imagery in natural language.

STEP 1 — Classify into EXACTLY ONE intent:

object_detection
  Find ALL instances of a specific object, animal, person, or structure.
  Cues: specific nouns, "find", "locate", "show me", "where is", "count", "all".
  Examples:
    "Find all animals" → object_detection
    "Where is the red truck?" → object_detection
    "Count the people near the fence" → object_detection
    "Find large rocks" → object_detection

anomaly_detection
  The operator describes a NORMAL scene and asks what is OUT OF PLACE.
  Cues: scene description + "unusual", "doesn't belong", "anomaly", "foreign",
        "out of place", "discoloured", "unexpected".
  Examples:
    "Find anything unusual on this crop field" → anomaly_detection
    "What doesn't belong in this forest?" → anomaly_detection
    "Detect anomalies on the runway" → anomaly_detection

STEP 2 — For object_detection, extract ALL fields:

object_classes
  Specific, visually-grounded class names for YOLO-World.
  NEVER use collective nouns like "animals" or "vehicles".
  Expand them to specific species/types the model can detect.
  "animals" → ["cow", "horse", "sheep", "goat", "dog", "deer", "bird"]
  "vehicles" → ["car", "truck", "van", "bus", "motorcycle"]
  "people" → ["person"]
  "livestock" → ["cow", "horse", "sheep", "goat", "pig"]
  Maximum 8 specific terms.

canonical_label
  A single generic noun that covers ALL object_classes — used for cross-frame tracking.
  All detections in a query share this label so the tracker links them regardless
  of which specific subtype the detector assigns to any given frame.
  "find vehicles" → object_classes=["car","truck","van","suv",...], canonical_label="vehicle"
  "find livestock" → object_classes=["cow","horse","sheep","goat"], canonical_label="animal"
  "find people"    → object_classes=["person"],                     canonical_label="person"
  "find buildings" → object_classes=["house","building","shed"],    canonical_label="building"
  Use the singular form. Never use a object_classes value directly unless it is already the generic term.

clip_query
  Broader semantic description for CLIP retrieval. Can be more descriptive.

vlm_verification_criteria
  One sentence telling the VLM what to CONFIRM about the detection.
  Example: "Confirm this is a living quadruped animal, not a shadow, rock, or tree stump."

vlm_reporting_fields
  List of structured fields the VLM should report per detection.
  For animals: ["species", "count", "behaviour", "approximate_size"]
  For vehicles: ["vehicle_type", "colour", "orientation", "moving_or_parked"]
  For people: ["count", "activity", "approximate_position"]
  For structures: ["structure_type", "dimensions_estimate", "condition"]

expected_difficulty
  "easy"   — large (>1m²), high-contrast, visually distinctive objects (buildings, large vehicles)
  "medium" — medium-sized objects with some natural camouflage (cows in grass, parked cars)
  "hard"   — small (<0.5m²) or highly camouflaged objects (people, stones, prone animals)

Shape priors (at 100 m AGL reference altitude):
  sp_min_area_px / sp_max_area_px — footprint in pixels
    Person:   150–800
    Animal (cow/horse): 600–5000
    Stone:    30–500
    Car/truck: 1500–10000
    Building: 5000–200000
  sp_min_fill / sp_max_fill — mask area / bbox area (compactness)
    Compact (stone, building): 0.65–0.95
    Animal: 0.40–0.75
    Person: 0.30–0.60
  sp_min_aspect / sp_max_aspect — height/width ratio
    Elongated (person walking): 1.5–5.0
    Roughly square (stone, crouching animal): 0.5–2.0
    Wide (lying animal, vehicle): 0.3–1.5

STEP 3 — For anomaly_detection, extract:
  scene_context — expected/normal scene description
  anomaly_hint  — what makes something anomalous
  clip_query    — for CLIP scene retrieval

ALWAYS populate clip_query and vlm_verification_criteria regardless of intent.

OUTPUT: Return the flat JSON schema exactly, no markdown, no extra keys.
"""


# ---------------------------------------------------------------------------
# Keyword fallback classifier
# ---------------------------------------------------------------------------

def _classify_keywords(user_query: str) -> ClassifiedQuery:
    q = user_query.lower()

    _KW_ANOMALY = frozenset({
        "unusual", "anomaly", "anomalies", "out of place", "doesn't belong",
        "foreign", "discoloured", "discolored", "shouldn't be there",
        "not supposed to", "unexpected",
    })

    if any(k in q for k in _KW_ANOMALY):
        params = AnomalyDetectionParams(
            scene_context             = "unknown scene",
            anomaly_hint              = user_query,
            clip_query                = user_query,
            vlm_verification_criteria = f"Confirm this is genuinely anomalous: {user_query}",
        )
        return ClassifiedQuery(
            params     = params,
            confidence = 0.55,
            reasoning  = "Anomaly keywords detected in query.",
        )

    # Default: object_detection.  Strip request words and split qualifiers off, so
    # "find all red cars" gives class "car" + attribute "red", not the whole sentence.
    _STOP = {"find", "all", "the", "locate", "show", "me", "where", "is", "are", "count",
             "any", "every", "detect", "search", "for", "of", "in", "on", "near", "a", "an",
             "please", "how", "many", "there", "look", "identify", "and", "or", "with", "at"}
    words  = [w.strip(".,;:!?\"'") for w in q.split()]
    attrs  = [w for w in words if w in _COLOURS | _SIZES]
    nouns  = [w for w in words if w and w not in _STOP and w not in _COLOURS | _SIZES]
    nouns  = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in nouns]
    phrase = " ".join(nouns) or user_query
    params = ObjectDetectionParams(
        object_classes              = [phrase],
        attributes                  = attrs,
        canonical_label           = phrase,   # keyword fallback: the phrase IS the canonical label
        clip_query                = user_query,
        vlm_verification_criteria = f"Confirm the target matches: {user_query}",
        vlm_reporting_fields      = ["description", "count", "location_in_frame"],
        expected_difficulty       = "medium",
        shape_priors              = ShapePriors(
            min_area_px    = 200,
            max_area_px    = 50000,
            min_fill       = 0.25,
            max_fill       = 0.97,
            min_aspect     = 0.2,
            max_aspect     = 6.0,
            expected_count = "unknown",
        ),
    )
    return ClassifiedQuery(
        params     = params,
        confidence = 0.5,
        reasoning  = "No anomaly keywords found; defaulting to object_detection.",
    )


def _ollama_load_options() -> dict:
    """Ollama load options from settings: num_thread (INTENT_OLLAMA_THREADS) and
    use_mmap (INTENT_OLLAMA_USE_MMAP); unset ones are left to Ollama.  Sent with the
    warm-up and every request alike: Ollama reloads the model when they change."""
    opts: dict = {}
    n = int(getattr(settings, "INTENT_OLLAMA_THREADS", 0) or 0)
    if n > 0:
        opts["num_thread"] = n
    mm = getattr(settings, "INTENT_OLLAMA_USE_MMAP", None)
    if mm is not None:
        opts["use_mmap"] = bool(mm)
    return opts


# ---------------------------------------------------------------------------
# IntentClassifier
# ---------------------------------------------------------------------------

class IntentClassifier:
    """
    Mission request -> ClassifiedQuery.  Never raises.

    provider "ollama"      local text LLM (INTENT_OLLAMA_MODEL), slim schema, JSON
                           constrained by the schema; thinking off for hybrid models
    provider "openrouter"  pydantic-ai agent on INTENT_MODEL, slim or full schema

    Fallback chain: the provider, then OpenRouter (if a key is set and the provider
    was Ollama), then keywords.  Results are cached per request text, so a mission
    definition is classified once (at mission setup) and reused by every frame.
    """

    _CACHE_MAX = 64
    _FALLBACK_TTL_S = 300.0      # a keyword-fallback result is reused this long before the LLM is retried

    def __init__(self, api_key: str | None, model_name: str | None = None,
                 provider: str | None = None, schema: str | None = None,
                 ollama_model: str | None = None, host: str | None = None,
                 timeout_s: float | None = None) -> None:
        self.provider     = (provider or getattr(settings, "INTENT_PROVIDER", "ollama")).lower()
        self.schema       = (schema or getattr(settings, "INTENT_SCHEMA", "slim")).lower()
        self.ollama_model = ollama_model or getattr(settings, "INTENT_OLLAMA_MODEL", "qwen3.5:2b")
        self.host         = host or getattr(settings, "OLLAMA_HOST", "http://localhost:11434")
        self.timeout_s    = float(timeout_s or getattr(settings, "INTENT_TIMEOUT_S", 90.0))
        self._agent: Agent | None = None
        self._cache: dict[str, ClassifiedQuery] = {}
        self._fallback: dict[str, tuple[float, ClassifiedQuery]] = {}
        self._lock = __import__("threading").Lock()
        self._think_ok = True

        if not api_key:
            if self.provider != "ollama":
                logger.warning("IntentClassifier: no API key — keyword fallback only.")
            return
        try:
            _model = OpenAIChatModel(
                model_name or "anthropic/claude-haiku-4-5",
                provider=OpenAIProvider(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=api_key,
                ),
            )
            if self.schema == "full":
                self._agent = Agent(_model, output_type=_FlatIntent, system_prompt=_SYSTEM_PROMPT)
            else:
                self._agent = Agent(_model, output_type=SlimIntent, system_prompt=SLIM_PROMPT)
            logger.info(f"IntentClassifier OpenRouter agent ready | model={model_name or 'default'} "
                        f"| schema={self.schema}")
        except Exception as exc:
            logger.warning(f"IntentClassifier OpenRouter init failed ({exc}).")

    # ── public ────────────────────────────────────────────────────────────────
    def classify(self, user_query: str) -> ClassifiedQuery:
        import time as _time
        key = " ".join(user_query.split()).lower()
        with self._lock:
            hit = self._cache.get(key)
            fb  = self._fallback.get(key)
        if hit is not None:
            return hit
        if fb is not None and _time.monotonic() < fb[0]:
            return fb[1]                          # LLM recently unavailable: no retry per frame
        result = self._classify_uncached(user_query)
        if result.confidence <= 0.55:            # keyword fallback: retry the LLM after a while
            with self._lock:
                self._fallback[key] = (_time.monotonic() + self._FALLBACK_TTL_S, result)
            return result
        with self._lock:
            self._fallback.pop(key, None)
            if len(self._cache) >= self._CACHE_MAX:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = result
        return result

    def known(self, user_query: str) -> bool:
        """True when classify() would answer at once (LLM result or a recent fallback)."""
        key = " ".join(user_query.split()).lower()
        with self._lock:
            return key in self._cache or key in self._fallback

    def warm(self) -> None:
        """Load the local model into Ollama now (an empty request), so the first
        mission request does not pay the load (15-55 s on the i5)."""
        if self.provider != "ollama":
            return
        import ollama
        ollama.Client(host=self.host, timeout=self.timeout_s).generate(
            model=self.ollama_model, prompt="", keep_alive=getattr(settings, "INTENT_KEEP_ALIVE", "10m"),
            options=_ollama_load_options())

    def cached(self, user_query: str) -> ClassifiedQuery | None:
        with self._lock:
            return self._cache.get(" ".join(user_query.split()).lower())

    # ── providers ─────────────────────────────────────────────────────────────
    def _classify_uncached(self, user_query: str) -> ClassifiedQuery:
        import time as _time
        t0 = _time.perf_counter()
        if self.provider == "ollama":
            try:
                result = self._classify_ollama(user_query)
                logger.info(f"Intent (ollama {self.ollama_model}, {_time.perf_counter() - t0:.1f} s): "
                            f"{result.params.intent} | {result.reasoning}")
                return result
            except Exception as exc:
                logger.warning(f"Intent via Ollama failed ({exc}); "
                               + ("trying OpenRouter." if self._agent else "keyword fallback."))
        if self._agent is not None:
            try:
                result = self._classify_agent(user_query)
                logger.info(f"Intent (LLM): {result.params.intent} "
                            f"conf={result.confidence:.2f} | {result.reasoning}")
                return result
            except Exception as exc:
                logger.warning(f"Intent agent failed ({exc}); keyword fallback.")
        return self._keyword_fallback(user_query)

    def _classify_ollama(self, user_query: str) -> ClassifiedQuery:
        import ollama
        client = ollama.Client(host=self.host, timeout=self.timeout_s)
        kw = {"think": False} if self._think_ok else {}
        args = dict(
            model=self.ollama_model, format=SlimIntent.model_json_schema(),
            keep_alive=getattr(settings, "INTENT_KEEP_ALIVE", "10m"),
            messages=[{"role": "system", "content": SLIM_PROMPT},
                      {"role": "user", "content": user_query}],
            options={"temperature": 0, "num_predict": 256, **_ollama_load_options()},
        )
        try:
            r = client.chat(**args, **kw)
        except TypeError:                 # ollama-python without the think argument
            self._think_ok = False
            r = client.chat(**args)
        content = r["message"]["content"]
        slim = SlimIntent.model_validate_json(content)
        return slim_to_classified(slim, user_query)

    def _classify_agent(self, user_query: str) -> ClassifiedQuery:
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        async def _run():
            r = await self._agent.run(user_query)
            return r.output

        with ThreadPoolExecutor(max_workers=1) as pool:
            out = pool.submit(asyncio.run, _run()).result(timeout=self.timeout_s)
        if isinstance(out, SlimIntent):
            return slim_to_classified(out, user_query)
        return self._reconstruct(out)

    def _reconstruct(self, flat: _FlatIntent) -> ClassifiedQuery:
        """Reconstruct a ClassifiedQuery from the flat LLM output."""
        if flat.intent == "object_detection":
            diff = flat.expected_difficulty
            if diff not in ("easy", "medium", "hard"):
                diff = "medium"

            params = ObjectDetectionParams(
                object_classes              = flat.object_classes or [flat.clip_query],
                canonical_label           = flat.canonical_label or (flat.object_classes[0] if flat.object_classes else "object"),
                clip_query                = flat.clip_query,
                vlm_verification_criteria = flat.vlm_verification_criteria,
                vlm_reporting_fields      = flat.vlm_reporting_fields or ["description"],
                expected_difficulty       = diff,  # type: ignore[arg-type]
                requires_counting         = flat.requires_counting,
                spatial_relation          = flat.spatial_relation,
                colour_hint               = flat.colour_hint,
                size_qualifier            = flat.size_qualifier,
                shape_priors              = ShapePriors(
                    min_area_px    = flat.sp_min_area_px,
                    max_area_px    = flat.sp_max_area_px,
                    min_fill       = flat.sp_min_fill,
                    max_fill       = flat.sp_max_fill,
                    min_aspect     = flat.sp_min_aspect,
                    max_aspect     = flat.sp_max_aspect,
                    expected_count = flat.sp_expected_count,
                ),
            )
        else:
            params = AnomalyDetectionParams(
                scene_context             = flat.scene_context or "unknown",
                anomaly_hint              = flat.anomaly_hint or "",
                clip_query                = flat.clip_query,
                vlm_verification_criteria = flat.vlm_verification_criteria,
                expected_difficulty       = flat.expected_difficulty  # type: ignore[arg-type]
                                           if flat.expected_difficulty in ("easy","medium","hard")
                                           else "medium",
            )

        return ClassifiedQuery(
            params     = params,
            confidence = flat.confidence,
            reasoning  = flat.reasoning,
        )

    def _keyword_fallback(self, user_query: str) -> ClassifiedQuery:
        result = _classify_keywords(user_query)
        logger.info(
            f"Intent (keyword): {result.params.intent} "
            f"conf={result.confidence:.2f} | {result.reasoning}"
        )
        return result
