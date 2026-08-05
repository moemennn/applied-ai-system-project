"""
The generation half of the RAG pipeline, backed by Google Gemini.

Two calls, each doing one job:

  1. parse_query    — free text in, a structured taste profile out. This is
                      what makes the Module 3 numeric scorer usable from a
                      sentence like "I just got dumped".
  2. generate_picks — retrieved candidates in, a ranked selection with
                      grounded explanations out.

The second call only ever sees the retrieved candidates. It cannot reach the
rest of the catalog, and the response schema pins song_id to an enum of the
retrieved ids, so a hallucinated song is rejected before it reaches the user.
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from src import config

log = logging.getLogger(__name__)

# Sentinels. JSON Schema here cannot express numeric ranges, and nullable
# fields add handling noise, so "no signal" is encoded as an empty string /
# -1 and validated in Python instead.
NO_LABEL = ""
NO_ENERGY = -1.0

# Finish reasons that mean the model declined or was blocked rather than
# answering. Anything here should surface as a clear error, not as bad JSON.
BLOCKED_FINISH_REASONS = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "RECITATION",
    "IMAGE_SAFETY",
}


def _load_dotenv() -> None:
    """
    Read KEY=value pairs from a .env file in the project root.

    Keeps the API key out of the shell profile and out of git (.env is
    gitignored). Existing environment variables always win.
    """
    path = os.path.join(config.PROJECT_ROOT, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError as exc:
        log.warning("Could not read .env: %s", exc)


def api_key() -> Optional[str]:
    """GEMINI_API_KEY is preferred; GOOGLE_API_KEY is accepted as an alias."""
    _load_dotenv()
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def is_available() -> bool:
    """True when a Gemini call could actually be made."""
    if api_key() is None:
        return False
    try:
        from google import genai  # noqa: F401
    except ImportError:
        return False
    return True


_cached_client = None
_cached_key = None


def _client():
    """
    Return a Gemini client, reusing one per API key.

    Caching is not just an optimization. `models.list()` returns a lazy pager
    that keeps using its client while you iterate it; building a throwaway
    client inline (`_client().models.list()`) lets it be garbage-collected
    mid-iteration and fails with "the client has been closed".
    """
    global _cached_client, _cached_key

    key = api_key()
    if _cached_client is None or key != _cached_key:
        from google import genai

        _cached_client = genai.Client(api_key=key)
        _cached_key = key
    return _cached_client


def _call(
    system_instruction: str,
    prompt: str,
    schema: Dict[str, Any],
    max_tokens: int,
    thinking_budget: int,
) -> Any:
    """
    One structured-output request. Returns the raw SDK response.

    Models disagree about thinking budgets: gemini-3.5-flash accepts
    thinking_budget=0, while gemini-3.6-flash and gemini-flash-latest reject
    it with a 400. Rather than hardcode that matrix, we try the requested
    budget and retry once without any thinking config if the model refuses,
    so swapping MODEL in config.py does not require editing this file.
    """
    from google.genai import types

    client = _client()

    def request(thinking):
        return client.models.generate_content(
            model=config.MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_json_schema=schema,
                max_output_tokens=max_tokens,
                thinking_config=thinking,
            ),
        )

    thinking = types.ThinkingConfig(thinking_budget=thinking_budget)

    for attempt in range(config.API_MAX_RETRIES):
        try:
            return request(thinking)
        except Exception as exc:
            message = str(exc)

            # The model refuses this thinking budget: drop it and retry once
            # with the model's own default, rather than failing outright.
            if thinking is not None and (
                "INVALID_ARGUMENT" in message or "400" in message
            ):
                log.info(
                    "%s rejected thinking_budget=%s; retrying with model default",
                    config.MODEL,
                    thinking_budget,
                )
                thinking = None
                continue

            # Transient server-side conditions: back off and try again.
            if _is_transient(message) and attempt < config.API_MAX_RETRIES - 1:
                delay = config.API_RETRY_BASE_DELAY * (2 ** attempt)
                log.warning(
                    "Transient API error (attempt %d/%d), retrying in %.0fs: %s",
                    attempt + 1,
                    config.API_MAX_RETRIES,
                    delay,
                    message[:120],
                )
                time.sleep(delay)
                continue

            raise

    raise RuntimeError("Exhausted retries calling {}".format(config.MODEL))


def _is_transient(message: str) -> bool:
    """
    Is this error worth retrying?

    503 means the model is temporarily overloaded and 429 means a rate limit
    was hit — both usually clear on their own. A 400 or 404 will not, so
    retrying those just wastes the user's time.
    """
    return any(
        marker in message
        for marker in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "overloaded")
    )


def _check_finish(response, stage: str) -> None:
    """Turn blocked or truncated responses into clear errors, not bad JSON."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates during {}".format(stage))

    reason = getattr(candidates[0], "finish_reason", None)
    name = getattr(reason, "name", str(reason) if reason else "")

    if name in BLOCKED_FINISH_REASONS:
        raise RuntimeError(
            "Gemini declined this request during {} (reason: {})".format(stage, name)
        )
    if name == "MAX_TOKENS":
        raise RuntimeError(
            "Response truncated during {} — raise the token budget in "
            "config.py".format(stage)
        )


def _payload(response, stage: str) -> Dict[str, Any]:
    """Extract and parse the JSON body of a structured-output response."""
    _check_finish(response, stage)
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty body during {}".format(stage))
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Gemini returned invalid JSON during {}: {}".format(stage, exc)
        )


# ---------------------------------------------------------------------------
# Step 1: understand the query
# ---------------------------------------------------------------------------

PARSE_SYSTEM = """You translate a person's description of how they feel into a \
structured music taste profile.

You are given the exact genre and mood vocabularies used by a music catalog. \
Only ever answer with labels from those lists — a label outside them cannot be \
matched and is worse than no label at all.

Rules:
- favorite_genre / favorite_mood: pick the single closest label from the \
supplied list, or "" if the person gave no real signal about it. Infer the \
mood from feeling rather than from literal words: someone who says they were \
just dumped and want to sit in it is asking for something sad or melancholy, \
even though they never used either word.
- target_energy: 0.0 is near-silence, 1.0 is maximum intensity. Use -1 only if \
there is genuinely no clue about intensity.
- likes_acoustic: true only if they signal wanting acoustic, unplugged, \
organic, or stripped-back music.
- expanded_description: one vivid sentence describing the ideal song for this \
person, written in the same style as a catalog blurb. This is used for \
semantic search, so favour concrete musical and emotional words over \
restating the request.

Reply with JSON only."""


def _parse_schema(genres: List[str], moods: List[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "expanded_description": {"type": "string"},
            # Enums make an unmatched label structurally impossible.
            "favorite_genre": {"type": "string", "enum": genres + [NO_LABEL]},
            "favorite_mood": {"type": "string", "enum": moods + [NO_LABEL]},
            "target_energy": {"type": "number"},
            "likes_acoustic": {"type": "boolean"},
        },
        "required": [
            "expanded_description",
            "favorite_genre",
            "favorite_mood",
            "target_energy",
            "likes_acoustic",
        ],
    }


def parse_query(
    query: str, genres: List[str], moods: List[str], logger=None
) -> Tuple[Dict[str, Any], str]:
    """
    Return (profile, expanded_description).

    `profile` uses the same keys the Module 3 scorer already understands, so
    it drops straight into score_song without a translation layer.
    """
    prompt = (
        "Catalog genres: {}\n\nCatalog moods: {}\n\n"
        "The person says:\n{}".format(", ".join(genres), ", ".join(moods), query)
    )

    response = _call(
        system_instruction=PARSE_SYSTEM,
        prompt=prompt,
        schema=_parse_schema(genres, moods),
        max_tokens=config.PARSE_MAX_TOKENS,
        thinking_budget=config.PARSE_THINKING_BUDGET,
    )
    if logger:
        logger.add_usage("parse", getattr(response, "usage_metadata", None))

    data = _payload(response, "query parsing")

    # Guardrail: the schema cannot express numeric ranges, so clamp here.
    # This is Module 3's "Impossible Energy" profile, handled properly.
    energy = data.get("target_energy", NO_ENERGY)
    if not isinstance(energy, (int, float)):
        energy = NO_ENERGY
    energy = float(energy)
    if energy == NO_ENERGY or energy < 0:
        energy_value = None
    elif energy > 1.0:
        if logger:
            logger.guardrail("energy_out_of_range", {"received": energy})
        energy_value = 1.0
    else:
        energy_value = energy

    # Guardrail: enums should prevent this, but a label outside the catalog
    # would silently score zero forever, so verify rather than trust.
    genre = data.get("favorite_genre") or None
    if genre and genre not in genres:
        if logger:
            logger.guardrail("unknown_genre", {"received": genre})
        genre = None

    mood = data.get("favorite_mood") or None
    if mood and mood not in moods:
        if logger:
            logger.guardrail("unknown_mood", {"received": mood})
        mood = None

    profile = {
        "favorite_genre": genre,
        "favorite_mood": mood,
        "target_energy": energy_value,
        "likes_acoustic": bool(data.get("likes_acoustic", False)),
    }
    return profile, str(data.get("expanded_description", "")).strip()


# ---------------------------------------------------------------------------
# Step 2: generate grounded recommendations
# ---------------------------------------------------------------------------

GENERATE_SYSTEM = """You are a thoughtful music recommender.

You will be given what a person said about how they feel, and a shortlist of \
candidate songs retrieved from a catalog. Choose the best songs for them from \
that shortlist and explain each choice.

Hard rules:
- Recommend ONLY songs from the supplied shortlist. You have no access to any \
other music, and naming a song that is not on the shortlist is a failure.
- Ground every explanation in that song's actual listed attributes — its \
genre, mood, energy, tempo, or blurb. Never invent lyrics, chart history, \
release dates, or facts about the artist.
- If the shortlist genuinely does not suit what they described, pick fewer \
songs and say so plainly in the opening rather than padding the list.

Style:
- `opening` is one or two warm, plain sentences reflecting back what they \
seem to want. Do not be saccharine and do not diagnose them.
- `why` is one sentence per song, concrete about the musical reason it fits.

Reply with JSON only."""


def _generate_schema(candidate_ids: List[int]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "opening": {"type": "string"},
            "picks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        # The core RAG guardrail, enforced by the schema:
                        # song_id can only be one of the retrieved ids.
                        #
                        # Ids are strings rather than integers because
                        # Gemini's structured output supports `enum` most
                        # reliably on string types. They are cast back to int
                        # during validation below.
                        "song_id": {
                            "type": "string",
                            "enum": [str(i) for i in candidate_ids],
                        },
                        "why": {"type": "string"},
                    },
                    "required": ["song_id", "why"],
                },
            },
        },
        "required": ["opening", "picks"],
    }


def _format_candidates(candidates: List[Dict]) -> str:
    lines = []
    for song in candidates:
        lines.append(
            "[id {id}] \"{title}\" by {artist}\n"
            "    genre={genre} mood={mood} energy={energy} tempo={tempo_bpm}bpm "
            "valence={valence} danceability={danceability} "
            "acousticness={acousticness}\n"
            "    {blurb}".format(**song)
        )
    return "\n".join(lines)


def _coerce_id(value: Any) -> Optional[int]:
    """Ids arrive as strings from the schema; anything else is invalid."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def generate_picks(
    query: str,
    profile: Dict[str, Any],
    candidates: List[Dict],
    top_k: int,
    logger=None,
) -> Dict[str, Any]:
    """
    Ask Gemini to choose and justify picks from the retrieved candidates.

    Returns {"opening": str, "picks": [{"song_id": int, "why": str}]} with
    every song_id guaranteed to be in `candidates`.
    """
    candidate_ids = [s["id"] for s in candidates]
    schema = _generate_schema(candidate_ids)
    allowed = set(candidate_ids)

    base_prompt = (
        "The person says:\n{query}\n\n"
        "Interpreted preferences: genre={genre}, mood={mood}, "
        "target energy={energy}, wants acoustic={acoustic}\n\n"
        "Candidate songs (choose at most {k}):\n{candidates}".format(
            query=query,
            genre=profile.get("favorite_genre") or "unspecified",
            mood=profile.get("favorite_mood") or "unspecified",
            energy=profile.get("target_energy")
            if profile.get("target_energy") is not None
            else "unspecified",
            acoustic=profile.get("likes_acoustic", False),
            k=top_k,
            candidates=_format_candidates(candidates),
        )
    )
    prompt = base_prompt

    for attempt in range(config.MAX_REPAIR_ATTEMPTS + 1):
        response = _call(
            system_instruction=GENERATE_SYSTEM,
            prompt=prompt,
            schema=schema,
            max_tokens=config.GENERATE_MAX_TOKENS,
            thinking_budget=config.GENERATE_THINKING_BUDGET,
        )
        if logger:
            logger.add_usage(
                "generate" if attempt == 0 else "generate_repair",
                getattr(response, "usage_metadata", None),
            )

        data = _payload(response, "generation")
        picks = data.get("picks") or []

        # Runtime validation. The schema enum should already prevent unknown
        # ids, but this is the layer that actually guarantees it — and it is
        # the only thing catching duplicates and over-long lists, which the
        # schema cannot express.
        clean: List[Dict[str, Any]] = []
        invalid: List[Any] = []
        seen = set()
        for pick in picks:
            song_id = _coerce_id(pick.get("song_id"))
            if song_id is None or song_id not in allowed:
                invalid.append(pick.get("song_id"))
                continue
            if song_id in seen:
                if logger:
                    logger.guardrail("duplicate_pick", {"song_id": song_id})
                continue
            seen.add(song_id)
            clean.append({"song_id": song_id, "why": str(pick.get("why", "")).strip()})

        if invalid:
            if logger:
                logger.guardrail("hallucinated_song_id", {"ids": invalid})
            if attempt < config.MAX_REPAIR_ATTEMPTS:
                # Gemini's generate_content is stateless here, so the repair
                # instruction is appended to the prompt rather than sent as a
                # follow-up turn.
                prompt = (
                    base_prompt
                    + "\n\nYour previous answer used these song ids, which are "
                    "not on the shortlist: {}. Answer again using only ids "
                    "from the shortlist above.".format(invalid)
                )
                continue

        if len(clean) > top_k:
            if logger:
                logger.guardrail(
                    "too_many_picks", {"received": len(clean), "kept": top_k}
                )
            clean = clean[:top_k]

        if not clean:
            if logger:
                logger.guardrail("no_valid_picks", {"attempt": attempt})
            if attempt < config.MAX_REPAIR_ATTEMPTS:
                continue
            raise RuntimeError("Model returned no usable picks")

        return {"opening": str(data.get("opening", "")).strip(), "picks": clean}

    raise RuntimeError("Generation failed after repair attempts")


def probe_model() -> Tuple[bool, str]:
    """
    Send one tiny real request to the configured model.

    The models-list endpoint is not trustworthy on its own: it happily lists
    `gemini-2.5-flash` for keys that get a 404 when actually calling it
    ("no longer available to new users"). The only honest check is a request.

    Returns (ok, message).
    """
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }
    try:
        response = _call(
            system_instruction="Reply with JSON only.",
            prompt='Return {"ok": true}',
            schema=schema,
            max_tokens=512,
            thinking_budget=0,
        )
        _check_finish(response, "probe")
        return True, (response.text or "").strip()
    except Exception as exc:
        return False, "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:300])


def list_models() -> List[str]:
    """
    Diagnostic helper: which Gemini models this key can actually use.

    Free-tier availability changes, so this is the honest way to check rather
    than trusting a hardcoded name. Used by `python -m src.main --check`.
    """
    client = _client()  # bind it: the pager below uses it lazily
    names = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            names.append(model.name.replace("models/", ""))
    return sorted(names)
