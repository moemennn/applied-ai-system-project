"""
Tests for the RAG layer: retrieval, input validation, and guardrails.

The guardrail tests stub out the Gemini client, so the whole suite runs
offline and costs nothing. Retrieval tests do load the local embedding model
(cached after the first run).
"""

import json

import pytest

from src import config, llm
from src.rag import QueryError, validate_query
from src.retrieval import Retriever


# --- Input validation ---------------------------------------------------


def test_validate_query_rejects_empty():
    for bad in ["", "   ", None]:
        with pytest.raises(QueryError):
            validate_query(bad)


def test_validate_query_rejects_overlong_input():
    with pytest.raises(QueryError):
        validate_query("a" * (config.MAX_QUERY_CHARS + 1))


def test_validate_query_collapses_whitespace():
    assert validate_query("  I feel\n\n  sad  ") == "I feel sad"


# --- Retrieval ----------------------------------------------------------


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_retriever_loads_expanded_catalog(retriever):
    assert len(retriever.songs) >= 100
    assert len(retriever.genres()) >= 15
    assert len(retriever.moods()) >= 15


def test_retrieval_returns_requested_number_of_candidates(retriever):
    candidates = retriever.retrieve("something calm for studying", profile={})
    assert len(candidates) == config.N_CANDIDATES
    assert len({c["id"] for c in candidates}) == len(candidates), "duplicate candidates"


def test_retrieval_is_ranked_by_blended_score(retriever):
    candidates = retriever.retrieve("upbeat party music", profile={})
    scores = [c["retrieval"]["blended"] for c in candidates]
    assert scores == sorted(scores, reverse=True)


def test_semantic_retrieval_finds_songs_with_no_shared_keyword(retriever):
    """
    The core claim of this project: retrieval works on meaning, not words.

    "I just got dumped" shares no vocabulary with any mood label in the
    catalog, so a keyword search would find nothing. Semantic search should
    still surface sad/melancholy/lonely songs.
    """
    candidates = retriever.retrieve("I just got dumped and I want to wallow", profile={})
    sad_moods = {"sad", "melancholy", "lonely", "bittersweet", "yearning", "brooding"}
    matched = [c for c in candidates if c["mood"] in sad_moods]
    assert matched, "expected downbeat songs, got {}".format(
        [(c["title"], c["mood"]) for c in candidates]
    )


def test_numeric_profile_shifts_retrieval(retriever):
    """The Module 3 scorer must actually influence the blend, not just ride along."""
    query = "music for right now"
    calm = retriever.retrieve(query, profile={"target_energy": 0.05})
    loud = retriever.retrieve(query, profile={"target_energy": 0.98})

    calm_avg = sum(c["energy"] for c in calm) / len(calm)
    loud_avg = sum(c["energy"] for c in loud) / len(loud)
    assert loud_avg > calm_avg + 0.2


def test_empty_profile_falls_back_to_semantic_only(retriever):
    """
    Regression: Module 3's "Ghost User".

    With no usable profile every song used to tie at 0.0 and the "ranking"
    was just CSV order. Now the semantic signal carries it.
    """
    candidates = retriever.retrieve("dreamy ambient textures", profile={})
    assert [c["id"] for c in candidates] != list(range(1, config.N_CANDIDATES + 1))
    assert candidates[0]["retrieval"]["numeric_norm"] == 0.0


# --- Generation guardrails (Gemini stubbed out) --------------------------


class FakeFinishReason:
    """Mimics google.genai's enum, which exposes `.name`."""

    def __init__(self, name):
        self.name = name


class FakeCandidate:
    def __init__(self, finish_reason="STOP"):
        self.finish_reason = FakeFinishReason(finish_reason)


class FakeResponse:
    """Matches the shape src/llm.py reads: .text, .candidates, .usage_metadata."""

    def __init__(self, payload, finish_reason="STOP"):
        self.text = json.dumps(payload) if payload is not None else ""
        self.candidates = [FakeCandidate(finish_reason)]
        self.usage_metadata = None


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def stub_llm(monkeypatch, payloads, finish_reason="STOP"):
    """Replace the Gemini client with canned responses. Keeps tests offline."""
    responses = [FakeResponse(p, finish_reason) for p in payloads]
    client = FakeClient(responses)
    monkeypatch.setattr(llm, "_client", lambda: client)
    return client


CANDIDATES = [
    {
        "id": 7,
        "title": "A",
        "artist": "X",
        "genre": "jazz",
        "mood": "relaxed",
        "energy": 0.37,
        "tempo_bpm": 90,
        "valence": 0.71,
        "danceability": 0.54,
        "acousticness": 0.89,
        "blurb": "calm",
    },
    {
        "id": 9,
        "title": "B",
        "artist": "Y",
        "genre": "lofi",
        "mood": "focused",
        "energy": 0.40,
        "tempo_bpm": 80,
        "valence": 0.59,
        "danceability": 0.60,
        "acousticness": 0.78,
        "blurb": "steady",
    },
]


def test_generation_accepts_valid_picks(monkeypatch):
    stub_llm(
        monkeypatch,
        [{"opening": "Here you go.", "picks": [{"song_id": "7", "why": "calm"}]}],
    )
    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert [p["song_id"] for p in result["picks"]] == [7]
    assert isinstance(result["picks"][0]["song_id"], int), "ids must be cast to int"


def test_integer_song_ids_are_also_accepted(monkeypatch):
    """The schema asks for strings, but never break on a well-formed integer."""
    stub_llm(monkeypatch, [{"opening": "x", "picks": [{"song_id": 7, "why": "calm"}]}])
    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert [p["song_id"] for p in result["picks"]] == [7]


def test_hallucinated_song_id_is_rejected_and_repaired(monkeypatch):
    """
    The guardrail that makes the RAG claim true.

    Song 999 is not in the retrieved shortlist. It must never reach the user,
    and the pipeline must recover rather than crash.
    """
    client = stub_llm(
        monkeypatch,
        [
            {"opening": "x", "picks": [{"song_id": "999", "why": "invented"}]},
            {"opening": "x", "picks": [{"song_id": "9", "why": "real"}]},
        ],
    )
    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)

    assert client.models.calls == 2, "should have retried with a repair prompt"
    assert [p["song_id"] for p in result["picks"]] == [9]


def test_non_numeric_song_id_is_rejected(monkeypatch):
    """A title instead of an id must not slip through the int cast."""
    stub_llm(
        monkeypatch,
        [
            {"opening": "x", "picks": [{"song_id": "Bohemian Rhapsody", "why": "no"}]},
            {"opening": "x", "picks": [{"song_id": "7", "why": "real"}]},
        ],
    )
    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert [p["song_id"] for p in result["picks"]] == [7]


def test_duplicate_picks_are_collapsed(monkeypatch):
    stub_llm(
        monkeypatch,
        [
            {
                "opening": "x",
                "picks": [
                    {"song_id": "7", "why": "first"},
                    {"song_id": "7", "why": "again"},
                    {"song_id": "9", "why": "other"},
                ],
            }
        ],
    )
    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert [p["song_id"] for p in result["picks"]] == [7, 9]


def test_too_many_picks_are_truncated_to_top_k(monkeypatch):
    stub_llm(
        monkeypatch,
        [
            {
                "opening": "x",
                "picks": [
                    {"song_id": "7", "why": "a"},
                    {"song_id": "9", "why": "b"},
                ],
            }
        ],
    )
    result = llm.generate_picks("q", {}, CANDIDATES, top_k=1)
    assert len(result["picks"]) == 1


def test_unrecoverable_hallucination_raises_for_fallback(monkeypatch):
    """
    If every attempt is invalid, generate_picks raises so the orchestrator can
    degrade to retrieval-only rather than showing a fabricated song.
    """
    stub_llm(
        monkeypatch,
        [
            {"opening": "x", "picks": [{"song_id": "999", "why": "nope"}]},
            {"opening": "x", "picks": [{"song_id": "998", "why": "also nope"}]},
        ],
    )
    with pytest.raises(RuntimeError):
        llm.generate_picks("q", {}, CANDIDATES, top_k=5)


def test_blocked_response_becomes_a_clear_error(monkeypatch):
    """A safety block must not be parsed as an empty recommendation."""
    stub_llm(
        monkeypatch,
        [{"opening": "", "picks": []}],
        finish_reason="SAFETY",
    )
    with pytest.raises(RuntimeError, match="declined"):
        llm.generate_picks("q", {}, CANDIDATES, top_k=5)


def test_truncated_response_becomes_a_clear_error(monkeypatch):
    stub_llm(
        monkeypatch,
        [{"opening": "", "picks": []}],
        finish_reason="MAX_TOKENS",
    )
    with pytest.raises(RuntimeError, match="truncated"):
        llm.generate_picks("q", {}, CANDIDATES, top_k=5)


def test_empty_body_becomes_a_clear_error(monkeypatch):
    stub_llm(monkeypatch, [None])
    with pytest.raises(RuntimeError, match="empty body"):
        llm.generate_picks("q", {}, CANDIDATES, top_k=5)


def test_out_of_range_energy_is_clamped(monkeypatch):
    """Module 3's "Impossible Energy" profile, now handled at the parse step."""
    stub_llm(
        monkeypatch,
        [
            {
                "expanded_description": "loud",
                "favorite_genre": "rock",
                "favorite_mood": "intense",
                "target_energy": 2.0,
                "likes_acoustic": False,
            }
        ],
    )
    profile, _ = llm.parse_query("as loud as possible", ["rock"], ["intense"])
    assert profile["target_energy"] == 1.0


def test_missing_energy_signal_becomes_none(monkeypatch):
    stub_llm(
        monkeypatch,
        [
            {
                "expanded_description": "something jazzy",
                "favorite_genre": "jazz",
                "favorite_mood": "",
                "target_energy": -1,
                "likes_acoustic": False,
            }
        ],
    )
    profile, _ = llm.parse_query("some jazz", ["jazz"], ["relaxed"])
    assert profile["target_energy"] is None
    assert profile["favorite_mood"] is None
    assert profile["favorite_genre"] == "jazz"


# --- Transient error handling -------------------------------------------


class FlakyModels:
    """Fails with the given errors, then succeeds."""

    def __init__(self, errors, final):
        self.errors = list(errors)
        self.final = final
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return self.final


def test_transient_503_is_retried(monkeypatch):
    """A momentary overload must not silently downgrade the user."""
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)  # don't slow the suite
    models = FlakyModels(
        ["503 UNAVAILABLE: model is overloaded"],
        FakeResponse({"opening": "x", "picks": [{"song_id": "7", "why": "ok"}]}),
    )
    monkeypatch.setattr(llm, "_client", lambda: type("C", (), {"models": models})())

    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert models.calls == 2, "should have retried after the 503"
    assert [p["song_id"] for p in result["picks"]] == [7]


def test_rate_limit_is_retried(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    models = FlakyModels(
        ["429 RESOURCE_EXHAUSTED: quota"],
        FakeResponse({"opening": "x", "picks": [{"song_id": "9", "why": "ok"}]}),
    )
    monkeypatch.setattr(llm, "_client", lambda: type("C", (), {"models": models})())

    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert models.calls == 2
    assert [p["song_id"] for p in result["picks"]] == [9]


def test_permanent_error_is_not_retried(monkeypatch):
    """A 404 will never clear, so retrying only wastes the user's time."""
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    models = FlakyModels(
        ["404 NOT_FOUND: model is no longer available"] * 5,
        FakeResponse({"opening": "x", "picks": []}),
    )
    monkeypatch.setattr(llm, "_client", lambda: type("C", (), {"models": models})())

    with pytest.raises(RuntimeError, match="404"):
        llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert models.calls == 1, "404 must not be retried"


def test_rejected_thinking_budget_falls_back_to_model_default(monkeypatch):
    """
    Models disagree on thinking budgets (3.6-flash rejects 0, 3.5-flash
    accepts it). Swapping MODEL should not require editing llm.py.
    """
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    models = FlakyModels(
        ["400 INVALID_ARGUMENT: Request contains an invalid argument."],
        FakeResponse({"opening": "x", "picks": [{"song_id": "7", "why": "ok"}]}),
    )
    monkeypatch.setattr(llm, "_client", lambda: type("C", (), {"models": models})())

    result = llm.generate_picks("q", {}, CANDIDATES, top_k=5)
    assert models.calls == 2, "should have retried without the thinking config"
    assert [p["song_id"] for p in result["picks"]] == [7]


def test_label_outside_catalog_vocabulary_is_dropped(monkeypatch):
    """
    A genre the catalog does not contain can never match, and would silently
    drag every score to zero. Drop it rather than pass it to the scorer.
    """
    stub_llm(
        monkeypatch,
        [
            {
                "expanded_description": "polka time",
                "favorite_genre": "polka",  # not in the supplied vocabulary
                "favorite_mood": "relaxed",
                "target_energy": 0.5,
                "likes_acoustic": False,
            }
        ],
    )
    profile, _ = llm.parse_query("some polka", ["jazz"], ["relaxed"])
    assert profile["favorite_genre"] is None
    assert profile["favorite_mood"] == "relaxed"
