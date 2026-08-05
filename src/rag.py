"""
The RAG pipeline, end to end.

    free text
        -> parse into a structured profile        (Gemini, call 1)
        -> retrieve candidates                    (embeddings + Module 3 scorer)
        -> choose and explain from those only     (Gemini, call 2)
        -> validate, log, return

Every stage is wrapped so that a failure downgrades the answer instead of
crashing the app. If Gemini is unreachable or unconfigured, the pipeline
degrades to pure retrieval and says so.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from src import config, llm
from src.retrieval import Retriever
from src.runlog import RunLogger

log = logging.getLogger(__name__)


class QueryError(ValueError):
    """The user's input cannot be processed. Message is safe to display."""


# Modes a result can come back in, most to least capable.
MODE_FULL = "rag"  # both Gemini calls succeeded
MODE_RETRIEVAL_ONLY = "retrieval_only"  # no key, or Gemini failed


def validate_query(query: str) -> str:
    """
    Reject junk before spending a token on it.

    Cheap input guardrails: they stop the obvious failure cases (empty input,
    a pasted novel) at the door and keep them out of the API bill.
    """
    if query is None:
        raise QueryError("Please describe how you're feeling.")

    cleaned = re.sub(r"\s+", " ", str(query)).strip()

    if len(cleaned) < config.MIN_QUERY_CHARS:
        raise QueryError("Please describe how you're feeling in a few words.")
    if len(cleaned) > config.MAX_QUERY_CHARS:
        raise QueryError(
            "That's a bit long — please keep it under {} characters.".format(
                config.MAX_QUERY_CHARS
            )
        )
    return cleaned


class VibeMatchRAG:
    """Holds the loaded catalog and embeddings; call `recommend` per query."""

    def __init__(self, csv_path: Optional[str] = None):
        self.retriever = Retriever(csv_path)
        self.genres = self.retriever.genres()
        self.moods = self.retriever.moods()

    def recommend(self, query: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Answer one natural-language query.

        Returns a dict with: query, mode, profile, opening, results, notes,
        candidates, log. Never raises except QueryError on bad input.
        """
        top_k = top_k or config.TOP_K
        query = validate_query(query)

        logger = RunLogger(query)
        logger.set("model", config.MODEL)
        logger.set("catalog_size", len(self.retriever.songs))
        logger.set("weights", {
            "semantic": config.WEIGHT_SEMANTIC,
            "numeric": config.WEIGHT_NUMERIC,
        })

        notes: List[str] = []
        profile: Dict[str, Any] = {}
        expanded = ""
        mode = MODE_FULL

        # --- Stage 1: understand the query --------------------------------
        if not llm.is_available():
            mode = MODE_RETRIEVAL_ONLY
            notes.append(
                "No GEMINI_API_KEY found — running retrieval only, with no "
                "written explanations. See the README for setup."
            )
            logger.guardrail("no_api_key", quiet=True)
        else:
            try:
                profile, expanded = llm.parse_query(
                    query, self.genres, self.moods, logger=logger
                )
            except Exception as exc:
                logger.error("parse", exc)
                mode = MODE_RETRIEVAL_ONLY
                notes.append(
                    "Could not interpret the request with Gemini ({}); falling "
                    "back to semantic search alone.".format(type(exc).__name__)
                )

        logger.set("profile", profile)
        logger.set("expanded_description", expanded)

        # --- Stage 2: retrieve --------------------------------------------
        # This runs in every mode. It is what makes the fallback useful
        # rather than merely non-crashing.
        candidates = self.retriever.retrieve(
            query_text=query, profile=profile, expanded_description=expanded
        )
        logger.set("candidate_ids", [c["id"] for c in candidates])

        # --- Stage 3: generate --------------------------------------------
        opening = ""
        results: List[Dict[str, Any]] = []

        if mode == MODE_FULL:
            try:
                generated = llm.generate_picks(
                    query, profile, candidates, top_k, logger=logger
                )
                opening = generated["opening"]
                by_id = {c["id"]: c for c in candidates}
                for pick in generated["picks"]:
                    song = dict(by_id[pick["song_id"]])
                    song["why"] = pick["why"]
                    results.append(song)
            except Exception as exc:
                logger.error("generate", exc)
                mode = MODE_RETRIEVAL_ONLY
                notes.append(
                    "Gemini could not produce recommendations ({}); showing the "
                    "retrieved shortlist instead.".format(type(exc).__name__)
                )

        if mode == MODE_RETRIEVAL_ONLY:
            for song in candidates[:top_k]:
                song = dict(song)
                reasons = song["retrieval"]["numeric_reasons"]
                song["why"] = "Retrieved by similarity" + (
                    "; " + "; ".join(reasons) if reasons and reasons != ["no strong matches"] else ""
                )
                results.append(song)

        logger.set("mode", mode)
        logger.set("result_ids", [r["id"] for r in results])
        record = logger.close()

        return {
            "query": query,
            "mode": mode,
            "profile": profile,
            "expanded_description": expanded,
            "opening": opening,
            "results": results,
            "candidates": candidates,
            "notes": notes,
            "log": record,
        }
