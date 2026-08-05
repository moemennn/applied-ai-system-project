"""
Hybrid retrieval: semantic similarity blended with the Module 3 scorer.

Neither signal is sufficient alone.

  * Semantic similarity understands "I want to disappear into something warm"
    but has no idea what energy 0.3 means.
  * The Module 3 numeric scorer understands energy, genre, mood, and
    acousticness precisely, but cannot read a sentence.

Blending them gives the language model a candidate set that is both
topically relevant and numerically appropriate.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from src import config
from src.embeddings import embed_catalog, embed_query
from src.recommender import load_songs, max_possible_score, score_song

log = logging.getLogger(__name__)


def _minmax(values: np.ndarray) -> np.ndarray:
    """
    Scale an array into 0..1.

    Cosine similarities across a catalog usually sit in a narrow band (say
    0.05 to 0.45). Min-max scaling per query spreads that band out so the
    semantic signal is actually comparable to the numeric one instead of
    being flattened by the blend.
    """
    if values.size == 0:
        return values
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-9:
        # Every song scored the same — carry no preference rather than
        # inventing one.
        return np.zeros_like(values)
    return (values - low) / (high - low)


class Retriever:
    """Loads the catalog once, then answers queries against it."""

    def __init__(self, csv_path: Optional[str] = None):
        self.csv_path = csv_path or config.SONGS_CSV
        self.songs: List[Dict] = load_songs(self.csv_path)
        if not self.songs:
            raise ValueError("Catalog at {} is empty".format(self.csv_path))
        self.vectors = embed_catalog(self.songs)
        self.by_id = {s["id"]: s for s in self.songs}
        log.info("Retriever ready with %d songs", len(self.songs))

    # -- vocabulary, so the language model can only emit labels we can match --

    def genres(self) -> List[str]:
        return sorted({s["genre"] for s in self.songs})

    def moods(self) -> List[str]:
        return sorted({s["mood"] for s in self.songs})

    # -- the actual retrieval step ------------------------------------------

    def retrieve(
        self,
        query_text: str,
        profile: Optional[Dict] = None,
        expanded_description: str = "",
        n: Optional[int] = None,
    ) -> List[Dict]:
        """
        Return the top-n candidate songs for this query.

        Each result is the song dict plus a `retrieval` sub-dict recording
        how it got there, so the CLI, the UI, and the run log can all explain
        the ranking rather than presenting it as magic.
        """
        n = n or config.N_CANDIDATES
        profile = profile or {}

        query_vec = embed_query([query_text, expanded_description])
        # Both sides are L2-normalized, so the dot product is cosine similarity.
        similarities = self.vectors @ query_vec
        semantic_norm = _minmax(similarities)

        ceiling = max_possible_score(profile)
        numeric_raw = np.zeros(len(self.songs), dtype=np.float32)
        numeric_reasons: List[List[str]] = []
        for i, song in enumerate(self.songs):
            raw, reasons = score_song(profile, song)
            numeric_raw[i] = raw
            numeric_reasons.append(reasons)

        if ceiling > 0:
            numeric_norm = numeric_raw / ceiling
        else:
            # The profile said nothing usable (an empty or unparseable query).
            # Fall back to pure semantic search rather than ranking every song
            # at a meaningless tie, which was the Module 3 "Ghost User" bug.
            numeric_norm = np.zeros_like(numeric_raw)
            log.info("Profile carries no numeric signal; using semantic only")

        blended = (
            config.WEIGHT_SEMANTIC * semantic_norm
            + config.WEIGHT_NUMERIC * numeric_norm
        )

        order = np.argsort(-blended)[:n]

        results = []
        for rank, idx in enumerate(order, start=1):
            song = dict(self.songs[idx])
            song["retrieval"] = {
                "rank": rank,
                "blended": round(float(blended[idx]), 4),
                "semantic_cosine": round(float(similarities[idx]), 4),
                "semantic_norm": round(float(semantic_norm[idx]), 4),
                "numeric_raw": round(float(numeric_raw[idx]), 4),
                "numeric_norm": round(float(numeric_norm[idx]), 4),
                "numeric_reasons": numeric_reasons[idx],
            }
            results.append(song)

        return results
