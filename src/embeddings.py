"""
Semantic embeddings for the song catalog.

The whole catalog is embedded once and cached to disk. The cache key includes
a hash of the catalog contents, so editing songs.csv automatically invalidates
it — you never have to remember to clear the cache by hand.
"""

import hashlib
import logging
import os
from typing import Dict, List

import numpy as np

from src import config

log = logging.getLogger(__name__)

_model = None  # lazily loaded; importing this module must stay cheap


def get_model():
    """Load the sentence-transformer once and reuse it."""
    global _model
    if _model is None:
        # Quiet the Hugging Face hub's rate-limit notice and the weight-loading
        # progress bar. Neither is actionable here and both bury our own output.
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

        # Imported here rather than at module scope: loading torch takes
        # several seconds, and the CLI should not pay that cost just to
        # print a help message.
        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model %s", config.EMBEDDING_MODEL)
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def song_document(song: Dict) -> str:
    """
    Turn a song row into the text that gets embedded.

    This is the "document" in retrieval-augmented generation. Including the
    blurb is what lets a query like "I just got dumped" find a song tagged
    `melancholy` — there is no shared keyword, only shared meaning.
    """
    parts = [
        "{title} by {artist}.".format(**song),
        "Genre: {}. Mood: {}.".format(song["genre"], song["mood"]),
        song.get("blurb", ""),
    ]
    return " ".join(p for p in parts if p).strip()


def _catalog_fingerprint(songs: List[Dict]) -> str:
    """Stable hash of the catalog text, used as the cache key."""
    joined = "\n".join(song_document(s) for s in songs)
    payload = config.EMBEDDING_MODEL + "\n" + joined
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def embed_catalog(songs: List[Dict]) -> np.ndarray:
    """
    Return an (n_songs, dim) matrix of L2-normalized song vectors.

    Normalizing here means cosine similarity later is just a dot product.
    """
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(
        config.CACHE_DIR, "catalog-{}.npy".format(_catalog_fingerprint(songs))
    )

    if os.path.exists(cache_path):
        try:
            vectors = np.load(cache_path)
            if vectors.shape[0] == len(songs):
                log.info("Loaded %d cached song vectors", len(songs))
                return vectors
            log.warning("Cache row count mismatch; re-embedding")
        except Exception as exc:  # corrupt or truncated cache file
            log.warning("Could not read embedding cache (%s); re-embedding", exc)

    log.info("Embedding %d songs (first run takes a few seconds)", len(songs))
    vectors = get_model().encode(
        [song_document(s) for s in songs],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    try:
        np.save(cache_path, vectors)
    except OSError as exc:  # read-only filesystem, disk full, etc.
        log.warning("Could not write embedding cache: %s", exc)

    return vectors


def embed_query(texts: List[str]) -> np.ndarray:
    """
    Embed one or more query strings and average them into a single vector.

    We pass both the user's raw words and the model's expanded description of
    what they seem to want. Averaging keeps the user's own phrasing anchored
    in the search while letting the expansion fill in vocabulary the catalog
    actually uses.
    """
    usable = [t.strip() for t in texts if t and t.strip()]
    if not usable:
        raise ValueError("embed_query needs at least one non-empty string")

    vectors = get_model().encode(
        usable, normalize_embeddings=True, show_progress_bar=False
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    averaged = vectors.mean(axis=0)

    norm = np.linalg.norm(averaged)
    if norm > 0:
        averaged = averaged / norm
    return averaged.astype(np.float32)
