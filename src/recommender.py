import csv
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

@dataclass
class Song:
    """
    Represents a song and its attributes.
    Required by tests/test_recommender.py

    `blurb` is a short natural-language description added for the RAG layer.
    It defaults to "" so Module 3 code that builds Songs positionally still
    works unchanged.
    """
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float
    blurb: str = ""

@dataclass
class UserProfile:
    """
    Represents a user's taste preferences.
    Required by tests/test_recommender.py
    """
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool

class Recommender:
    """
    OOP implementation of the recommendation logic.
    Required by tests/test_recommender.py
    """
    def __init__(self, songs: List[Song]):
        self.songs = songs

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        user_prefs = {
            "favorite_genre": user.favorite_genre,
            "favorite_mood": user.favorite_mood,
            "target_energy": user.target_energy,
            "likes_acoustic": user.likes_acoustic,
        }

        scored_songs = []
        for song in self.songs:
            song_dict = {
                "id": song.id,
                "title": song.title,
                "artist": song.artist,
                "genre": song.genre,
                "mood": song.mood,
                "energy": song.energy,
                "tempo_bpm": song.tempo_bpm,
                "valence": song.valence,
                "danceability": song.danceability,
                "acousticness": song.acousticness,
            }
            score, _ = score_song(user_prefs, song_dict)
            scored_songs.append((song, score))

        scored_songs.sort(key=lambda item: item[1], reverse=True)
        return [song for song, _ in scored_songs[:k]]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        user_prefs = {
            "favorite_genre": user.favorite_genre,
            "favorite_mood": user.favorite_mood,
            "target_energy": user.target_energy,
            "likes_acoustic": user.likes_acoustic,
        }
        song_dict = {
            "id": song.id,
            "title": song.title,
            "artist": song.artist,
            "genre": song.genre,
            "mood": song.mood,
            "energy": song.energy,
            "tempo_bpm": song.tempo_bpm,
            "valence": song.valence,
            "danceability": song.danceability,
            "acousticness": song.acousticness,
        }
        _, reasons = score_song(user_prefs, song_dict)
        return "; ".join(reasons)

def load_songs(csv_path: str) -> List[Dict]:
    """
    Loads songs from a CSV file.
    Required by src/main.py
    """
    songs: List[Dict] = []

    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            parsed_row = {
                "id": int(row["id"]),
                "title": row["title"],
                "artist": row["artist"],
                "genre": row["genre"],
                "mood": row["mood"],
                "energy": float(row["energy"]),
                "tempo_bpm": int(row["tempo_bpm"]),
                "valence": float(row["valence"]),
                "danceability": float(row["danceability"]),
                "acousticness": float(row["acousticness"]),
                # Optional: only present in the expanded RAG catalog.
                "blurb": (row.get("blurb") or "").strip(),
            }
            songs.append(parsed_row)

    return songs


def _norm(value) -> Optional[str]:
    """
    Normalize a genre/mood label for comparison.

    Module 3 finding: matching used exact string equality, so the profile
    "Pop" never matched the catalog's "pop" and every song silently lost its
    genre and mood points. Folding case and whitespace here fixes that, and
    matters more now that the labels can come from a language model rather
    than a hardcoded dict.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None

def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """
    Scores a single song against user preferences.
    Required by recommend_songs() and src/main.py
    """
    score = 0.0
    reasons: List[str] = []

    genre_pref = _norm(user_prefs.get("favorite_genre") or user_prefs.get("genre"))
    mood_pref = _norm(user_prefs.get("favorite_mood") or user_prefs.get("mood"))

    # Module 3 finding: this used `get("target_energy") or get("energy")`,
    # which returns None when target_energy is 0.0 because 0.0 is falsy — so
    # the user asking for the calmest possible music lost energy scoring
    # entirely. Explicit `is None` checks fix it.
    target_energy = user_prefs.get("target_energy")
    if target_energy is None:
        target_energy = user_prefs.get("energy")

    likes_acoustic = user_prefs.get("likes_acoustic", False)

    if genre_pref and _norm(song.get("genre")) == genre_pref:
        score += 2.0
        reasons.append("genre match (+2.0)")
    if mood_pref and _norm(song.get("mood")) == mood_pref:
        score += 2.0
        reasons.append("mood match (+2.0)")

    if target_energy is not None and isinstance(song.get("energy"), (int, float)):
        energy_score = max(0.0, 1.0 - abs(float(song["energy"]) - float(target_energy)))
        score += energy_score * 3.0
        reasons.append(f"energy similarity (+{energy_score * 3.0:.2f})")

    if likes_acoustic and isinstance(song.get("acousticness"), (int, float)) and float(song["acousticness"]) >= 0.6:
        score += 1.0
        reasons.append("acoustic preference (+1.0)")

    if not reasons:
        reasons.append("no strong matches")

    return score, reasons


def max_possible_score(user_prefs: Dict) -> float:
    """
    The highest score any song could earn given this profile.

    Used by the retrieval layer to normalize the numeric score to 0..1 before
    blending it with semantic similarity. Without this, a profile that only
    specifies energy (max 3.0) would be scaled against the same ceiling as a
    fully-specified one (max 8.0), and the blend would be meaningless.
    """
    total = 0.0
    if _norm(user_prefs.get("favorite_genre") or user_prefs.get("genre")):
        total += 2.0
    if _norm(user_prefs.get("favorite_mood") or user_prefs.get("mood")):
        total += 2.0
    energy = user_prefs.get("target_energy")
    if energy is None:
        energy = user_prefs.get("energy")
    if energy is not None:
        total += 3.0
    if user_prefs.get("likes_acoustic"):
        total += 1.0
    return total


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, str]]:
    """
    Functional implementation of the recommendation logic.
    Required by src/main.py
    """
    scored_songs: List[Tuple[Dict, float, str]] = []
    for song in songs:
        score, reasons = score_song(user_prefs, song)
        explanation = "; ".join(reasons)
        scored_songs.append((song, score, explanation))

    scored_songs.sort(key=lambda item: item[1], reverse=True)
    return scored_songs[:k]
