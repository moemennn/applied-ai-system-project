"""
Tests for the Module 3 scoring layer, which the RAG retriever builds on.

Includes regression tests for the two bugs the Module 3 adversarial profiles
uncovered. Both are now fixed, and both tests fail against the original code.
"""

from src.recommender import (
    Recommender,
    Song,
    UserProfile,
    load_songs,
    max_possible_score,
    score_song,
)


def make_small_recommender() -> Recommender:
    songs = [
        Song(
            id=1,
            title="Test Pop Track",
            artist="Test Artist",
            genre="pop",
            mood="happy",
            energy=0.8,
            tempo_bpm=120,
            valence=0.9,
            danceability=0.8,
            acousticness=0.2,
        ),
        Song(
            id=2,
            title="Chill Lofi Loop",
            artist="Test Artist",
            genre="lofi",
            mood="chill",
            energy=0.4,
            tempo_bpm=80,
            valence=0.6,
            danceability=0.5,
            acousticness=0.9,
        ),
    ]
    return Recommender(songs)


def test_recommend_returns_songs_sorted_by_score():
    user = UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        target_energy=0.8,
        likes_acoustic=False,
    )
    rec = make_small_recommender()
    results = rec.recommend(user, k=2)

    assert len(results) == 2
    # Starter expectation: the pop, happy, high energy song should score higher
    assert results[0].genre == "pop"
    assert results[0].mood == "happy"


def test_explain_recommendation_returns_non_empty_string():
    user = UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        target_energy=0.8,
        likes_acoustic=False,
    )
    rec = make_small_recommender()
    song = rec.songs[0]

    explanation = rec.explain_recommendation(user, song)
    assert isinstance(explanation, str)
    assert explanation.strip() != ""


def test_load_songs_parses_numeric_values():
    songs = load_songs("data/songs.csv")

    assert len(songs) > 0
    first_song = songs[0]
    assert first_song["id"] == 1
    assert isinstance(first_song["energy"], float)
    assert isinstance(first_song["tempo_bpm"], int)
    assert first_song["title"] == "Sunrise City"


def test_load_songs_includes_blurb_for_rag():
    """The RAG layer embeds the blurb; every song needs one."""
    songs = load_songs("data/songs.csv")
    assert all(song["blurb"] for song in songs), "some songs are missing a blurb"


# --- Regression tests for the two Module 3 bugs -------------------------


def test_genre_and_mood_matching_is_case_insensitive():
    """
    Regression: "Right Genre, Wrong Case".

    Matching used exact string equality, so a profile of "Pop" scored zero
    against a catalog of "pop". This matters more now that the labels are
    produced by a language model rather than typed by hand.
    """
    song = {"genre": "pop", "mood": "happy", "energy": 0.8, "acousticness": 0.1}

    lower, _ = score_song({"genre": "pop", "mood": "happy"}, song)
    upper, _ = score_song({"genre": "Pop", "mood": "Happy"}, song)
    padded, _ = score_song({"genre": " POP ", "mood": "happy"}, song)

    assert lower == upper == padded == 4.0


def test_target_energy_zero_still_scores_energy():
    """
    Regression: "Wants Total Calm".

    `get("target_energy") or get("energy")` returned None for 0.0 because
    0.0 is falsy, so the user asking for the calmest possible music silently
    lost the strongest scoring signal entirely.
    """
    quiet = {"genre": "ambient", "mood": "serene", "energy": 0.05, "acousticness": 0.9}
    loud = {"genre": "ambient", "mood": "serene", "energy": 0.95, "acousticness": 0.9}

    quiet_score, quiet_reasons = score_song({"target_energy": 0.0}, quiet)
    loud_score, _ = score_song({"target_energy": 0.0}, loud)

    assert any("energy similarity" in reason for reason in quiet_reasons)
    assert quiet_score > loud_score


def test_max_possible_score_tracks_specified_fields():
    """The retriever normalizes by this, so it must match score_song's ceiling."""
    assert max_possible_score({}) == 0.0
    assert max_possible_score({"target_energy": 0.5}) == 3.0
    assert max_possible_score({"genre": "pop", "mood": "happy"}) == 4.0
    assert (
        max_possible_score(
            {
                "favorite_genre": "pop",
                "favorite_mood": "happy",
                "target_energy": 0.5,
                "likes_acoustic": True,
            }
        )
        == 8.0
    )


def test_max_possible_score_is_a_real_ceiling():
    """No song may ever exceed the normalizer, or blended scores break."""
    profile = {
        "favorite_genre": "lofi",
        "favorite_mood": "chill",
        "target_energy": 0.42,
        "likes_acoustic": True,
    }
    ceiling = max_possible_score(profile)
    for song in load_songs("data/songs.csv"):
        score, _ = score_song(profile, song)
        assert score <= ceiling + 1e-9
