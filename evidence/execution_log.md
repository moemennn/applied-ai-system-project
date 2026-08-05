# Reproducible Execution Evidence

Captured 2026-08-04 23:52 EDT on macOS (arm64), Python 3.12.4.
Every block below is real, unedited terminal output.

## 1. Environment check (`python -m src.main --check`)

```
API key found. Configured model: gemini-3.5-flash
Sending a test request...
  OK — gemini-3.5-flash responded: {"ok":true}

You're ready: python -m src.main
```

## 2. Test suite (`python -m pytest -q`)

```
..................................                                       [100%]
34 passed in 9.30s
```

## 3. Full test list (`python -m pytest -v`)

```
tests/test_rag.py::test_validate_query_rejects_empty PASSED
tests/test_rag.py::test_validate_query_rejects_overlong_input PASSED
tests/test_rag.py::test_validate_query_collapses_whitespace PASSED
tests/test_rag.py::test_retriever_loads_expanded_catalog PASSED
tests/test_rag.py::test_retrieval_returns_requested_number_of_candidates PASSED
tests/test_rag.py::test_retrieval_is_ranked_by_blended_score PASSED
tests/test_rag.py::test_semantic_retrieval_finds_songs_with_no_shared_keyword PASSED
tests/test_rag.py::test_numeric_profile_shifts_retrieval PASSED
tests/test_rag.py::test_empty_profile_falls_back_to_semantic_only PASSED
tests/test_rag.py::test_generation_accepts_valid_picks PASSED
tests/test_rag.py::test_integer_song_ids_are_also_accepted PASSED
tests/test_rag.py::test_hallucinated_song_id_is_rejected_and_repaired PASSED
tests/test_rag.py::test_non_numeric_song_id_is_rejected PASSED
tests/test_rag.py::test_duplicate_picks_are_collapsed PASSED
tests/test_rag.py::test_too_many_picks_are_truncated_to_top_k PASSED
tests/test_rag.py::test_unrecoverable_hallucination_raises_for_fallback PASSED
tests/test_rag.py::test_blocked_response_becomes_a_clear_error PASSED
tests/test_rag.py::test_truncated_response_becomes_a_clear_error PASSED
tests/test_rag.py::test_empty_body_becomes_a_clear_error PASSED
tests/test_rag.py::test_out_of_range_energy_is_clamped PASSED
tests/test_rag.py::test_missing_energy_signal_becomes_none PASSED
tests/test_rag.py::test_transient_503_is_retried PASSED
tests/test_rag.py::test_rate_limit_is_retried PASSED
tests/test_rag.py::test_permanent_error_is_not_retried PASSED
tests/test_rag.py::test_rejected_thinking_budget_falls_back_to_model_default PASSED
tests/test_rag.py::test_label_outside_catalog_vocabulary_is_dropped PASSED
tests/test_recommender.py::test_recommend_returns_songs_sorted_by_score PASSED
tests/test_recommender.py::test_explain_recommendation_returns_non_empty_string PASSED
tests/test_recommender.py::test_load_songs_parses_numeric_values PASSED
tests/test_recommender.py::test_load_songs_includes_blurb_for_rag PASSED
tests/test_recommender.py::test_genre_and_mood_matching_is_case_insensitive PASSED
tests/test_recommender.py::test_target_energy_zero_still_scores_energy PASSED
tests/test_recommender.py::test_max_possible_score_tracks_specified_fields PASSED
tests/test_recommender.py::test_max_possible_score_is_a_real_ceiling PASSED
```

## 4. Sample interaction A — emotional context, no genre named

```
$ python -m src.main --explain "I just finished a brutal week and want to disappear into something warm and slow"
Loading catalog and embeddings...
Ready: 150 songs, 38 genres, 30 moods.

It sounds like you need a peaceful space to unwind and let the stress of a brutal week fade away. Here are a few slow, warm, and highly acoustic tracks to help you drift off and recharge.

1. "Cardigan Weather" - Wren Halliday
   indie folk / nostalgic | energy 0.47 | 90 bpm
   This indie folk track offers a warm, worn-in acoustic sound that feels incredibly cozy and welcoming after a hard week.
   [retrieval] rank #12 blended=0.606 (semantic=0.578 x 0.6 + numeric=0.649 x 0.4)

2. "Quiet Harbor" - The Lanterns
   ambient / dreamy | energy 0.24 | 58 bpm
   With its dreamy mood, very low 0.24 energy level, and 0.96 acousticness, this piece is designed to help slow down a racing mind.
   [retrieval] rank #11 blended=0.607 (semantic=0.688 x 0.6 + numeric=0.485 x 0.4)

3. "Snowmelt" - Orbit Bloom
   ambient / hopeful | energy 0.36 | 64 bpm
   At a patient 64bpm, this ambient track acts as a slow, warm relief to help you transition out of a stressful state.
   [retrieval] rank #7 blended=0.662 (semantic=0.810 x 0.6 + numeric=0.440 x 0.4)

4. "Slow Tide" - The Lanterns
   ambient / contemplative | energy 0.27 | 58 bpm
   Boasting a near-motionless 58bpm tempo and 0.95 acousticness, this contemplative track is perfect for completely disappearing into.
   [retrieval] rank #1 blended=0.746 (semantic=0.927 x 0.6 + numeric=0.474 x 0.4)

  Interpreted profile: {'favorite_genre': 'indie folk', 'favorite_mood': 'relaxed', 'target_energy': 0.2, 'likes_acoustic': True}
  Search expansion:    A warm, slow-tempo track featuring gentle acoustic guitar layers, soft vocals, and a soothing, comforting atmosphere that helps the listener unwind.
  Retrieved 12 candidates, showed 4
  Latency:             18094 ms

```

## 5. Sample interaction B — functional request

```
$ python -m src.main "I need to lock in and write code for three hours"
Loading catalog and embeddings...
Ready: 150 songs, 38 genres, 30 moods.

Here is a selection of steady, low-key tracks designed to fade into the background so you can stay fully focused on your screen.

1. "Focus Flow" - LoRoom
   lofi / focused | energy 0.40 | 80 bpm
   With its focused mood and steady 0.4 energy level, this track is designed to disappear completely so you can stay in your coding zone.

2. "Deep Work" - LoRoom
   lofi / focused | energy 0.44 | 84 bpm
   This track offers a focused mood and a consistent 84bpm tempo that is built to keep your attention strictly on the page.

3. "Midnight Coding" - LoRoom
   lofi / chill | energy 0.42 | 78 bpm
   Featuring a chill mood and low 0.42 energy, this track serves as steady background music that keeps you company without demanding your attention.

4. "Overtime" - LoRoom
   lofi / focused | energy 0.46 | 82 bpm
   At 82bpm with a focused mood, this undemanding track provides a steady rhythm perfect for pushing through a long coding session.

```
