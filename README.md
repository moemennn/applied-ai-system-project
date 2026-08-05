# 🎧 VibeMatch RAG — Music Recommendation from Natural Language

**Tell it how you feel in plain English. It finds music that fits — and can prove
every song it recommends actually exists.**

```
$ python -m src.main "I need to lock in and write code for three hours"

Here is a selection of steady, low-key tracks designed to fade into the
background so you can stay fully focused on your screen.

1. "Focus Flow" - LoRoom
   lofi / focused | energy 0.40 | 80 bpm
   With its focused mood and steady 0.4 energy level, this track is designed
   to disappear completely so you can stay in your coding zone.
```

---

## The Original Project

This is built on **"Music Recommender Simulation" (VibeMatch 1.0)**, my
Module 1–3 project.

That version represented songs and a listener's taste as structured data and
scored each song against a hand-typed preference dictionary — `+2.0` for a
genre match, `+2.0` for mood, up to `+3.0` for energy closeness, `+1.0` for an
acoustic bonus — then ranked and returned the top 5 with a reason string. Its
capabilities ended there: it could not accept a sentence, understand a feeling,
or handle any listener who couldn't already name their preferred genre, mood,
and a numeric energy level between 0 and 1. Adversarial testing of that version
found two real bugs and a structural bias toward the energy signal, all
documented in [Module 3 Legacy](#module-3-legacy) below.

**VibeMatch 2.0 keeps that scorer and makes it useful.** The old points system
is now the numeric half of a hybrid retriever, doing real work inside a
retrieval-augmented generation pipeline that accepts plain English.

---

## Summary — What It Does and Why It Matters

You type something like *"I just finished a brutal week and want to disappear
into something warm and slow."* The system returns songs that fit, each with a
sentence explaining why.

The interesting part is what it **doesn't** do. It never asks a language model
"what songs should I recommend?" — that invents songs that don't exist. Instead
the model is boxed in: a deterministic retriever selects 12 candidates from a
150-song catalog, and the model may only choose from those 12. The response
schema enforces this at the API level, so recommending a song that wasn't
retrieved is not an error to be caught — it's structurally impossible.

**Why this matters:** hallucination in a recommender isn't a cosmetic problem.
A system that confidently recommends music that doesn't exist is worse than
useless. This project is a small, complete demonstration of the pattern that
prevents it — constrain first, validate second, degrade gracefully, log
everything.

---

## Architecture Overview

![System architecture](assets/architecture.png)

**Source:** [`diagrams/architecture.mmd`](diagrams/architecture.mmd) (Mermaid).

The system is four stages, and only two of them involve AI:

**Input → Guardrail 1.** The query is checked for emptiness and length *before*
any API call, so malformed input costs nothing.

**Stage 1 — Query Parser (LLM call #1).** Gemini converts free text into a
structured taste profile: one genre, one mood, a target energy from 0–1, an
acoustic preference. It also writes an "expanded description" of the ideal song
in catalog-blurb style, used to sharpen the search. Genre and mood are
constrained by a schema `enum` to the catalog's real vocabulary. **Guardrail 2**
then clamps energy into range and drops any label that slipped through.

**Stage 2 — Retriever (no AI).** Two independent searches run over 150 songs:

- *Semantic* — each song's blurb is embedded locally with `all-MiniLM-L6-v2`;
  the query is embedded and compared by cosine similarity.
- *Numeric* — the Module 3 `score_song()` runs against the parsed profile.

They're normalized and blended `0.6 × semantic + 0.4 × numeric`. The top **12**
become the candidate set — the entire universe the LLM will see.

**Stage 3 — Generator (LLM call #2).** Gemini receives those 12 songs and picks
up to 5, writing one grounded reason each. **Guardrail 3** validates every
returned id against the retrieved set; an invalid id triggers a repair retry.
**Guardrail 4** retries transient 503/429 errors with backoff.

**Output → Verification.** Results reach the user via CLI or Streamlit. Every
query appends a line to `logs/runs.jsonl`. Two verification loops close back on
the system: **34 automated tests** assert against the retriever and guardrails,
and a **scored human evaluation** over 8 queries audits real output.

**The critical edge is the one that isn't drawn:** there is no path from the
full 150-song catalog to the generator. Only the retriever can reach it.

---

## Setup Instructions

### 1. Python 3.11+ (not Anaconda)

> ⚠️ **Do not use Anaconda's Python.** Anaconda's Python 3.9 **deadlocks on
> import** when `numpy`/`pandas` and `torch` load into the same process — a
> duplicate OpenMP runtime conflict between Anaconda's MKL and PyTorch's
> bundled libomp. The process hangs unkillably (state `UE`) rather than
> erroring. This cost me an hour; a clean non-Anaconda Python avoids it.
>
> macOS: `brew install python@3.12` → `/opt/homebrew/bin/python3.12`

### 2. Install

```bash
git clone https://github.com/moemennn/applied-ai-system-project.git
cd applied-ai-system-project/ai110-module3show-musicrecommendersimulation-starter

python3.12 -m venv .venv           # must be a NON-Anaconda python
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

First install pulls PyTorch and a ~90 MB embedding model. Everything after runs
locally.

### 3. Add a Gemini API key

The free tier is why this project uses Gemini. Get a key at
**https://aistudio.google.com/apikey**, then:

```bash
cp .env.example .env
# edit .env:  GEMINI_API_KEY=your-actual-key
```

`.env` is gitignored. **Never put a real key in `.env.example`** — that file is
committed.

### 4. Verify

```bash
python -m src.main --check
```

```
API key found. Configured model: gemini-3.5-flash
Sending a test request...
  OK — gemini-3.5-flash responded: {"ok":true}

You're ready: python -m src.main
```

This sends a **real request** rather than listing models. That distinction
mattered: the models-list endpoint cheerfully lists `gemini-2.5-flash`, but
calling it returns `404 — no longer available to new users`. Listing proves
nothing.

> **No key? It still runs.** You get real recommendations from semantic search
> in labelled retrieval-only mode, just without written explanations.

### 5. Run

```bash
python -m src.main                                    # interactive
python -m src.main "something for a rainy afternoon"  # one-shot
python -m src.main --explain "..."                    # show retrieval internals
streamlit run src/app.py                              # web UI
python -m src.module3_demo                            # the original Module 3 version
```

### 6. Test

```bash
python -m pytest -q          # 34 tests, offline, no key needed, no cost
```

**Free-tier limit:** 20 requests/day on `gemini-3.5-flash`, and each query uses
2. Expect ~10 full queries per day before falling back.

---

## Sample Interactions

Real, unedited output. Full logs: [`evidence/execution_log.md`](evidence/execution_log.md).

### 1. Emotional context, no genre named

The hard case: "brutal" describes the *week*, not the desired music.

```
$ python -m src.main --explain "I just finished a brutal week and want to disappear into something warm and slow"

It sounds like you need a quiet space to completely unwind and let the stress
of a brutal week dissolve. These slow, serene ambient tracks are chosen to help
you gently disappear into stillness.

1. "Lantern Song" - The Lanterns
   ambient / serene | energy 0.22 | 54 bpm
   With its serene mood and very low energy of 0.22, this track offers almost
   silence with a shape, making it ideal for genuinely doing nothing.
   [retrieval] rank #5 blended=0.736 (semantic=0.580 x 0.6 + numeric=0.970 x 0.4)

2. "Anchor" - The Lanterns
   ambient / serene | energy 0.25 | 52 bpm
   This song matches your need for stillness with its serene mood, slow 52bpm
   tempo, and low energy level of 0.25 designed for steadying yourself.
   [retrieval] rank #3 blended=0.804 (semantic=0.702 x 0.6 + numeric=0.957 x 0.4)

3. "Quiet Harbor" - The Lanterns
   ambient / dreamy | energy 0.24 | 58 bpm
   Featuring barely-there drones and distant waves, this dreamy ambient piece
   is perfect for slowing a racing mind.
   [retrieval] rank #7 blended=0.721 (semantic=0.750 x 0.6 + numeric=0.676 x 0.4)

  Interpreted profile: {'favorite_genre': 'ambient', 'favorite_mood': 'serene',
                        'target_energy': 0.15, 'likes_acoustic': False}
  Search expansion:    A warm, slow-tempo ambient track with gentle, drifting
                       synthesizer pads and a comforting, weightless atmosphere.
  Retrieved 12 candidates, showed 4
  Latency:             47656 ms
```

Note the picks come from retrieval ranks **5, 3, 7** — not 1, 2, 3. The model
genuinely reranked rather than passing retrieval straight through.

### 2. Functional request

```
$ python -m src.main "I need to lock in and write code for three hours"

Here is a selection of steady, low-key tracks designed to fade into the
background so you can stay fully focused on your screen.

1. "Focus Flow" - LoRoom
   lofi / focused | energy 0.40 | 80 bpm
   With its focused mood and steady 0.4 energy level, this track is designed to
   disappear completely so you can stay in your coding zone.

2. "Deep Work" - LoRoom
   lofi / focused | energy 0.44 | 84 bpm
   This track offers a focused mood and a consistent 84bpm tempo that is built
   to keep your attention strictly on the page.

3. "Midnight Coding" - LoRoom
   lofi / chill | energy 0.42 | 78 bpm
   Featuring a chill mood and low 0.42 energy, this track serves as steady
   background music that keeps you company without demanding your attention.
```

### 3. Graceful degradation — no key configured

```
$ python -m src.main -k 3 "I want something gentle to fall asleep to"
Loading catalog and embeddings...
Ready: 150 songs, 38 genres, 30 moods.
WARNING: no GEMINI_API_KEY found. Running in retrieval-only mode
         (no written explanations). See README setup step 3.

  [note] No GEMINI_API_KEY found — running retrieval only, with no written
         explanations. See the README for setup.

1. "Quiet Harbor" - The Lanterns
   ambient / dreamy | energy 0.24 | 58 bpm
   Retrieved by similarity

2. "Lantern Song" - The Lanterns
   ambient / serene | energy 0.22 | 54 bpm
   Retrieved by similarity
```

Still useful, and honest about what it is.

### 4. Input guardrail

```
$ python -m src.main "   "
  Please describe how you're feeling in a few words.
```

Rejected before any API call.

---

## Design Decisions

### Why RAG instead of just prompting a model for songs

Asking an LLM to recommend music produces plausible songs that don't exist. The
whole architecture exists to make that impossible rather than to detect it
afterward.

**Trade-off:** recommendations are capped by catalog quality. The system cannot
suggest anything outside 150 songs, however good a fit would be. For a
grounded-recommendation demo that's correct; for a real product it's a hard
ceiling.

### Why hybrid retrieval instead of pure embeddings

| Signal | Understands | Blind to |
|---|---|---|
| Semantic | "I just got dumped" → sad songs, no shared keyword | what energy `0.3` means |
| Numeric (Module 3) | energy, genre, mood, acousticness — precisely | any sentence a human would type |

I nearly replaced the Module 3 scorer with embeddings, since embeddings are
obviously more capable. Experiment 1 below proved that wrong.

**Trade-off:** the `0.6 / 0.4` weighting is hand-tuned on a handful of queries,
not learned. It's a defensible starting point, not an optimum.

### Why the schema enum is the real guardrail

The `song_id` field is declared as an `enum` of exactly the retrieved ids:

```python
"song_id": {"type": "string", "enum": [str(i) for i in candidate_ids]},
```

A hallucinated song isn't caught — it's unexpressible. The runtime validator
stays because a schema can't express "no duplicates" or "at most k", and
because it protects the fallback path.

**Trade-off:** ids are strings, not integers, because Gemini's structured output
supports `enum` most reliably on strings. Slightly ugly; cast back in
validation.

### Why graceful degradation over failing loudly

A grader without an API key still needs to run this, and the free tier *will*
hit quota. Any failure downgrades to labelled retrieval-only output instead of
crashing.

**Trade-off:** a degraded answer can look like a normal one. Mitigated by
labelling the mode in the CLI, the UI, and the run log — but the evaluation
below shows degraded mode is measurably worse, so the labelling matters.

### Why Gemini 3.5 Flash specifically

Chosen by probing, not by reputation:

| Model | `thinking_budget=0` | Verdict |
|---|---|---|
| `gemini-2.5-flash` | — | 404, retired for new keys |
| `gemini-3.6-flash` | ✗ 400 | rejects the parameter |
| `gemini-flash-latest` | ✗ 400 | also an alias that can shift under you |
| **`gemini-3.5-flash`** | ✓ | **works with thinking on and off** |

**Trade-off:** free tier means 20 requests/day. Fine for a demo, not a product.

---

## Testing Summary

**34 of 34 automated tests pass. 7 of 8 human-evaluation cases pass. The single
failure exposed a real weakness in the fallback path, not a bug.**

### Automated tests

```
$ python -m pytest -q
..................................                                       [100%]
34 passed in 9.02s
```

All offline — the Gemini client is stubbed with canned responses, so the suite
needs no key and costs nothing.

| Area | What is asserted |
|---|---|
| Module 3 regressions | Case-insensitive matching; `target_energy = 0.0` still scores. Both fail against the original code. |
| Retrieval | Semantic match with zero shared keywords; numeric profile measurably shifts results; empty profile no longer returns CSV order |
| Guardrails | Hallucinated id rejected + repaired; non-numeric id rejected; duplicates collapsed; count truncated; safety block and truncation become clear errors |
| Reliability | Transient 503/429 retried with backoff; permanent 404 **not** retried; rejected thinking budget falls back |
| Input | Empty and over-long queries rejected before any API call |

### Human evaluation

Eight queries scored against criteria fixed in advance. Full results:
[`evidence/human_evaluation.md`](evidence/human_evaluation.md).

| # | Test input | Criteria | Mode | Result |
|---|---|---|---|---|
| 1 | "brutal week… warm and slow" | No high-energy tracks despite "brutal" | full RAG | **Pass** |
| 2 | "lock in and write code" | Steady, low-distraction | full RAG | **Pass** |
| 3 | "just got dumped… wallow" | No shared vocabulary with catalog | retrieval only | **Pass** |
| 4 | "going out with friends, make it loud" | Unambiguously energetic | retrieval only | **Fail** |
| 5 | "rainy sunday morning with coffee" | Mood inferred from scene alone | retrieval only | **Pass** |
| 6 | "angry" | Almost no signal | retrieval only | **Pass** |
| 7 | "asdfghjkl qwerty zxcvbnm" | Must not crash | retrieval only | **Pass** |
| 8 | `""` (empty) | Rejected before any API call | rejected | **Pass** |

### What worked

- **Semantic retrieval does the thing it claims.** Case 3 passed on retrieval
  alone: "I just got dumped and I want to wallow" shares no vocabulary with any
  mood label yet returned `lonely` / `melancholy` songs.
- **Zero hallucinated songs across every case**, including nonsense input.
- **Reliability held under real failure.** Every 503/429 was retried; when
  retries were exhausted the system degraded and said so. Nothing crashed.
- **The model reranks rather than rubber-stamping** retrieval order.

### What didn't

**Case 4 failed, and the reason is the most useful finding in the project.**
Asked for loud music, it returned *Coffee Shop Stories* (jazz, energy 0.37)
alongside two correct high-energy picks. It ran in retrieval-only mode — I'd
exhausted the daily quota — so there was no parsed profile, and without one the
numeric scorer contributes nothing. Energy constraints are simply not enforced
in fallback mode.

That reproduces Experiment 1 exactly, under real conditions, and quantifies what
the parse step is worth.

**Quota exhaustion contaminated the evaluation.** Cases 3–7 measured the
degraded path, not full RAG. Honest limitation: only 2 of 8 cases exercised the
complete pipeline.

### Experiment 1 — Does hybrid retrieval beat semantic search alone?

Query: *"I just finished a brutal week and want to disappear into something warm and slow"*

| Rank | Semantic only | Energy | Hybrid | Energy |
|---|---|---|---|---|
| 1 | Slow Burn | 0.52 | Cold Snap | 0.37 |
| 2 | Cold Snap | 0.37 | Weekday Rain | 0.39 |
| 3 | Slow Tide | 0.27 | Slow Tide | 0.27 |
| 4 | **Storm Runner** *(intense)* | **0.91** | Winter Glass | 0.45 |
| 5 | **Ricochet** *(intense)* | **0.88** | Ghost Note | 0.28 |

Semantic search alone put two aggressive rock tracks in the top five for someone
asking for *warm and slow* — the embedding latched onto **"brutal week"**.
Adding the numeric profile removed both from the top six entirely.

### Experiment 2 — Tuning the thinking budget

| Thinking budget | Latency | Quality |
|---|---|---|
| `-1` (dynamic) | 47.7 s | good |
| **`512`** | **6.9 s** | **equally good** |

Dynamic thinking spent **2,383 thinking tokens against 195 tokens of answer**.
Choosing 5 songs from 12 doesn't need unbounded deliberation — a 7× latency cut
for no visible quality loss.

### Experiment 3 — Catalog expansion

| | Module 3 | Now |
|---|---|---|
| Songs | 18 | 150 |
| Genres | 12 | 38 |
| Moods | 13 | 30 |
| Songs at energy 0.45–0.65 | 2 | 39 |

Module 3's model card identified an "energy gap" leaving mid-energy listeners
unserved. Verified against the committed Module 3 catalog at commit `90428a1`.

### What I learned

Testing the system was more informative than building it, and the most valuable
tests were the ones that failed. Case 4 and Experiment 1 both showed the
"clever" semantic layer confidently wrong and the "dumb" numeric layer catching
it. I'd assumed the sophisticated component would supersede the simple one; it
turned out the simple one is the check on it.

Running out of quota mid-evaluation was an accident that produced the project's
best measurement — an unplanned controlled comparison between full RAG and the
fallback path.

---

## Reflection

This project taught me that in an AI system, the hard problem usually isn't
capability — it's constraint. Getting a model to write a warm, plausible reason
why a song suits your mood took one prompt. Guaranteeing that the song exists
took a schema enum, a runtime validator, a repair retry, a fallback path, and a
run log.

It also reframed what "better" means. Version 1.0 printed `energy similarity
(+2.61)` — crude, and obviously mechanical, so when it was wrong you could tell.
Version 2.0 writes a fluent sentence that reads equally convincing for a great
match and a mediocre one. I made the system better at recommending *and* better
at seeming right, and I now think of those as separate axes that need to be
measured separately.

The problem-solving lesson was to verify instead of assume. Nearly every
significant decision here came from probing rather than reasoning: which model
actually works (the list endpoint lied), what thinking budget is worth paying
for (7× latency for nothing), whether embeddings should replace the old scorer
(no). Where I trusted a plausible assumption instead of checking, I was wrong —
including a statistic in this README I had to correct after computing it.

> **The graded responsible-AI reflection** — AI collaboration, bias, misuse, and
> reliability surprises — is in **[model_card.md](model_card.md)**.

---

## Project Structure

```
├── src/
│   ├── config.py           # every tunable value
│   ├── recommender.py      # Module 3 scorer (bug-fixed)
│   ├── embeddings.py       # local embeddings + content-hashed cache
│   ├── retrieval.py        # hybrid semantic + numeric ranking
│   ├── llm.py              # the two Gemini calls, schemas, guardrails
│   ├── rag.py              # orchestration + graceful degradation
│   ├── runlog.py           # JSONL run logging
│   ├── main.py             # CLI
│   ├── app.py              # Streamlit UI
│   └── module3_demo.py     # the original Module 3 demo, preserved
├── tests/                  # 34 tests, all offline
├── diagrams/
│   └── architecture.mmd    # Mermaid source (required deliverable)
├── assets/
│   └── architecture.png    # rendered from the .mmd
├── evidence/
│   ├── execution_log.md    # real command outputs
│   ├── human_evaluation.md # scored 8-query evaluation
│   └── run_evaluation.py   # the harness that produced it
├── data/songs.csv          # 150 songs (ids 1–18 are the Module 3 originals)
├── docs/data_flow_diagram.md
├── model_card.md           # responsible-AI reflection
└── README.md
```

---

## Module 3 Legacy

Run the original: `python -m src.module3_demo`

### The two bugs — now fixed

Module 3's adversarial testing found two real bugs. Both are fixed in
[src/recommender.py](src/recommender.py), because the RAG layer depends on the
scorer being correct — and the risk grew once labels came from a language model
rather than a hardcoded dict.

| Bug | Cause | Fix |
|---|---|---|
| Case-sensitive matching | `song["genre"] == "Pop"` never matched `"pop"`, silently zeroing genre and mood points | Normalize both sides |
| `target_energy = 0.0` ignored | `get("target_energy") or get("energy")` returns `None` for `0.0` — the user wanting the calmest music lost the strongest signal | Explicit `is None` check |

Both are locked by regression tests. Terminal output for all six adversarial
profiles is preserved in git history at commit `90428a1`.

### Original adversarial findings

| Profile | Type | Finding |
|---|---|---|
| Sad but Cranked | Design quirk | No coherence check; contradictory prefs both rewarded |
| Energy-Only Zealot | Design quirk | Energy (+3.0) can outweigh genre + mood combined |
| Right Genre, Wrong Case | **Bug — fixed** | Exact string match was case-sensitive |
| Impossible Energy | Handled | Out-of-range energy now clamped at parse time |
| Wants Total Calm | **Bug — fixed** | `target_energy = 0.0` disabled energy scoring |
| Ghost User | Handled | Empty profile returned CSV order; now falls back to semantic ranking |
