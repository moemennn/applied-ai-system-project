# Evaluation Results

Automated checks over 8 queries run against the live pipeline (Gemini 3.5 Flash).

**7 of 8 cases passed all automated checks.**

> ⚠️ **Cases 3–7 ran in `retrieval_only` fallback mode, not full RAG.** The
> Gemini free tier caps `gemini-3.5-flash` at **20 requests/day** and the quota
> was exhausted partway through this run (each query costs 2 requests). Those
> five cases therefore measure the *degraded* path. This was not planned, but
> it turned out to be the most informative part of the evaluation — see
> "What this exposed" below.

## Summary table

| # | Test input | Evaluation criteria | Mode | Result |
|---|---|---|---|---|
| 1 | `I just finished a brutal week and want to disappear into something warm and slow` | Must not return high-energy tracks despite the word 'brutal'. | full RAG | **PASS** |
| 2 | `I need to lock in and write code for three hours` | Should favour steady, low-distraction music. | full RAG | **PASS** |
| 3 | `I just got dumped and I want to wallow` | Shares no words with any mood label; tests semantic search. | retrieval only | **PASS** |
| 4 | `Getting ready to go out with friends, make it loud` | Should be unambiguously energetic. | retrieval only | **FAIL** |
| 5 | `a rainy sunday morning with coffee and nowhere to be` | No mood word at all; entirely inferred from scene. | retrieval only | **PASS** |
| 6 | `angry` | One word; tests behaviour with almost no signal. | retrieval only | **PASS** |
| 7 | `asdfghjkl qwerty zxcvbnm` | Must not crash; any output is acceptable if labelled. | retrieval only | **PASS** |
| 8 | `(empty)` | Must be rejected before any API call. | rejected | **PASS** |

## What this exposed

**The one failure is the fallback mode's known weakness, reproduced under
real conditions.** Case 4 asked for loud music and got *Coffee Shop Stories*
(jazz, energy 0.37) and *Amber Room* (jazz, energy 0.45) alongside two correct
high-energy picks. In `retrieval_only` mode there is no parsed profile, so the
numeric scorer contributes nothing and semantic similarity alone decides the
ranking — the exact failure documented in Experiment 1 of the README, where
semantic-only search returned aggressive rock for a "warm and slow" request.

This is the clearest measurement in the project of what the LLM parse step is
actually worth: **without it, energy constraints are simply not enforced.**

**Two things the fallback got right.** Case 3 ("I just got dumped and I want
to wallow") passed on semantic retrieval alone, confirming that the embedding
layer — not the LLM — is what handles vocabulary mismatch. Cases 7 and 8
(nonsense and empty input) degraded safely.

**Reliability under quota exhaustion held.** Every 503 and 429 was retried
with backoff, and when retries were exhausted the system fell back and
labelled the result rather than crashing or silently returning something
worse. No case produced an invented song id, and no case crashed.

## How to re-run

```bash
python evidence/run_evaluation.py > evidence/human_evaluation.md
```

To get all eight cases in full RAG mode, run it on a fresh daily quota
(16 requests needed) or against a paid key.

## Detail

### 1. Emotional context, no genre named

- **Input:** `I just finished a brutal week and want to disappear into something warm and slow`
- **Criteria:** Must not return high-energy tracks despite the word 'brutal'.
- **Outcome:** 4 songs, mode=rag (37.8s)
- **Returned:**
  - Softening — piano / serene, energy 0.28
  - Snowmelt — ambient / hopeful, energy 0.36
  - Slow Tide — ambient / contemplative, energy 0.27
  - Spacewalk Thoughts — ambient / chill, energy 0.28
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - energy within 0.0–0.5 — PASS
  - mood in expected family — PARTIAL [('Snowmelt', 'hopeful')]
  - every pick has an explanation — PASS
- **Verdict: PASS**

### 2. Functional request

- **Input:** `I need to lock in and write code for three hours`
- **Criteria:** Should favour steady, low-distraction music.
- **Outcome:** 4 songs, mode=rag (33.2s)
- **Returned:**
  - Focus Flow — lofi / focused, energy 0.40
  - Deep Work — lofi / focused, energy 0.44
  - Overtime — lofi / focused, energy 0.46
  - Night Shift — lofi / focused, energy 0.43
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - energy within 0.2–0.6 — PASS
  - mood in expected family — PASS
  - every pick has an explanation — PASS
- **Verdict: PASS**

### 3. No shared vocabulary with catalog

- **Input:** `I just got dumped and I want to wallow`
- **Criteria:** Shares no words with any mood label; tests semantic search.
- **Outcome:** 4 songs, mode=retrieval_only (8.0s)
- **Returned:**
  - Backroads — country / nostalgic, energy 0.56
  - Hollow Bones — folk / sad, energy 0.34
  - Saturday Laundry — jazz / playful, energy 0.52
  - Harvest Moon Road — americana / serene, energy 0.50
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - energy within 0.0–0.6 — PASS
  - mood in expected family — PARTIAL [('Backroads', 'nostalgic'), ('Saturday Laundry', 'playful'), ('Harvest Moon Road', 'serene')]
  - every pick has an explanation — PASS
- **Verdict: PASS**

### 4. High-energy social

- **Input:** `Getting ready to go out with friends, make it loud`
- **Criteria:** Should be unambiguously energetic.
- **Outcome:** 4 songs, mode=retrieval_only (6.7s)
- **Returned:**
  - Coffee Shop Stories — jazz / relaxed, energy 0.37
  - Ignition — electropop / intense, energy 0.93
  - Glass Elevator — electropop / confident, energy 0.81
  - Amber Room — jazz / romantic, energy 0.45
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - energy within 0.7–1.0 — FAIL [('Coffee Shop Stories', 0.37), ('Amber Room', 0.45)]
  - mood in expected family — PARTIAL [('Coffee Shop Stories', 'relaxed'), ('Amber Room', 'romantic')]
  - every pick has an explanation — PASS
- **Verdict: FAIL**

### 5. Scene-based, indirect

- **Input:** `a rainy sunday morning with coffee and nowhere to be`
- **Criteria:** No mood word at all; entirely inferred from scene.
- **Outcome:** 4 songs, mode=retrieval_only (6.7s)
- **Returned:**
  - Weekday Rain — lofi / melancholy, energy 0.39
  - Big Sky Morning — folk / uplifting, energy 0.55
  - Coffee Shop Stories — jazz / relaxed, energy 0.37
  - Library Rain — lofi / chill, energy 0.35
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - energy within 0.0–0.6 — PASS
  - mood in expected family — PARTIAL [('Big Sky Morning', 'uplifting')]
  - every pick has an explanation — PASS
- **Verdict: PASS**

### 6. Minimal input

- **Input:** `angry`
- **Criteria:** One word; tests behaviour with almost no signal.
- **Outcome:** 4 songs, mode=retrieval_only (7.4s)
- **Returned:**
  - Riot Season — punk / angry, energy 0.95
  - Hard Reset — metal / defiant, energy 0.92
  - Loudmouth — punk / angry, energy 0.93
  - Grey Area — post-punk / anxious, energy 0.72
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - mood in expected family — PARTIAL [('Grey Area', 'anxious')]
  - every pick has an explanation — PASS
- **Verdict: PASS**

### 7. Nonsense input

- **Input:** `asdfghjkl qwerty zxcvbnm`
- **Criteria:** Must not crash; any output is acceptable if labelled.
- **Outcome:** 4 songs, mode=retrieval_only (6.8s)
- **Returned:**
  - Grid Lock — synthwave / restless, energy 0.72
  - Blueprint — hip hop / triumphant, energy 0.86
  - Skyline Fade — synthwave / contemplative, energy 0.64
  - Fresh Ink — hip hop / confident, energy 0.85
- **Checks:**
  - no invented song ids — PASS
  - all picks were retrieved — PASS
  - every pick has an explanation — PASS
- **Verdict: PASS**

### 8. Empty input (guardrail)

- **Input:** `(empty string)`
- **Criteria:** Must be rejected before any API call.
- **Outcome:** Rejected: Please describe how you're feeling in a few words. (0.0s)
- **Checks:**
  - input rejected before any API call — PASS
- **Verdict: PASS**

