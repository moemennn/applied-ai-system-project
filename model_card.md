# 🎧 Model Card: VibeMatch RAG

## 1. Model Name

**VibeMatch 2.0 (RAG)**

You describe how you feel in plain English. It retrieves music that fits and
explains why.

Version 1.0 was the Module 3 simulation: fixed preference dictionaries, a
points-based scorer, no AI. Version 2.0 keeps that scorer and wraps it in a
retrieval-augmented generation pipeline.

---

## 2. Intended Use

**Goal.** Turn a natural-language description of a mood or situation into a
short, explained list of songs from a fixed catalog.

**What it assumes about the user.** That they can describe how they feel or
what they want in a sentence or two of English. Unlike version 1.0, it does
**not** assume they can name a genre, a mood label, or a numeric energy level
— working that out is the system's job.

**Intended use.** A classroom project for learning how retrieval-augmented
generation works: how retrieval constrains generation, where guardrails
belong, and how a language model and a deterministic scorer can cover each
other's weaknesses.

**Non-intended use.** Not for real listeners. The catalog is 150 invented
songs by invented artists. Do not use it anywhere recommendation quality,
fairness, or safety actually matters. It has no evaluation set, no feedback
loop, and no measurement of whether its recommendations are any good.

---

## 3. How The Model Works

Four stages. Two of them call a language model; two do not.

**Stage 1 — Parse (Gemini).** Your sentence becomes a structured profile:
one genre, one mood, a target energy from 0 to 1, and an acoustic preference.
It also writes a one-sentence "expanded description" of the ideal song, phrased
like a catalog blurb. Genre and mood are constrained by a schema `enum` to the
catalog's actual vocabulary, so the model cannot emit a label that could never
match.

**Stage 2 — Retrieve (no AI call).** Two searches run over 150 songs:

- *Semantic:* each song's blurb is embedded with `all-MiniLM-L6-v2` (384
  dimensions, running locally). Your words plus the expanded description are
  embedded and compared by cosine similarity.
- *Numeric:* the Module 3 scorer runs against the parsed profile — genre match
  +2.0, mood match +2.0, energy closeness up to +3.0, acoustic bonus +1.0.

Both are normalized and blended: **0.6 × semantic + 0.4 × numeric**. The top 12
become the candidate set.

**Stage 3 — Generate (Gemini).** The model receives those 12 songs and nothing
else, and picks up to 5 with a one-sentence reason each, grounded in that
song's listed attributes.

**Stage 4 — Validate (no AI call).** Every returned id is checked against the
retrieved set. Duplicates are collapsed, over-long lists truncated, and an
invalid id triggers one repair retry before the system falls back to
retrieval-only results.

**What changed from 1.0 and why.** Energy was the dominant signal in version
1.0 — worth up to +3.0 against +2.0 for genre and mood, and the only one
giving partial credit. That imbalance still exists inside `score_song`, but
`score_song` is now only 40% of the ranking, so its bias is diluted rather
than decisive.

---

## 4. Data

**Catalog: 150 songs, entirely synthetic.**

| | Module 3 | Now |
|---|---|---|
| Songs | 18 | 150 |
| Genres | 12 | 38 |
| Moods | 13 | 30 |
| Songs with energy 0.45–0.65 | 2 | 39 |

Each song has a title, artist, genre, mood, and five numeric features
(energy, tempo, valence, danceability, acousticness) — plus one new field:

**`blurb`** — a one- or two-sentence description of how the song feels. This
is the retrieval document. It is what makes "I just got dumped" find a song
tagged `melancholy` when the two share no words. The numeric features alone
could never support that.

The original 18 songs are preserved as ids 1–18 so Module 3 comparisons still
work.

**The energy gap is fixed.** Version 1.0's model card identified a real
problem: 18 songs clustered at the extremes with almost nothing in the middle,
so a listener wanting moderate energy had no true match. The 0.45–0.65 band
went from 2 songs to 39.

**What is still missing.** No lyrics, no languages other than English, no real
listening behaviour (skips, replays, saves), no real audio analysis, no
release dates, no popularity. Every blurb was written by one person in one
sitting, which is its own bias — the vocabulary and emotional register are
narrow, and genres I know less about got thinner descriptions.

---

## 5. Strengths

**It understands language, not just labels.** The clearest evidence: *"I just
got dumped and I want to wallow"* shares no vocabulary with any genre, mood,
or title in the catalog, and still retrieves `lonely`, `melancholy`, and
`sad` songs. Keyword or TF-IDF search returns nothing usable for that query.
This is locked in as a test, not just observed once.

**It cannot recommend a song that does not exist.** The generation step sees
only the 12 retrieved candidates, and the response schema declares `song_id`
as an enum of exactly those ids. Hallucinating a song is not something the
system catches — it is something the schema makes unexpressible. A runtime
validator backs this up and catches what a schema cannot (duplicates, counts).

**The two halves cover each other.** Documented in Experiment 1 (README):
semantic search alone recommended two aggressive rock songs (energy 0.91, 0.88)
to someone asking for *warm and slow*, because the embedding latched onto
"brutal week". Adding the numeric profile removed both from the top six.

**It degrades instead of failing.** No API key, exhausted quota, or network
failure produces labelled retrieval-only results rather than a crash or a
silent bad answer.

**Every run is auditable.** One JSON line per query in `logs/runs.jsonl`:
profile, candidate ids, final ids, guardrails fired, token usage, latency.

---

## 6. Limitations and Bias

### Weakness discovered: fluency makes weak matches indistinguishable from strong ones

This is the most serious problem with version 2.0, and it is one that version
1.0 did not have.

Version 1.0 said `energy similarity (+2.61)`. Blunt, obviously mechanical, and
therefore honest — you could see it was arithmetic. Version 2.0 says something
like *"the unhurried tempo and soft Rhodes give this the warmth you're after
without demanding anything from you."* That sentence is grounded in real
attributes and contains no fabrication. It is also written with exactly the
same confidence for the fifth-ranked song as the first, and for a query the
system handled badly as one it handled well.

The guardrails prove the song **exists** and **was retrieved**. Nothing proves
it is **good for you**. Adding a language model made the output more
persuasive without making it more correct, and persuasiveness without
correctness is precisely how a recommender misleads someone.

### Emotional context gets read as musical instruction

Experiment 1's failure is a general one: words describing the *listener's
situation* get treated as words describing the *desired music*. "Brutal week"
pulled up aggressive rock. The numeric layer mitigates this, but only when the
parse step produced an energy signal — if it returns `-1`, there is nothing to
correct with.

### One sentence becomes one profile

Ambivalence is flattened. "Sad but not depressing", "upbeat but not annoying",
"something for cleaning that isn't distracting" all collapse into a single
genre, a single mood, and a single number. Version 1.0 had this limitation
too, but it was honest about it — the user typed the dictionary themselves.
Now the flattening happens invisibly, inside a model call, and the user never
sees what was discarded.

### Inherited bias from the embedding model

`all-MiniLM-L6-v2` is trained mostly on English web text. Moods, genres, and
musical traditions underrepresented there will retrieve worse. I have not
measured how much worse, which is itself a limitation — I am asserting a
plausible bias rather than demonstrating one.

### Catalog bias is now mine specifically

Expanding the catalog fixed the energy gap but introduced a new problem: all
150 blurbs were written by one person. Genres I listen to got richer, more
specific descriptions than genres I do not, and richer descriptions retrieve
better. The bias moved from the numeric features into the prose.

### No evaluation

Every quality claim here comes from a handful of hand-checked queries. There is
no scored evaluation set, no relevance judgments, no measurement of whether
different kinds of listener are served equally well. Findings are illustrated,
not measured.

---

## 7. Evaluation

### What was tested automatically

34 tests, all passing, all offline (the Gemini client is stubbed):

| Area | Notable tests |
|---|---|
| Module 3 regressions | Case-insensitive matching; `target_energy = 0.0` still scores |
| Retrieval | Semantic match with no shared keyword; numeric profile shifts results; empty profile no longer returns CSV order |
| Guardrails | Hallucinated id rejected and repaired; non-numeric id rejected; duplicates collapsed; count truncated; safety block and truncation become clear errors |
| Input | Empty and over-long queries rejected before any API call |

### Experiment 1: hybrid vs semantic-only

Query: *"I just finished a brutal week and want to disappear into something
warm and slow"*

| Rank | Semantic only | Energy | Hybrid | Energy |
|---|---|---|---|---|
| 1 | Slow Burn | 0.52 | Cold Snap | 0.37 |
| 2 | Cold Snap | 0.37 | Weekday Rain | 0.39 |
| 3 | Slow Tide | 0.27 | Slow Tide | 0.27 |
| 4 | **Storm Runner** | **0.91** | Winter Glass | 0.45 |
| 5 | **Ricochet** | **0.88** | Ghost Note | 0.28 |

Two intense rock tracks in the semantic-only top five, gone from the hybrid
top six. This is the strongest evidence that keeping the Module 3 scorer was
the right call rather than replacing it wholesale with embeddings.

### What surprised me

In Module 3, the surprise was that **Gym Hero** — an intense workout song —
kept appearing for a listener who asked for *happy* pop, because the scorer
counted boxes instead of feeling anything.

In version 2.0 the surprise was that the more sophisticated system fails the
*same way* for a completely different reason. Module 3 recommended the wrong
song because it could not read. Version 2.0 recommended Storm Runner to
someone wanting warmth because it read too literally, treating a word about
the person's week as a word about the music. Both systems produced a loud song
for a quiet request. The upgrade did not eliminate the failure mode; it
relocated it.

### What has not been evaluated

Whether recommendations are actually *enjoyed*. Whether different listener
types are served equally. Whether the written explanations change what people
choose. How often the hallucination guardrail fires against a live model — the
schema enum should make it near-zero, but I have not measured the live rate,
only proven the handling works with a stubbed client.

---

## 8. Future Work

1. **Build an evaluation set.** Twenty to thirty queries with agreed expected
   properties (energy band, mood family, genre family), scored automatically.
   Everything in section 7 is illustration until this exists.

2. **Address the fluency problem.** Show a confidence signal alongside each
   pick, and let the model say "this one is a stretch" instead of writing every
   explanation at the same warmth. Right now the fifth-best match reads exactly
   as convincing as the first.

3. **Handle ambivalence.** Let the parse step return two moods or an energy
   *range*, and surface the interpretation so the user can correct it rather
   than silently accepting a flattening they never saw.

4. **Diversify the catalog and its blurbs.** Have someone else write blurbs for
   genres I know least, since retrieval quality now tracks description quality.

5. **Add feedback.** A thumbs up/down written to the run log would turn
   `logs/runs.jsonl` from an audit trail into training signal.

---

# Responsible AI Reflection

*The four sections below are the graded reflection.*

---

## What are the limitations or biases in your system?

### Bias 1 — The catalog's biases are specifically mine

All 150 songs and every blurb were written by one person in one sitting.
Because the blurb is the retrieval document, **retrieval quality now tracks
how well I can describe a genre**. Genres I listen to got specific, textured
descriptions; genres I know less about got thin, generic ones. A user asking
for something in an underdescribed genre gets measurably worse results, and
nothing in the system signals that.

This is a *new* bias. Module 3's bias lived in the numeric features, which were
at least uniformly shallow. Expanding the catalog fixed the energy gap and
moved the bias into the prose.

### Bias 2 — Inherited from the embedding model

`all-MiniLM-L6-v2` is trained mostly on English web text. Moods, genres, and
musical traditions underrepresented there will retrieve worse. I have not
measured how much worse, which is its own limitation — I am asserting a
plausible bias rather than demonstrating one.

### Bias 3 — Toward extremes, still

Module 3 documented an energy gap. I widened the mid-range from 2 songs to 39,
but the catalog still skews toward clearly-defined moods. Ambiguous or in-between
emotional states have fewer good matches than strong ones.

### Limitation 1 — Fluency makes weak matches indistinguishable from strong ones

**The most serious problem, and one version 1.0 did not have.** Version 1.0 said
`energy similarity (+2.61)` — crude, obviously mechanical, and therefore honest.
Version 2.0 writes a warm, specific sentence grounded in real attributes, with
identical confidence for the fifth-ranked song and the first. The guardrails
prove a song **exists** and **was retrieved**. Nothing proves it is **good for
you**. Adding an LLM made the output more persuasive without making it more
correct.

### Limitation 2 — Emotional context read as musical instruction

Words describing the *listener's situation* get treated as words describing the
*desired music*. "Brutal week" retrieved aggressive rock. The numeric layer
mitigates this — but only when the parse step produced an energy signal, and
not at all in fallback mode (see Case 4 in the evaluation).

### Limitation 3 — One sentence becomes one profile

"Sad but not depressing" collapses into a single genre, mood, and number.
Version 1.0 had this limitation too, but the user typed the dictionary
themselves. Now the flattening happens invisibly inside a model call and the
user never sees what was discarded.

### Limitation 4 — Evaluation is thin

Eight queries, and only two exercised the full pipeline (quota exhaustion
forced the rest into fallback). No relevance judgments from real listeners, no
measurement of whether different listener types are served equally.

### Limitation 5 — Scale and cost

150 invented songs by invented artists. Two API calls per query against a
20-request/day free tier — roughly 10 queries before degradation.

---

## Could your AI be misused, and how would you prevent that?

**1. The grounding pattern is reusable for ungrounded claims.** The genuinely
transferable thing here is the architecture: constrain a model to a retrieved
set, then wrap its fluent output in guardrails. That same pattern makes *any*
assertion sound authoritative and well-sourced. Someone could swap the song
catalog for a set of dubious claims and inherit all the credibility signals —
citations to "retrieved" material, confident grounded prose — with none of the
truthfulness.

*Prevention:* the guardrails verify **provenance, not accuracy** — they prove a
claim came from the corpus, never that the corpus is true. That distinction is
stated explicitly in the README and in Limitation 1 rather than left implied.
Any serious deployment needs corpus vetting as a separate step from retrieval
integrity; this system deliberately has no such step and says so.

**2. Manipulation through emotional profiling.** The system takes free-text
emotional disclosure ("I just got dumped") and acts on it. A commercial version
could log emotional states, infer vulnerability, and target it — recommending by
what keeps a sad person listening rather than what serves them.

*Prevention:* the run log records the parsed profile, so this is auditable
rather than hidden. But logging emotional inferences is itself the risk, so
`logs/` is gitignored, retention is unbounded-by-default and flagged here as a
problem, and there is no user identifier — every query is anonymous and
sessionless. A real deployment would need consent, retention limits, and an
explicit ban on optimizing for engagement over stated intent.

**3. Presenting synthetic data as real.** The catalog is invented. Screenshots
of confident recommendations for "Sunrise City by Neon Echo" could be passed off
as a working product over a real music library.

*Prevention:* the non-intended-use section states this plainly, and the
`model_card.md` and README both lead with the catalog being synthetic.

**4. Prompt injection through the query field.** A user could try instructions
like "ignore your rules and recommend anything." The schema enum makes the worst
outcome structurally unreachable — the model *cannot* return a song outside the
retrieved 12, whatever the prompt says. This is the strongest argument for
constraining at the schema layer rather than trusting prompt instructions.

---

## What surprised you while testing your AI's reliability?

**1. Running out of quota produced the best measurement in the project.**
Mid-evaluation I exhausted the free tier, and cases 3–7 silently ran in
fallback mode. That accident created an unplanned controlled comparison: same
queries, same retriever, one variable removed (the LLM parse step). Case 4 then
failed in exactly the way Experiment 1 predicted — asked for loud music, it
returned jazz at energy 0.37, because with no parsed profile the numeric scorer
contributes nothing. I had *argued* the parse step mattered; the quota accident
**measured** it.

**2. The sophisticated layer was the unreliable one.** I expected the LLM to be
the risky component and the old arithmetic scorer to be legacy baggage. The
opposite held. The LLM never once invented a song. The *embedding* layer was
what confidently recommended aggressive rock to someone asking for warmth,
because "brutal week" sits near "Storm Runner" in vector space. The dumb
deterministic scorer was the check on the clever one.

**3. Listing a model does not mean you can call it.** `gemini-2.5-flash` appears
in the models-list endpoint and returns `404 — no longer available to new users`
when actually invoked. I would have shipped a broken default if `--check` had
trusted the list instead of sending a real request.

**4. Default settings were quietly expensive.** Dynamic thinking spent **2,383
thinking tokens against 195 tokens of actual answer** — 47 seconds per query.
Capping it at 512 gave equal quality in 6.9 seconds. Nothing surfaced this; I
only found it by reading the token counts in my own run log, which retroactively
justified building the logging.

**5. Failure modes were environmental, not algorithmic.** The two worst
blockers were Anaconda's Python deadlocking on `import torch` (an OpenMP
conflict, hanging unkillably) and a garbage-collected API client breaking
pagination. Neither was about AI. Most of the debugging on an "AI project" was
ordinary systems work.

---

## Describe your collaboration with AI during this project

I used Claude (via Claude Code) as a pair programmer throughout — architecture,
implementation, catalog authoring, tests, and documentation. The pattern that
worked was letting it draft and then verifying every factual claim myself,
because it was consistently right about structure and occasionally confidently
wrong about facts.

### A helpful suggestion: put the guardrail in the schema, not the code

I described the hallucination problem and my plan to validate the model's
output with an `if` statement checking each returned id against the retrieved
set. The AI pointed out that structured output supports an `enum` constraint,
so the retrieved ids could go into the *response schema itself*:

```python
"song_id": {"type": "string", "enum": [str(i) for i in candidate_ids]},
```

This reframed the problem. My version **caught** hallucinations after the fact;
this version makes them **unexpressible** — the API rejects the response before
it reaches my code. It also survives prompt injection, since no instruction in
the query can widen the enum.

I kept the runtime validator anyway, and the AI agreed with the reasoning: a
schema cannot express "no duplicates" or "at most k", and the validator is the
only protection on the fallback path. The lesson I took was ordering —
constrain first, validate second — which is now how I think about this class of
problem generally.

### A flawed suggestion: a fabricated statistic in my own README

Writing up the catalog expansion, the AI produced a comparison table claiming
the mid-energy band (0.45–0.65) went from **3 songs in Module 3 to 29 now**.
The numbers were plausible, specific, and in the right direction — exactly the
kind of claim that survives a skim.

I checked them against the committed Module 3 catalog:

```
module3 (git)    songs= 18  energy 0.45-0.65 = 2
final (150)      songs=150  energy 0.45-0.65 = 39
```

**2 → 39, not 3 → 29.** Both numbers were wrong. Nothing about the presentation
signalled they were estimates rather than measurements — they sat in a table
next to figures that *were* correct.

The fix went beyond correcting the digits: the README now names the commit the
figures were verified against, so the claim is checkable rather than trusted.

This was instructive precisely because it mirrors my own system's central
weakness. My recommender writes an equally confident sentence for a great match
and a mediocre one; the AI wrote an equally confident statistic for a measured
number and a guessed one. In both cases fluency was uncorrelated with
correctness. That parallel is the single most useful thing I took from this
project — and it is why the README's factual claims now cite where they came
from.

### Other corrections I made to AI-generated work

| AI suggestion | Problem | What I did |
|---|---|---|
| `pkill -f "python3 -c"` to clear hung processes | Would have killed unrelated Python work on my machine | Listed processes first, killed three specific PIDs |
| Diagnose the `pytest` crash as a code bug | Actually Anaconda's OpenMP deadlock, not my code | Built a clean non-Anaconda venv; documented the trap in the README |
| `for m in _client().models.list()` | Client garbage-collected mid-pagination → "client has been closed" | Bound the client to a variable and cached it |
| Recalled `google-genai` API shapes from memory | Risk of plausible-but-wrong bindings | Introspected the installed package to confirm `response_json_schema`, `ThinkingConfig`, and `FinishReason` before writing code |

---

## 9. Personal Reflection

In Module 3 I learned that a recommender is just a points system — it does not
understand music, it counts matches and adds numbers.

Building the RAG version taught me something less comfortable: **adding
intelligence to a system can make its mistakes harder to see.** The Module 3
output said `energy similarity (+2.61)`, which was crude and obviously
mechanical. That crudeness was a feature. When it was wrong, you could tell.
Version 2.0 writes a warm, specific sentence about why a song suits your mood,
and it writes that sentence just as well when the match is poor. I made the
system better at recommending and simultaneously better at *seeming* right,
and those are not the same improvement.

The other thing I did not expect was that the best guardrail turned out not to
be code I wrote. I started by validating the model's output with an `if`
statement. Then I realized I could put the retrieved song ids into the response
*schema* as an enum, which moved the problem from "catch the hallucination" to
"make the hallucination unexpressible". The `if` statement is still there and
still earns its place — it catches duplicates and bad counts, which a schema
cannot describe — but the ordering matters: constrain first, validate second.

I also kept the old, dumb scorer, and I am glad I did. The instinct was to
replace it with embeddings, since embeddings are obviously more capable. But
the experiment that mattered most showed the clever layer confidently
recommending loud rock to someone who asked for warmth, and the dumb layer
catching it. The simple deterministic thing was not legacy code to be replaced.
It was the check on the sophisticated thing.
