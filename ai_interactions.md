# AI Interactions Log

Documenting the stretch features attempted in the final project.

---

## Agentic Workflow (SF8)

**What task did you give the agent?**

Extend the Module 3 music recommender into a RAG system: let a user describe
how they feel in plain English and get grounded recommendations back, with the
retrieval genuinely driving the answer rather than sitting beside it.

**Prompts used:**

- *"The functionality I was thinking is having a RAG system that would let a
  user enter how they are feeling in English and recommend music given that
  prompt."*
- Design decisions were made through a structured set of choices rather than
  one prompt: semantic embeddings vs TF-IDF for retrieval, catalog size,
  CLI vs web UI, and which additional rubric features to build.
- *"I want to use Gemini instead because it's free"* — a mid-build provider
  switch from the Anthropic API to Google Gemini.

**What did the agent generate or change?**

| File | Change |
|---|---|
| `data/songs.csv` | Rebuilt: 18 → 150 songs, new `blurb` column |
| `src/config.py` | New — all tunables centralized |
| `src/embeddings.py` | New — local embeddings + content-hashed disk cache |
| `src/retrieval.py` | New — hybrid semantic + numeric ranking |
| `src/llm.py` | New — two Gemini calls, response schemas, guardrails |
| `src/rag.py` | New — orchestration and graceful degradation |
| `src/runlog.py` | New — JSONL run logging |
| `src/main.py` | Rewritten as a natural-language CLI |
| `src/app.py` | New — Streamlit UI |
| `src/module3_demo.py` | The original `main.py`, preserved |
| `src/recommender.py` | Both Module 3 bugs fixed; `max_possible_score` added |
| `tests/` | 3 tests → 30 |
| `README.md`, `model_card.md`, `docs/` | Rewritten |

**What did you verify or fix manually?**

Several things the agent got wrong or could not know:

1. **A wrong statistic in the README.** The agent claimed the 0.45–0.65 energy
   band went from "3 songs to 29". Computing it against the committed Module 3
   catalog gave **2 to 39**. The claim was corrected and a note added saying
   which commit it was verified against.

2. **An environment failure that looked like a code bug.** `pytest` aborted
   with `Fatal Python error: Aborted` inside `import torch`. The cause was
   Anaconda's Python 3.9 deadlocking on a duplicate OpenMP runtime between
   MKL and PyTorch — the processes hung unkillably in state `UE`. The fix was
   a clean non-Anaconda Python 3.12 venv, and the trap is now documented in
   the README setup section so a grader does not hit it.

3. **An over-broad cleanup command.** The agent proposed `pkill -f "python3 -c"`
   to clear hung processes, which would also have killed unrelated work. It was
   stopped and replaced with killing three specific, listed PIDs.

4. **The provider switch had a real technical consequence.** The Anthropic
   version pinned `song_id` to an *integer* schema enum. Gemini's structured
   output supports `enum` most reliably on *strings*, so ids are now strings
   cast back to `int` during validation. That is a genuine design change, not a
   find-and-replace, and it is commented in `src/llm.py`.

5. **SDK behaviour was checked, not assumed.** Rather than trusting recalled
   API shapes for `google-genai`, the installed package was introspected to
   confirm `response_json_schema`, `ThinkingConfig`, `usage_metadata` field
   names, and the `FinishReason` enum values before any code was written.

---

## Design Pattern (SF10)

**Which design pattern did you use?**

**Strategy**, with **graceful degradation** layered on top.

**How did AI help you brainstorm or implement it?**

The problem was that the system needed to work in three situations: with a
working API key, with no key at all, and with a key that fails mid-request
(quota, network, safety block). The first instinct was to let it crash without
a key, but the assignment requires the project to run reproducibly for someone
else — and a grader may not have a key.

The resolution was to treat generation as an *optional enhancement over a
retrieval strategy that always works*, rather than as a required step.
Retrieval runs unconditionally. Generation is attempted, and any failure
downgrades the result instead of ending it.

**How does the pattern appear in your final code?**

In [src/rag.py](src/rag.py), the pipeline has two modes:

```python
MODE_FULL = "rag"                       # both Gemini calls succeeded
MODE_RETRIEVAL_ONLY = "retrieval_only"  # no key, or Gemini failed
```

Each stage can demote the mode without aborting:

```python
try:
    generated = llm.generate_picks(query, profile, candidates, top_k, logger=logger)
    ...
except Exception as exc:
    logger.error("generate", exc)
    mode = MODE_RETRIEVAL_ONLY
    notes.append("Gemini could not produce recommendations ({}); showing the "
                 "retrieved shortlist instead.".format(type(exc).__name__))
```

The mode is recorded in the run log, surfaced to the user as a plain-language
note, and shown in the Streamlit sidebar. The user is never silently given a
worse answer than they think they are getting.

The same pattern appears at a smaller scale inside
[src/llm.py](src/llm.py): an invalid response triggers one repair attempt
before raising, and raising is itself the signal for the outer layer to
degrade.
