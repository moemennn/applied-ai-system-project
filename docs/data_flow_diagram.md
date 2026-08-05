# Data Flow

## Final project: the RAG pipeline

```mermaid
flowchart TD
    A["Input: free text<br/>'I just finished a brutal week and<br/>want to disappear into something warm and slow'"] --> V{Validate input<br/>length, emptiness}
    V -->|rejected| VE[Return a plain-language error<br/>no API call made]
    V -->|accepted| P

    P["<b>1. PARSE</b> — Gemini call #1<br/>free text → structured taste profile<br/>genre / mood / target_energy / likes_acoustic<br/>+ an expanded description for search"]
    P --> PG{Guardrail:<br/>clamp energy to 0..1,<br/>drop labels outside<br/>catalog vocabulary}

    PG --> R1["<b>2. RETRIEVE</b> — semantic<br/>embed query + expansion,<br/>cosine vs 150 song vectors"]
    PG --> R2["<b>2. RETRIEVE</b> — numeric<br/>Module 3 score_song<br/>using the parsed profile"]

    R1 --> B["Blend<br/>0.6 × semantic + 0.4 × numeric"]
    R2 --> B
    B --> C["Top 12 candidates"]

    C --> G["<b>3. GENERATE</b> — Gemini call #2<br/>sees ONLY these 12 songs<br/>picks up to 5 and explains each"]

    G --> GG{"Guardrail:<br/>every song_id in the<br/>retrieved set?<br/>duplicates? count ≤ k?"}
    GG -->|invalid| RETRY[Repair prompt<br/>listing the bad ids]
    RETRY --> G
    GG -->|still invalid| FB
    GG -->|valid| OUT["Output: ranked songs<br/>+ grounded explanations"]

    P -.->|no API key<br/>or API error| FB["<b>FALLBACK</b><br/>retrieval-only results,<br/>clearly labelled"]
    FB --> OUT

    OUT --> L[("Append one JSON line to<br/>logs/runs.jsonl:<br/>profile, candidates, picks,<br/>guardrails, tokens, latency")]
```

The critical edge is the one **not** drawn: there is no path from the full
150-song catalog to the generation step. Gemini only ever sees the 12
retrieved candidates, and the response schema pins `song_id` to an enum of
exactly those ids. A song that was not retrieved cannot be recommended.

## Module 3: the original scorer

Still runnable via `python -m src.module3_demo`. This is the numeric half of
the retrieval step above.

```mermaid
flowchart TD
    A[Input: fixed preference dict<br/>genre, mood, energy, likes_acoustic] --> B[Load songs from CSV]
    B --> C[Loop: examine each song]
    C --> D[score_song]
    D --> E["genre match +2.0<br/>mood match +2.0<br/>energy similarity up to +3.0<br/>acoustic bonus +1.0"]
    E --> F[Assign score and reasons]
    F --> G{More songs?}
    G -->|Yes| C
    G -->|No| H[Sort by score]
    H --> I[Return top K with reasons]
```
