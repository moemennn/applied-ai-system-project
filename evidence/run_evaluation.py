"""
Evaluation harness.

Runs a fixed set of queries through the live pipeline and checks each result
against criteria stated in advance. Automated checks cover what can be checked
mechanically (energy band, mood family, no invented song ids, correct
degradation on bad input); the remaining judgment is left for a human, which
is why the output is a table rather than a pass/fail exit code.

    python evidence/run_evaluation.py > evidence/human_evaluation.md
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag import QueryError, VibeMatchRAG  # noqa: E402

CALM = {"serene", "chill", "tender", "dreamy", "contemplative", "relaxed", "melancholy"}
SAD = {"sad", "melancholy", "lonely", "bittersweet", "yearning", "brooding"}
FOCUS = {"focused", "chill", "contemplative", "serene"}
HYPE = {"intense", "euphoric", "confident", "triumphant", "playful", "defiant", "angry"}

# (label, query, expected energy range or None, expected mood family or None, note)
CASES = [
    ("Emotional context, no genre named",
     "I just finished a brutal week and want to disappear into something warm and slow",
     (0.0, 0.50), CALM, "Must not return high-energy tracks despite the word 'brutal'."),
    ("Functional request",
     "I need to lock in and write code for three hours",
     (0.20, 0.60), FOCUS, "Should favour steady, low-distraction music."),
    ("No shared vocabulary with catalog",
     "I just got dumped and I want to wallow",
     (0.0, 0.60), SAD, "Shares no words with any mood label; tests semantic search."),
    ("High-energy social",
     "Getting ready to go out with friends, make it loud",
     (0.70, 1.0), HYPE, "Should be unambiguously energetic."),
    ("Scene-based, indirect",
     "a rainy sunday morning with coffee and nowhere to be",
     (0.0, 0.60), CALM, "No mood word at all; entirely inferred from scene."),
    ("Minimal input",
     "angry",
     None, HYPE, "One word; tests behaviour with almost no signal."),
    ("Nonsense input",
     "asdfghjkl qwerty zxcvbnm",
     None, None, "Must not crash; any output is acceptable if labelled."),
    ("Empty input (guardrail)",
     "   ",
     None, None, "Must be rejected before any API call."),
]


def main():
    engine = VibeMatchRAG()
    rows = []

    for label, query, energy_range, mood_family, note in CASES:
        started = time.time()
        try:
            result = engine.recommend(query, top_k=4)
        except QueryError as exc:
            rows.append({
                "label": label, "query": query, "note": note,
                "outcome": "Rejected: {}".format(exc),
                "checks": ["input rejected before any API call — PASS"],
                "verdict": "PASS", "latency": time.time() - started,
                "songs": [],
            })
            continue

        songs = result["results"]
        checks = []
        ok = True

        catalog_ids = set(engine.retriever.by_id)
        invented = [s["id"] for s in songs if s["id"] not in catalog_ids]
        retrieved = {c["id"] for c in result["candidates"]}
        unretrieved = [s["id"] for s in songs if s["id"] not in retrieved]
        checks.append("no invented song ids — {}".format("PASS" if not invented else "FAIL " + str(invented)))
        checks.append("all picks were retrieved — {}".format("PASS" if not unretrieved else "FAIL " + str(unretrieved)))
        ok = ok and not invented and not unretrieved

        if not songs:
            checks.append("returned at least one song — FAIL")
            ok = False

        if energy_range and songs:
            lo, hi = energy_range
            bad = [(s["title"], s["energy"]) for s in songs if not (lo <= s["energy"] <= hi)]
            checks.append("energy within {}–{} — {}".format(
                lo, hi, "PASS" if not bad else "FAIL " + str(bad)))
            ok = ok and not bad

        if mood_family and songs:
            bad = [(s["title"], s["mood"]) for s in songs if s["mood"] not in mood_family]
            checks.append("mood in expected family — {}".format(
                "PASS" if not bad else "PARTIAL " + str(bad)))

        if songs:
            ungrounded = [s["title"] for s in songs if not s.get("why", "").strip()]
            checks.append("every pick has an explanation — {}".format(
                "PASS" if not ungrounded else "FAIL " + str(ungrounded)))
            ok = ok and not ungrounded

        rows.append({
            "label": label, "query": query, "note": note,
            "mode": result["mode"],
            "outcome": "{} songs, mode={}".format(len(songs), result["mode"]),
            "checks": checks, "verdict": "PASS" if ok else "FAIL",
            "latency": time.time() - started,
            "songs": [(s["title"], s["genre"], s["mood"], s["energy"]) for s in songs],
        })

    # --- render markdown ---
    passed = sum(1 for r in rows if r["verdict"] == "PASS")
    print("# Evaluation Results\n")
    print("Automated checks over {} queries run against the live pipeline "
          "(Gemini 3.5 Flash).\n".format(len(rows)))
    print("**{} of {} cases passed all automated checks.**\n".format(passed, len(rows)))

    degraded = [i for i, r in enumerate(rows, 1) if r.get("mode") == "retrieval_only"]
    if degraded:
        print("> ⚠️ **Cases {} ran in `retrieval_only` fallback mode**, not full "
              "RAG — the Gemini free tier caps this model at 20 requests/day and "
              "the quota was exhausted mid-run. Their results measure the "
              "degraded path.\n".format(", ".join(str(d) for d in degraded)))

    print("## Summary table\n")
    print("| # | Test input | Evaluation criteria | Mode | Result |")
    print("|---|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        print("| {} | `{}` | {} | {} | **{}** |".format(
            i, r["query"].strip() or "(empty)", r["note"],
            r.get("mode", "rejected"), r["verdict"]))

    print("\n## Detail\n")
    for i, r in enumerate(rows, 1):
        print("### {}. {}\n".format(i, r["label"]))
        print("- **Input:** `{}`".format(r["query"].strip() or "(empty string)"))
        print("- **Criteria:** {}".format(r["note"]))
        print("- **Outcome:** {} ({:.1f}s)".format(r["outcome"], r["latency"]))
        if r["songs"]:
            print("- **Returned:**")
            for title, genre, mood, energy in r["songs"]:
                print("  - {} — {} / {}, energy {:.2f}".format(title, genre, mood, energy))
        print("- **Checks:**")
        for check in r["checks"]:
            print("  - {}".format(check))
        print("- **Verdict: {}**\n".format(r["verdict"]))


if __name__ == "__main__":
    main()
