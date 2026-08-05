"""
Command line interface for VibeMatch RAG.

    python -m src.main                         # interactive
    python -m src.main "I need to focus"       # one-shot
    python -m src.main --explain "..."         # show the retrieval internals
    python -m src.main --verbose "..."         # show INFO-level logs

The Module 3 fixed-profile demo now lives in src/module3_demo.py.
"""

import argparse
import logging
import sys

from src import config, llm
from src.rag import QueryError, VibeMatchRAG

BANNER = """
============================================================
  VibeMatch RAG - tell it how you feel, get music back
============================================================
Type how you're feeling in plain English. 'quit' to exit.
"""


def print_result(result: dict, explain: bool = False) -> None:
    print()
    for note in result["notes"]:
        print("  [note] {}".format(note))
    if result["notes"]:
        print()

    if result["opening"]:
        print(result["opening"])
        print()

    if not result["results"]:
        print("  Nothing in the catalog fit that. Try describing it differently.")
        return

    for rank, song in enumerate(result["results"], start=1):
        print('{}. "{}" - {}'.format(rank, song["title"], song["artist"]))
        print(
            "   {} / {} | energy {:.2f} | {} bpm".format(
                song["genre"], song["mood"], song["energy"], song["tempo_bpm"]
            )
        )
        if song.get("why"):
            print("   {}".format(song["why"]))
        if explain:
            retrieval = song["retrieval"]
            print(
                "   [retrieval] rank #{} blended={:.3f} "
                "(semantic={:.3f} x {} + numeric={:.3f} x {})".format(
                    retrieval["rank"],
                    retrieval["blended"],
                    retrieval["semantic_norm"],
                    config.WEIGHT_SEMANTIC,
                    retrieval["numeric_norm"],
                    config.WEIGHT_NUMERIC,
                )
            )
        print()

    if explain:
        profile = result["profile"]
        print("  Interpreted profile: {}".format(profile if profile else "(none)"))
        if result["expanded_description"]:
            print("  Search expansion:    {}".format(result["expanded_description"]))
        print(
            "  Retrieved {} candidates, showed {}".format(
                len(result["candidates"]), len(result["results"])
            )
        )
        guardrails = result["log"].get("guardrails", [])
        if guardrails:
            print("  Guardrails fired:    {}".format(guardrails))
        print("  Latency:             {} ms".format(result["log"]["latency_ms"]))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend music from a natural-language description of a mood."
    )
    parser.add_argument("query", nargs="*", help="How you're feeling. Omit for a prompt.")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Show retrieval scores, the interpreted profile, and guardrail activity.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show INFO-level logs.")
    parser.add_argument(
        "-k", type=int, default=config.TOP_K, help="How many songs to return."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the API key and list the Gemini models it can use, then exit.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.check:
        if llm.api_key() is None:
            print("No GEMINI_API_KEY found (checked environment and .env).")
            print("Get a free key at https://aistudio.google.com/apikey")
            sys.exit(1)
        print("API key found. Configured model: {}".format(config.MODEL))

        # Send a real request. The models-list endpoint lists models that
        # generateContent then rejects, so listing alone proves nothing.
        print("Sending a test request...")
        ok, detail = llm.probe_model()
        if ok:
            print("  OK — {} responded: {}".format(config.MODEL, detail))
            print("\nYou're ready: python -m src.main")
            return

        print("  FAILED — {}".format(detail))
        print(
            "\nThe configured model did not work. Models this key can list "
            "(note: being listed does not guarantee it works):"
        )
        try:
            for name in llm.list_models():
                print("  {}".format(name))
        except Exception as exc:
            print("  could not list models: {}: {}".format(type(exc).__name__, exc))
        print("\nSet MODEL in src/config.py to one that works, then re-run --check.")
        sys.exit(1)

    print("Loading catalog and embeddings...")
    engine = VibeMatchRAG()
    print(
        "Ready: {} songs, {} genres, {} moods.".format(
            len(engine.retriever.songs), len(engine.genres), len(engine.moods)
        )
    )
    if not llm.is_available():
        print(
            "WARNING: no GEMINI_API_KEY found. Running in retrieval-only mode\n"
            "         (no written explanations). See README setup step 3."
        )

    def answer(text: str) -> None:
        try:
            print_result(engine.recommend(text, top_k=args.k), explain=args.explain)
        except QueryError as exc:
            print("  {}".format(exc))

    if args.query:
        answer(" ".join(args.query))
        return

    print(BANNER)
    while True:
        try:
            text = input("How are you feeling? > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return
        if text.lower() in {"quit", "exit", "q"}:
            print("Bye.")
            return
        if not text:
            continue
        answer(text)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
