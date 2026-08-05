"""
Streamlit UI for VibeMatch RAG.

    streamlit run src/app.py

The catalog and its embeddings are cached across reruns, so only the first
page load pays the model-loading cost.
"""

import sys
import os

# Allow `streamlit run src/app.py` to resolve `from src import ...`, which
# otherwise fails because Streamlit puts src/ (not the project root) on the path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from src import config, llm  # noqa: E402
from src.rag import QueryError, VibeMatchRAG  # noqa: E402

st.set_page_config(page_title="VibeMatch RAG", page_icon="🎧", layout="centered")


@st.cache_resource(show_spinner="Loading catalog and embedding model...")
def get_engine():
    return VibeMatchRAG()


EXAMPLES = [
    "I just finished a brutal week and want to disappear into something warm and slow",
    "I need to lock in and write code for three hours",
    "Getting ready to go out with friends, make it loud",
    "It's raining and I'm feeling nostalgic about home",
]

st.title("🎧 VibeMatch RAG")
st.caption(
    "Describe how you feel in plain English. The system retrieves songs by "
    "meaning and by audio features, then Gemini picks from what was retrieved."
)

engine = get_engine()

with st.sidebar:
    st.header("How it works")
    st.markdown(
        """
1. **Parse** — Gemini turns your words into a structured taste profile.
2. **Retrieve** — song blurbs are embedded and searched by meaning, blended
   with the numeric feature scorer.
3. **Generate** — Gemini picks and explains, seeing *only* the retrieved
   shortlist.
4. **Validate** — any song not in the shortlist is rejected.
        """
    )
    st.divider()
    st.caption("Configuration")
    st.write(
        {
            "model": config.MODEL,
            "embeddings": config.EMBEDDING_MODEL.split("/")[-1],
            "catalog": len(engine.retriever.songs),
            "semantic weight": config.WEIGHT_SEMANTIC,
            "numeric weight": config.WEIGHT_NUMERIC,
            "candidates retrieved": config.N_CANDIDATES,
        }
    )
    if not llm.is_available():
        st.warning(
            "No `GEMINI_API_KEY` found. Running in retrieval-only mode — "
            "you'll get songs but no written explanations. "
            "[Get a free key](https://aistudio.google.com/apikey)."
        )

if "query" not in st.session_state:
    st.session_state.query = ""

st.write("**Try one of these:**")
columns = st.columns(2)
for index, example in enumerate(EXAMPLES):
    if columns[index % 2].button(example, key="ex{}".format(index), use_container_width=True):
        st.session_state.query = example

query = st.text_area(
    "How are you feeling?",
    value=st.session_state.query,
    height=90,
    placeholder="e.g. I want something to sit with me while I'm sad, not cheer me up",
)

col_run, col_k, col_explain = st.columns([2, 1, 2])
run = col_run.button("Recommend", type="primary", use_container_width=True)
top_k = col_k.number_input("Songs", min_value=1, max_value=10, value=config.TOP_K)
explain = col_explain.checkbox("Show retrieval details")

if run and query.strip():
    try:
        with st.spinner("Retrieving and reasoning..."):
            result = engine.recommend(query, top_k=int(top_k))
    except QueryError as exc:
        st.error(str(exc))
    else:
        for note in result["notes"]:
            st.info(note)

        if result["opening"]:
            st.markdown("### {}".format(result["opening"]))

        for rank, song in enumerate(result["results"], start=1):
            with st.container(border=True):
                st.markdown(
                    "**{}. {}** — {}".format(rank, song["title"], song["artist"])
                )
                st.caption(
                    "{} · {} · energy {:.2f} · {} bpm · valence {:.2f}".format(
                        song["genre"],
                        song["mood"],
                        song["energy"],
                        song["tempo_bpm"],
                        song["valence"],
                    )
                )
                if song.get("why"):
                    st.write(song["why"])
                if explain:
                    retrieval = song["retrieval"]
                    st.progress(
                        min(1.0, retrieval["blended"]),
                        text="retrieval rank #{} · blended {:.3f} "
                        "(semantic {:.3f} / numeric {:.3f})".format(
                            retrieval["rank"],
                            retrieval["blended"],
                            retrieval["semantic_norm"],
                            retrieval["numeric_norm"],
                        ),
                    )

        if explain:
            with st.expander("Pipeline internals"):
                st.write("**Interpreted profile**")
                st.json(result["profile"])
                if result["expanded_description"]:
                    st.write("**Semantic search expansion**")
                    st.write(result["expanded_description"])
                st.write(
                    "**Retrieved shortlist** ({} candidates — Gemini could "
                    "only choose from these)".format(len(result["candidates"]))
                )
                st.dataframe(
                    [
                        {
                            "id": c["id"],
                            "title": c["title"],
                            "genre": c["genre"],
                            "mood": c["mood"],
                            "energy": c["energy"],
                            "blended": c["retrieval"]["blended"],
                        }
                        for c in result["candidates"]
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
                st.write("**Run log entry**")
                st.json(result["log"])
elif run:
    st.warning("Describe how you're feeling first.")
