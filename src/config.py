"""
Central configuration for VibeMatch RAG.

Everything tunable lives here so experiments are one-line changes and the
model card can cite exact values.
"""

import os

# --- Paths -------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONGS_CSV = os.path.join(PROJECT_ROOT, "data", "songs.csv")
CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "runs.jsonl")

# --- Retrieval ---------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# How the two retrieval signals are blended into one candidate score.
# Must sum to 1.0. Semantic carries more weight because the whole point of
# this project is understanding free-text feelings, which the numeric
# scorer cannot see.
WEIGHT_SEMANTIC = 0.6
WEIGHT_NUMERIC = 0.4

# How many songs the retriever hands to the language model. Small enough to
# keep the prompt cheap, large enough that the model has a real choice.
N_CANDIDATES = 12

# How many songs the user finally sees.
TOP_K = 5

# --- Generation --------------------------------------------------------
# Google Gemini, chosen because it has a usable free tier. Get a key at
# https://aistudio.google.com/apikey
#
# On Gemini 2.5 models, "thinking" tokens count against max_output_tokens,
# so the budgets below leave headroom for both reasoning and the answer.
# thinking_budget: 0 disables thinking, -1 lets the model decide.
# gemini-3.5-flash chosen deliberately after probing this key's models:
#   gemini-2.5-flash    404s — retired for new API keys (though still listed
#                       by the models endpoint, which is why `--check` sends a
#                       real request instead of trusting that list)
#   gemini-3.6-flash    rejects thinking_budget=0 with a 400
#   gemini-flash-latest same, and being an alias it can change under you
#   gemini-3.5-flash    works with thinking both disabled and dynamic
MODEL = "gemini-3.5-flash"

PARSE_MAX_TOKENS = 2048
PARSE_THINKING_BUDGET = 0  # structured extraction; no reasoning needed

GENERATE_MAX_TOKENS = 8192
# Measured on this task: dynamic thinking (-1) spent ~2,380 thinking tokens
# against ~195 tokens of actual answer and took ~47s. A 512-token budget
# produced equally good picks in ~7s. Choosing from 12 songs does not need
# unbounded deliberation.
GENERATE_THINKING_BUDGET = 512

# --- Transient error retries -------------------------------------------
# The free tier returns 503 (overloaded) and 429 (quota) intermittently.
# These are worth retrying: without it, a momentary blip silently downgrades
# the user to retrieval-only output.
API_MAX_RETRIES = 3
API_RETRY_BASE_DELAY = 2.0  # seconds; doubles each attempt

# --- Guardrails --------------------------------------------------------
# If the model returns a song id that was not retrieved, retry this many
# times with a repair message before falling back to retrieval order.
MAX_REPAIR_ATTEMPTS = 1

# Reject absurd input before spending a token on it.
MAX_QUERY_CHARS = 500
MIN_QUERY_CHARS = 2
