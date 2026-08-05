"""
VibeMatch RAG.

These environment defaults are set before anything imports Hugging Face or
torch, because those libraries read them at import time. Setting them any
later has no effect, which is why they live here rather than in embeddings.py.
"""

import logging
import os
import warnings

# Silence the "unauthenticated requests to the HF Hub" notice and the
# weight-loading progress bar. Neither is actionable for a local, cached,
# public model, and both bury the program's own output.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# The hub emits that notice through both a logger and `warnings`, so both
# channels need muting. The child logger is named explicitly because
# huggingface_hub sets a level on it directly, which a parent-logger level
# would not override.
for _name in ("huggingface_hub", "huggingface_hub.utils._http"):
    logging.getLogger(_name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
