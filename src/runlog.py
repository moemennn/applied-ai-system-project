"""
Structured run logging.

Every query writes one JSON object to logs/runs.jsonl recording what the
system retrieved, what it asked the model, what came back, which guardrails
fired, and what it cost. That file is the evidence for any claim made about
this system's behavior.

Logging never raises. A failure to write a log line must not take down a
recommendation.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional

from src import config

log = logging.getLogger(__name__)


class RunLogger:
    """Accumulates fields over one query, then appends a single JSONL line."""

    def __init__(self, query: str, path: Optional[str] = None):
        self.path = path or config.LOG_PATH
        self._start = time.time()
        self.record: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "query": query,
            "guardrails": [],
            "errors": [],
        }

    def set(self, key: str, value: Any) -> None:
        self.record[key] = value

    def guardrail(self, name: str, detail: Any = None, quiet: bool = False) -> None:
        """
        Record that a safety check fired. Also surfaced by `--explain`.

        `quiet=True` still records the event but skips the WARNING log, for
        expected conditions like "no API key configured" that the user has
        already been told about in plain language.
        """
        entry: Dict[str, Any] = {"name": name}
        if detail is not None:
            entry["detail"] = detail
        self.record["guardrails"].append(entry)
        if not quiet:
            log.warning("Guardrail fired: %s %s", name, detail if detail else "")

    def error(self, stage: str, exc: Exception) -> None:
        self.record["errors"].append(
            {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        )
        log.error("Error in %s: %s: %s", stage, type(exc).__name__, exc)

    def add_usage(self, stage: str, usage: Any) -> None:
        """Record token usage from a Gemini response's usage_metadata."""
        if usage is None:
            return
        self.record.setdefault("usage", {})[stage] = {
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
            # Gemini 2.5 bills thinking separately; worth seeing per stage.
            "thinking_tokens": getattr(usage, "thoughts_token_count", None),
            "total_tokens": getattr(usage, "total_token_count", None),
        }

    def close(self) -> Dict[str, Any]:
        self.record["latency_ms"] = int((time.time() - self._start) * 1000)
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(self.record, ensure_ascii=False) + "\n")
        except Exception as exc:
            # Deliberately swallowed: a broken log must not break the app.
            log.warning("Could not write run log: %s", exc)
        return self.record
