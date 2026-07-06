"""
telemetry.py — append-only event log for ONLINE metrics (EVALS.md §2, §6, §7).

The eval harness covers the deterministic, hallucination, safety and operational
checks OFFLINE. The signals that only exist in production — a human's thumbs
up/down, whether a draft was accepted or edited, whether the analyst escalated,
real latency/token cost — have no ground truth until a person acts. This module
is the sink for those events: one JSON object per line, so a later job can compute
acceptance rate, self-serve rate, feedback ratios, multi-turn convergence.

Fire-and-forget by design: a logging failure must never break a user's turn, so
every write is wrapped and swallowed with a warning.
"""

from __future__ import annotations
import json
import logging
import os
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Override with TELEMETRY_LOG; defaults to a gitignored file at the repo root.
LOG_PATH = os.environ.get("TELEMETRY_LOG", "telemetry_events.jsonl")


def log_event(kind: str, *, session_id: str | None = None, **fields) -> None:
    """Append one event. `kind` groups the metric (feedback / turn / escalation /
    draft). Never raises — telemetry must not take down the turn it measures."""
    event = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind,
             "session_id": session_id, **fields}
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")
    except Exception as e:                       # never break the app for telemetry
        logger.warning("telemetry write failed (%s): %s", kind, e)
