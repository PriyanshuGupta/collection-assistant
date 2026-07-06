"""
llm.py — thin wrapper around the Anthropic Messages API.

Design points that matter for the harness story:
  - The API key is read from the ANTHROPIC_API_KEY environment variable and
    NEVER hardcoded or passed from the client. On any deployment (Render, HF
    Spaces) it is set as a secret; the browser never sees it.
  - Every call is logged (which module, latency, stop reason). In a real BFSI
    system this is the audit trail; here it is the debugging tool.
  - Two helpers only: `tool_call` for the query-mapper and drafter's structured
    outputs, and `text_call` for free prose. Each LLM step in the system uses
    exactly one of these with its own narrow prompt — no general "chat" method,
    because there is no general chat step.

Model choice: claude-sonnet-4-6 for both LLM steps. They are narrow translation
tasks (English -> query spec, facts -> prose); Sonnet is fast and inexpensive
and more than sufficient. This is a deliberate cost/latency decision, noted in
the design doc.
"""

from __future__ import annotations
import contextvars
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"

_LOG_FMT = "[%s] latency=%.2fs stop=%s"


# LangSmith's @traceable turns a plain function into a nested span in the trace
# tree, so the orchestration around each LLM call (planner loop, tool bodies,
# drafting, validation) shows up — not just the raw Messages calls. It self-gates
# on LANGSMITH_TRACING, so when tracing is off it's a near no-op; when langsmith
# isn't installed at all we fall back to a decorator that changes nothing. Same
# best-effort contract as wrap_anthropic below: tracing must never break a request.
try:
    from langsmith import traceable  # re-exported for the app's other modules
except Exception:
    def traceable(*d_args, **d_kwargs):
        """No-op stand-in when langsmith is unavailable. Supports both the bare
        @traceable and the parametrized @traceable(name=...) forms."""
        if len(d_args) == 1 and callable(d_args[0]) and not d_kwargs:
            return d_args[0]
        return lambda fn: fn


class LLMBudgetExceeded(RuntimeError):
    """Raised when handling one user message exceeds its allowed LLM-call budget.
    A backstop against runaway agent loops — distinct from a normal API error."""


@dataclass
class _Budget:
    max_calls: int
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


# Per-message budget, scoped with `budget(...)`. A ContextVar (not a module global)
# so concurrent Streamlit sessions never share or clobber each other's counters.
_budget: "contextvars.ContextVar[_Budget | None]" = contextvars.ContextVar("llm_budget", default=None)


@contextmanager
def budget(max_calls: int):
    """Scope an LLM-call budget to the enclosing block. Every tool_call / text_call /
    converse made inside — including nested ones like the drafter's — counts against
    it. The (max_calls+1)-th call raises LLMBudgetExceeded instead of running."""
    b = _Budget(max_calls=max_calls)
    token = _budget.set(b)
    try:
        yield b
    finally:
        _budget.reset(token)
        logger.info("[budget] calls=%d/%d in_tokens=%d out_tokens=%d",
                    b.calls, b.max_calls, b.input_tokens, b.output_tokens)


def _charge_call(label: str) -> None:
    """Count one LLM call against the active budget, or refuse past the cap."""
    b = _budget.get()
    if b is None:
        return
    if b.calls >= b.max_calls:
        raise LLMBudgetExceeded(
            f"[{label}] LLM-call budget exhausted ({b.max_calls} calls for one "
            f"message). Stopping to avoid a runaway loop."
        )
    b.calls += 1


def _record_usage(resp) -> None:
    """Add a response's token usage to the active budget (for the per-message log)."""
    b = _budget.get()
    u = getattr(resp, "usage", None)
    if b is None or u is None:
        return
    b.input_tokens += getattr(u, "input_tokens", 0) or 0
    b.output_tokens += getattr(u, "output_tokens", 0) or 0


def _client():
    """Construct the Anthropic client. Raises a clear error if the key is missing.
    If LangSmith tracing is enabled (LANGSMITH_TRACING=true) and `langsmith` is
    installed, the client is wrapped so every Messages call is traced. This is
    best-effort: a missing package or misconfig never breaks a real request."""
    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise RuntimeError(
            "The `anthropic` package is not installed. Run `pip install anthropic`."
        ) from e
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Set it as an environment variable "
            "(locally in a .env file, or as a secret on your host). It must never "
            "be committed to source or sent to the browser."
        )
    client = Anthropic()
    if os.environ.get("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes"):
        try:
            from langsmith.wrappers import wrap_anthropic
            client = wrap_anthropic(client)
        except Exception:  # missing dep or wrap failure must never break a request
            logger.warning("[langsmith] tracing requested but wrap_anthropic unavailable; continuing untraced")
    return client


def tool_call(
    system: str,
    messages: list[dict],
    tool: dict,
    *,
    label: str = "tool_call",
    max_tokens: int = 1024,
    model: str | None = None,
) -> dict:
    """
    Make a single call that forces the model to use `tool`, and return the
    tool input dict (the structured output). `tool` is a full tool definition
    with name/description/input_schema.

    tool_choice forces the tool so the model can't answer in free text — the
    output is guaranteed to be a structured object matching the schema.

    `model` defaults to MODEL; pass a cheaper one (e.g. Haiku) for narrow,
    high-volume side calls like the online confidence judge.
    """
    client = _client()
    _charge_call(label)
    t0 = time.time()
    resp = client.messages.create(
        model=model or MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
    )
    dt = time.time() - t0
    _record_usage(resp)
    logger.info(_LOG_FMT, label, dt, resp.stop_reason)

    for block in resp.content:
        if block.type == "tool_use":
            return block.input
    raise RuntimeError(f"[{label}] model did not return a tool_use block")


def text_call(
    system: str,
    messages: list[dict],
    *,
    label: str = "text_call",
    max_tokens: int = 1024,
) -> str:
    """Make a single call that returns free text (used by the drafter)."""
    client = _client()
    _charge_call(label)
    t0 = time.time()
    resp = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    dt = time.time() - t0
    _record_usage(resp)
    logger.info(_LOG_FMT, label, dt, resp.stop_reason)

    return "".join(b.text for b in resp.content if b.type == "text").strip()


def converse(
    system: str,
    messages: list[dict],
    tools: list[dict],
    *,
    label: str = "agent",
    max_tokens: int = 1024,
):
    """
    One agent turn: the model sees all tools and decides which (if any) to call.
    tool_choice=auto — it may call a tool or answer in text. Returns the raw
    response; the caller's loop inspects .stop_reason and .content. The model
    orchestrates; every tool it can reach is a pure, side-effect-free function
    (see agent.py).
    """
    client = _client()
    _charge_call(label)
    t0 = time.time()
    resp = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=tools,
        tool_choice={"type": "auto"},
    )
    dt = time.time() - t0
    _record_usage(resp)
    logger.info(_LOG_FMT, label, dt, resp.stop_reason)
    return resp
