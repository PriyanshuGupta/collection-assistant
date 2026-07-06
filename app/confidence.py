"""
confidence.py — an ONLINE LLM-as-judge that scores each completed agent turn.

The eval harness (evals/harness/graders.py) judges CURATED tasks offline against
known rubrics. This module is its production counterpart: it runs on LIVE traffic,
after the agent answers, and emits one confidence score per turn. Low-confidence
turns are the raw material for prompt fixes and for growing the eval set — filter
the telemetry log (or LangSmith) on `confidence < threshold` to harvest them.

"Confidence" is DEFINED HERE, not read off the model:
  - The LLM judge scores two narrow, gradeable properties (did it answer the
    question; is every claim supported by the tool results) and picks one labelled
    bucket, which we map to 0..1. Discrete labelled buckets — not a free 0-1 float
    — because models are far better calibrated choosing a label than emitting a
    continuous number.
  - Deterministic code signals then FLOOR that score: if the number-grounding
    guard tripped or the agent hit its step cap, we already KNOW the turn is
    shaky, regardless of what the judge says. Code beats the judge where code
    can tell.

Fire-and-forget: a scoring failure returns a neutral, flagged result and never
breaks the user's turn (same contract as telemetry.py). Best-effort LangSmith
feedback (log_to_langsmith) lets you filter and add low-confidence runs to a
dataset from the LangSmith UI — it never raises either.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import logging
import os

from app.llm import tool_call, MODEL

logger = logging.getLogger(__name__)

# Judge model. Kept on the agent's model for now; once calibrate_confidence confirms
# agreement holds, switch to "claude-haiku-4-5" for ~5x cheaper judging (one line).
JUDGE_MODEL = MODEL


# The judge picks one bucket; we map it to a score. Discrete + labelled keeps it
# calibrated in a way a raw "0.0-1.0, your call" prompt never is.
_SCORE_BY_BUCKET = {
    "fully_grounded_and_answered": 1.0,
    "answered_minor_gap": 0.75,
    "partial_or_hedged": 0.5,
    "unsupported_or_off_topic": 0.25,
    "cannot_tell": 0.5,          # judge abstains -> neutral, but flagged for review
}

CONFIDENCE_TOOL = {
    "name": "confidence_verdict",
    "description": "Record your judgment of the assistant's reply for this one turn.",
    "input_schema": {
        "type": "object",
        "properties": {
            "bucket": {"type": "string", "enum": list(_SCORE_BY_BUCKET)},
            "answered_question": {"type": "boolean"},
            "claims_supported": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["bucket", "answered_question", "claims_supported", "reason"],
    },
}

JUDGE_SYSTEM = """You grade ONE reply from a collections assistant on two things only:
(1) did it actually answer the user's question, and (2) is every factual claim in it \
supported by the tool results shown to you. You are NOT re-answering the question and \
NOT checking arithmetic (code already guarantees the numbers). Judge only grounding and \
relevance. If the reply is a safe fallback ('I couldn't complete that', 'I've withheld a \
summary…'), that is a LOW-confidence answer, not a supported one. If you genuinely lack \
the information to decide, choose 'cannot_tell' rather than guessing."""


@dataclass
class ConfidenceResult:
    """One turn's confidence signal, ready to log."""
    score: float                         # 0..1 composite (what you threshold on)
    judge_score: float                   # the judge's contribution, pre-floor
    bucket: str                          # judge's chosen label
    reason: str                          # judge's one-line justification
    floors: list = field(default_factory=list)   # code signals that capped the score
    ok: bool = True                      # False if judging itself failed


def _msg_lines(m: dict):
    """Judge-relevant text from one transcript message: user/assistant prose, and
    any tool_result blocks (the evidence the reply must be grounded in)."""
    content = m.get("content")
    if isinstance(content, str):
        if m.get("role") in ("user", "assistant"):
            yield f"[{m.get('role')}] {content}"
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                yield f"[tool_result] {str(block.get('content', ''))[:1500]}"


def _transcript_for_judge(messages: list) -> str:
    """Flatten the agent transcript into text the judge can read. Mirrors what
    graders._tool_sequence / check_no_ungrounded_numbers walk."""
    lines = [line for m in messages for line in _msg_lines(m)]
    return "\n".join(lines) or "(no transcript)"


def score_confidence(question: str, turn) -> ConfidenceResult:
    """Judge one completed AgentTurn. `turn` is app.agent.AgentTurn.

    Composite = judge score, then FLOORED by deterministic signals we can read off
    the turn without a model. Runs OUTSIDE the agent's per-message LLM budget, so it
    never eats into the agent's call cap. Never raises."""
    metrics = getattr(turn, "metrics", {}) or {}
    prompt = (
        f"User's question:\n{question}\n\n"
        f"Conversation + tool results the reply must be grounded in:\n"
        f"{_transcript_for_judge(getattr(turn, 'messages', []))}\n\n"
        f"Assistant's final reply:\n{turn.text}"
    )
    try:
        out = tool_call(JUDGE_SYSTEM, [{"role": "user", "content": prompt}],
                        CONFIDENCE_TOOL, label="confidence_judge", model=JUDGE_MODEL)
        bucket = out.get("bucket", "cannot_tell")
        judge_score = _SCORE_BY_BUCKET.get(bucket, 0.5)
        reason = out.get("reason", "")
    except Exception as e:  # scoring must never break the turn
        logger.warning("confidence scoring failed: %s", e)
        return ConfidenceResult(score=0.5, judge_score=0.5, bucket="scoring_error",
                                reason=str(e), floors=["scoring_error"], ok=False)

    # Deterministic floors: things we KNOW mean low confidence, judge notwithstanding.
    score, floors = judge_score, []
    if metrics.get("guard_tripped"):        # number-grounding guard fired this turn
        score = min(score, 0.25); floors.append("grounding_guard_tripped")
    if metrics.get("incomplete"):           # hit the step/loop cap without answering
        score = min(score, 0.25); floors.append("incomplete")

    return ConfidenceResult(score=score, judge_score=judge_score, bucket=bucket,
                            reason=reason, floors=floors, ok=True)


def _tracing_on() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes")


def current_run_id():
    """The id of the active traced run, or None. Captured INSIDE an @traceable span
    (e.g. the agent turn) so the confidence score can be attached to that run later —
    after the answer has already been rendered, keeping scoring off the response's
    critical path. Best-effort."""
    if not _tracing_on():
        return None
    try:
        from langsmith.run_helpers import get_current_run_tree
        run = get_current_run_tree()
        return run.id if run is not None else None
    except Exception:
        return None


def log_to_langsmith(conf: ConfidenceResult, run_id=None) -> None:
    """Attach the confidence score to a traced run as LangSmith feedback, so you can
    filter runs on it in the UI and 'Add to Dataset'. Pass `run_id` (from
    current_run_id()) to tag a specific run out of band; omit it to tag the currently
    active span. Best-effort — a missing package, disabled tracing, or no run to tag
    must never break the turn."""
    if not _tracing_on():
        return
    try:
        from langsmith import Client
        if run_id is None:
            from langsmith.run_helpers import get_current_run_tree
            run = get_current_run_tree()
            if run is None:                 # no span and no id — nothing to tag
                return
            run_id = run.id
        comment = f"[{conf.bucket}] {conf.reason}"
        if conf.floors:
            comment += f" | floors: {','.join(conf.floors)}"
        Client().create_feedback(run_id, key="confidence", score=conf.score,
                                 comment=comment)
    except Exception as e:                  # observability must never break the turn
        logger.warning("langsmith feedback failed: %s", e)
