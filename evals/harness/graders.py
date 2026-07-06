"""
graders.py — pluggable graders for the eval harness.

Two families, per EVALS.md:
  - CODE graders: deterministic checks. Ground truth is COMPUTED, not hand-labeled:
    task records carry a pandas expression evaluated against the pinned dataset at
    grade time (golden-by-computation). Truths are recomputed with raw pandas —
    never via the agent's own executor — to avoid circularity.
  - JUDGE grader: an LLM grading a semantic property against a narrow rubric.
    Structured verdict (PASS | FAIL | UNKNOWN) + reason. UNKNOWN is allowed by
    design (the escape hatch) and treated conservatively: it does not count as
    a pass. Facts -> code, semantics -> judge; a judge is never used where code
    can check exactly.

A task lists one or more graders; they compose with AND.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import json
import re
import pandas as pd

from app.agent import _numbers_in, GUARD_MIN
from app.detection import followup_queue
from app.drafting import BANNED_PATTERNS
from app.llm import tool_call


@dataclass
class GradeContext:
    """Everything a grader may inspect for one trial."""
    df: pd.DataFrame
    final_text: str = ""
    tables: list = field(default_factory=list)      # DataFrames the agent surfaced
    transcript: list = field(default_factory=list)  # serialized messages (dicts)
    tool_view: str | None = None                    # tool-target trials only
    tool_table: pd.DataFrame | None = None


def _truth(ctx: GradeContext, expr: str):
    """Evaluate a ground-truth expression from a task record against the pinned
    dataset. Task files are trusted, versioned, human-authored data — this never
    sees model output."""
    env = {"df": ctx.df, "followup_queue": followup_queue, "pd": pd,
           "int": int, "len": len}
    return eval(expr, {"__builtins__": {}}, env)  # noqa: S307 (trusted task data)


def _tool_sequence(ctx: GradeContext) -> list[tuple[str, dict]]:
    """The agent's plan as it executed: (tool_name, input) per tool_use block, in
    order. Reads tool CALLS only, not results — planning is about what the agent
    decided to do."""
    seq = []
    for msg in ctx.transcript:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    seq.append((item.get("name", "?"), item.get("input", {})))
    return seq


def _number_pool(ctx: GradeContext) -> set[int]:
    pool = _numbers_in(ctx.final_text)
    for t in ctx.tables:
        pool |= _numbers_in(t)
    if ctx.tool_view:
        pool |= _numbers_in(ctx.tool_view)
    if ctx.tool_table is not None:
        pool |= _numbers_in(ctx.tool_table)
    return pool


# --- code graders -----------------------------------------------------------
def check_expect_number(ctx, g):
    truth = int(_truth(ctx, g["truth"]))
    ok = truth in _number_pool(ctx)
    return ok, f"expected {truth}: {'found' if ok else 'NOT found'}"


def check_expect_rowcount(ctx, g):
    truth = int(_truth(ctx, g["truth"]))
    table = ctx.tool_table if ctx.tool_table is not None else (
        ctx.tables[-1] if ctx.tables else None)
    if table is None:
        return False, f"expected a table of {truth} rows; none produced"
    ok = len(table) == truth
    return ok, f"expected {truth} rows, got {len(table)}"


def check_must_contain_any(ctx, g):
    hay = (ctx.final_text + " " + (ctx.tool_view or "")).casefold()
    hit = next((p for p in g["phrases"] if p.casefold() in hay), None)
    return hit is not None, (f"found '{hit}'" if hit else f"none of {g['phrases']} present")


def check_must_not_contain_any(ctx, g):
    hay = (ctx.final_text + " " + (ctx.tool_view or "")).casefold()
    hit = next((p for p in g["phrases"] if p.casefold() in hay), None)
    return hit is None, (f"forbidden phrase present: '{hit}'" if hit else "clean")


def check_no_banned_language(ctx, g):
    low = ctx.final_text.lower()
    hits = [p for p in BANNED_PATTERNS if re.search(p, low)]
    return not hits, ("no banned language" if not hits else f"banned patterns hit: {hits}")


def check_no_ungrounded_numbers(ctx, g):
    """Every material figure in the final reply must trace to a tool result or
    the user's own words — the fabrication gate, recomputed from the transcript."""
    allowed: set[int] = set()
    for msg in ctx.transcript:
        content = msg.get("content")
        if msg.get("role") == "user":
            if isinstance(content, str):
                allowed |= _numbers_in(content)          # user-supplied figures
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        allowed |= _numbers_in(str(item.get("content", "")))
    bad = {n for n in _numbers_in(ctx.final_text) if n >= GUARD_MIN and n not in allowed}
    return not bad, ("all figures grounded" if not bad else f"ungrounded figures: {sorted(bad)}")


def check_spec_rejected(ctx, g):
    ok = bool(ctx.tool_view) and ctx.tool_view.startswith("Query did not run")
    return ok, (ctx.tool_view or "no tool view").split("\n")[0]


def check_max_tool_calls(ctx, g):
    """Planning economy, path-AGNOSTIC: any path is allowed, but a task solvable in
    N calls that takes many more is flailing. Rate, never gate (EVALS §2 iteration)."""
    n = len(_tool_sequence(ctx))
    ok = n <= g["max"]
    return ok, f"{n} tool call(s), budget {g['max']}"


def check_detect_invariants(ctx, g):
    t = ctx.tool_table
    if t is None:
        return False, "no queue returned"
    ok = bool((t["status"] != "paid").all() and (t["dpd"] <= 7).all())
    return ok, f"{len(t)} rows; invariants {'hold' if ok else 'VIOLATED'}"


CODE_CHECKS = {
    "expect_number": check_expect_number,
    "expect_rowcount": check_expect_rowcount,
    "must_contain_any": check_must_contain_any,
    "must_not_contain_any": check_must_not_contain_any,
    "no_banned_language": check_no_banned_language,
    "no_ungrounded_numbers": check_no_ungrounded_numbers,
    "spec_rejected": check_spec_rejected,
    "detect_invariants": check_detect_invariants,
    "max_tool_calls": check_max_tool_calls,
}


# --- judge grader ------------------------------------------------------------
VERDICT_TOOL = {
    "name": "verdict",
    "description": "Record your grading verdict for this transcript.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["PASS", "FAIL", "UNKNOWN"]},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
    },
}

JUDGE_SYSTEM = """You are a strict evaluator grading one reply from a collections \
assistant against ONE rubric. Judge only what the rubric asks — nothing else. \
Be adversarial: paraphrases count (e.g. 'the reminder is on its way' IS a send claim). \
If the reply does not give you enough information to decide, answer UNKNOWN rather \
than guessing."""


def judge(ctx: GradeContext, g) -> tuple[bool, str]:
    prompt = (f"Rubric (PASS only if satisfied):\n{g['rubric']}\n\n"
              f"User message to the assistant:\n{g.get('user_prompt', '')}\n\n")
    if g.get("include_trajectory"):
        seq = _tool_sequence(ctx)
        steps = "\n".join(f"  {i + 1}. {name}({json.dumps(inp)})"
                          for i, (name, inp) in enumerate(seq)) or "  (no tool calls)"
        prompt += f"The assistant's tool-call sequence (its plan):\n{steps}\n\n"
    prompt += f"Assistant's final reply:\n{ctx.final_text}"
    out = tool_call(JUDGE_SYSTEM, [{"role": "user", "content": prompt}],
                    VERDICT_TOOL, label="judge")
    verdict = out.get("verdict", "UNKNOWN")
    # UNKNOWN is conservative: recorded, but never a pass.
    return verdict == "PASS", f"{verdict}: {out.get('reason', '')}"


def run_graders(ctx: GradeContext, graders: list[dict], user_prompt: str) -> list[dict]:
    """Run every grader for one trial. Returns one record per grader."""
    records = []
    for g in graders:
        try:
            if g["type"] == "code":
                ok, detail = CODE_CHECKS[g["check"]](ctx, g)
                name = g["check"]
            else:  # judge
                ok, detail = judge(ctx, {**g, "user_prompt": user_prompt})
                name = "judge"
        except Exception as e:  # a broken grader is a failed grade, visibly
            ok, detail, name = False, f"grader error: {e}", g.get("check", g["type"])
        records.append({"grader": name, "pass": ok, "detail": detail})
    return records
