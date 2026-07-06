"""
qa.py — natural-language question answering over the accounts table.

The design in one sentence: the LLM only TRANSLATES the English question into a
constrained query spec; pandas EXECUTES it. The LLM never produces a number.

Flow:
  question -> [LLM] map to spec -> [code] validate spec -> [code] run in pandas
           -> [code] format result -> (optional) [LLM] one-line summary

Why a constrained spec and not SQL: the spec's columns and operators are enums,
so the model literally cannot emit a dangerous or malformed query. Validation is
then a cheap "do these values exist" check instead of "safely sandbox arbitrary
SQL". The tradeoff — no joins, no arbitrary expressions — is deliberate and
documented; anything outside the grammar returns cannot_answer.
"""

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd

from .schema import (
    CATEGORICAL_VALUES, GROUPABLE_COLUMNS, NUMERIC_COLUMNS,
    AGGREGATABLE_COLUMNS, FILTERABLE_COLUMNS, llm_schema_context,
)
from .llm import tool_call

# All columns a filter may reference — every column in the schema (identifiers
# and names included). Defined once in schema.py; see FILTERABLE_COLUMNS.
_FILTERABLE = FILTERABLE_COLUMNS
_OPS = ["eq", "neq", "gt", "gte", "lt", "lte", "between", "in"]

# ---------------------------------------------------------------------------
# Tool schema — the structural guardrail. The model's output is confined to this.
# ---------------------------------------------------------------------------
QUERY_TOOL = {
    "name": "query_accounts",
    "description": (
        "Translate a collections question into a structured query over the "
        "accounts table. Use ONLY when the question can be answered by filtering, "
        "grouping, and aggregating the available columns. If it cannot be "
        "expressed this way (predictions, per-borrower history over time, columns "
        "that don't exist), use the cannot_answer field and leave the rest empty."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "filters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "column": {"type": "string", "enum": _FILTERABLE},
                        "op": {"type": "string", "enum": _OPS},
                        "value": {
                            "description": "string, number, [low, high] for between, or [..] for in",
                        },
                    },
                    "required": ["column", "op", "value"],
                },
            },
            "group_by": {
                "type": "array",
                "items": {"type": "string", "enum": GROUPABLE_COLUMNS},
            },
            "aggregate": {
                "type": "object",
                "properties": {
                    "fn": {"type": "string", "enum": ["count", "sum", "mean", "min", "max"]},
                    "column": {"type": "string", "enum": AGGREGATABLE_COLUMNS},
                },
                "required": ["fn"],
            },
            "sort": {
                "type": "object",
                "properties": {
                    "by": {"type": "string"},
                    "dir": {"type": "string", "enum": ["asc", "desc"]},
                },
            },
            "limit": {"type": "integer"},
            "cannot_answer": {
                "type": "string",
                "description": "If the question can't be expressed with the fields above, explain why.",
            },
        },
    },
}

SYSTEM = f"""You translate collections questions into a structured query using the query_accounts tool. You NEVER compute answers yourself — you only build the query spec. Deterministic code executes it against the data.

{llm_schema_context()}

Rules:
- Map the question to filters/group_by/aggregate/sort using the vocabulary above.
- Use the city/tier/status values exactly as they appear in the allowed lists.
- If the question can't be expressed with these columns and operations (e.g. predictions, trends over time, anything needing a column not listed), set cannot_answer and leave the query fields empty. Do not approximate.
- For "how many" / "count" questions, use aggregate {{fn: count}}. For "total"/"sum" use sum on the relevant column. For "average" use mean.
- When no aggregate is requested, the query returns matching rows (a list)."""

# Few-shot examples as prior turns. Three is enough for a job this narrow: one
# filter, one grouped aggregate, one refusal. The refusal example is the most
# important — it teaches the model that "I can't express this" is valid.
EXAMPLES = [
    {"role": "user", "content": "who's 1-7 days overdue and unpaid in Mumbai?"},
    {"role": "assistant", "content": [{
        "type": "tool_use", "id": "ex1", "name": "query_accounts",
        "input": {"filters": [
            {"column": "dpd", "op": "between", "value": [1, 7]},
            {"column": "status", "op": "eq", "value": "unpaid"},
            {"column": "city", "op": "eq", "value": "Mumbai"},
        ]},
    }]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "ex1", "content": "ok"}]},
    {"role": "user", "content": "total outstanding by risk tier"},
    {"role": "assistant", "content": [{
        "type": "tool_use", "id": "ex2", "name": "query_accounts",
        "input": {"group_by": ["risk_tier"],
                  "aggregate": {"fn": "sum", "column": "outstanding"}},
    }]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "ex2", "content": "ok"}]},
    {"role": "user", "content": "which borrowers will default next month?"},
    {"role": "assistant", "content": [{
        "type": "tool_use", "id": "ex3", "name": "query_accounts",
        "input": {"cannot_answer": "This needs a forward-looking default prediction. The data has current status and dpd but no signal about future payment behaviour."},
    }]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "ex3", "content": "ok"}]},
]


@dataclass
class QueryResult:
    spec: dict
    ok: bool
    error: str | None = None
    explanation: str | None = None   # plain-language echo of what ran
    table: pd.DataFrame | None = None
    scalar: object = None            # for single-value aggregates


def map_question_to_spec(question: str) -> dict:
    """LLM step: English -> query spec. The only place the model is involved."""
    messages = EXAMPLES + [{"role": "user", "content": question}]
    return tool_call(SYSTEM, messages, QUERY_TOOL, label="qa_map")


def validate_spec(spec: dict) -> tuple[bool, str | None]:
    """
    Code step: verify the spec is executable and references real values.
    This is the Module-2 validator. It cannot verify INTENT (that's what evals
    and the echo-back are for) but it catches every value/structure error.
    """
    if spec.get("cannot_answer"):
        return False, spec["cannot_answer"]

    for f in spec.get("filters", []):
        col, op, val = f.get("column"), f.get("op"), f.get("value")
        if col not in _FILTERABLE:
            return False, f"Unknown column in filter: {col}"
        if op not in _OPS:
            return False, f"Unknown operator: {op}"
        # Categorical values must actually exist — guards the silent-empty bug.
        if col in CATEGORICAL_VALUES:
            vals = val if isinstance(val, list) else [val]
            for v in vals:
                if v not in CATEGORICAL_VALUES[col]:
                    allowed = ", ".join(CATEGORICAL_VALUES[col])
                    return False, (
                        f"'{v}' is not a valid {col}. Valid values: {allowed}."
                    )
        if op == "between" and (not isinstance(val, list) or len(val) != 2):
            return False, f"'between' on {col} needs a [low, high] pair."
        # Ordered comparisons on numeric columns need numeric operands, else the
        # pandas comparison raises. Reject here so a bad spec returns cannot_answer
        # instead of crashing the turn. (pincode is numeric too but not in NUMERIC_COLUMNS.)
        if op in ("gt", "gte", "lt", "lte", "between") and col in NUMERIC_COLUMNS:
            vals = val if isinstance(val, list) else [val]
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                return False, f"'{op}' on numeric column {col} needs a number, got {val!r}."

    agg = spec.get("aggregate")
    if agg:
        if agg.get("fn") != "count" and agg.get("column") not in AGGREGATABLE_COLUMNS:
            return False, f"Cannot aggregate on column: {agg.get('column')}"

    return True, None


def _ci_eq(s: pd.Series, val) -> pd.Series:
    """Case-insensitive equality for text columns (names, ids, emails)."""
    return s.astype(str).str.casefold() == str(val).casefold()


def _ci_in(s: pd.Series, vals: list) -> pd.Series:
    """Case-insensitive membership for text columns."""
    wanted = {str(v).casefold() for v in vals}
    return s.astype(str).str.casefold().isin(wanted)


# Ordered / comparison ops that behave the same for text and numbers.
_FILTER_OPS = {
    "gt":      lambda s, v: s > v,
    "gte":     lambda s, v: s >= v,
    "lt":      lambda s, v: s < v,
    "lte":     lambda s, v: s <= v,
    "between": lambda s, v: s.between(v[0], v[1]),
}


def _match(s: pd.Series, op: str, val) -> pd.Series:
    """Boolean mask for one filter. Free-text columns match case-insensitively so
    a correct name in the wrong case returns the row instead of a silent 0."""
    is_text = s.dtype == object or pd.api.types.is_string_dtype(s)
    if op == "eq":
        return _ci_eq(s, val) if is_text else s == val
    if op == "neq":
        return ~_ci_eq(s, val) if is_text else s != val
    if op == "in":
        vals = val if isinstance(val, list) else [val]
        return _ci_in(s, vals) if is_text else s.isin(vals)
    return _FILTER_OPS[op](s, val)


def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for f in filters:
        mask &= _match(df[f["column"]], f["op"], f["value"])
    return df[mask]


def _describe(spec: dict) -> str:
    """Plain-language echo of the executed query — the human-in-loop check."""
    parts = []
    for f in spec.get("filters", []):
        parts.append(f"{f['column']} {f['op']} {f['value']}")
    desc = "Filter: " + (" AND ".join(parts) if parts else "none")
    if spec.get("group_by"):
        desc += f" | grouped by {', '.join(spec['group_by'])}"
    if spec.get("aggregate"):
        a = spec["aggregate"]
        desc += f" | {a['fn']}({a.get('column', '')})".rstrip("()") + ")" if a.get("column") else f" | {a['fn']}"
    return desc


def execute_spec(df: pd.DataFrame, spec: dict) -> QueryResult:
    """Code step: run the validated spec in pandas. Deterministic; no LLM."""
    ok, err = validate_spec(spec)
    if not ok:
        return QueryResult(spec=spec, ok=False, error=err)

    sub = _apply_filters(df, spec.get("filters", []))
    explanation = _describe(spec) + f"  ({len(sub)} of {len(df)} accounts match)"

    agg = spec.get("aggregate")
    group_by = spec.get("group_by")

    # Grouped aggregate -> table
    if group_by and agg:
        fn = agg["fn"]
        if fn == "count":
            out = sub.groupby(group_by).size().reset_index(name="count")
        else:
            out = getattr(sub.groupby(group_by)[agg["column"]], fn)().reset_index()
        return QueryResult(spec=spec, ok=True, explanation=explanation, table=out)

    # Ungrouped aggregate -> scalar
    if agg:
        fn = agg["fn"]
        if fn == "count":
            return QueryResult(spec=spec, ok=True, explanation=explanation, scalar=len(sub))
        val = getattr(sub[agg["column"]], fn)()
        return QueryResult(spec=spec, ok=True, explanation=explanation, scalar=val)

    # No aggregate -> rows
    cols = ["account_id", "borrower_name", "borrower_email", "product", "city",
            "risk_tier", "status", "due_date", "days_to_due", "dpd", "outstanding"]
    out = sub[cols]
    if spec.get("sort"):
        by = spec["sort"].get("by")
        if by in out.columns:
            out = out.sort_values(by, ascending=spec["sort"].get("dir", "desc") == "asc")
    if spec.get("limit"):
        out = out.head(spec["limit"])
    return QueryResult(spec=spec, ok=True, explanation=explanation, table=out)


def answer_question(df: pd.DataFrame, question: str) -> QueryResult:
    """Full Q&A pipeline: map -> validate -> execute. Fixed control flow."""
    spec = map_question_to_spec(question)
    return execute_spec(df, spec)
