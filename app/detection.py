"""
detection.py — follow-up detection. Pure pandas, zero LLM.

This is the deterministic heart of the system. It answers "which accounts need
a reminder right now?" with a rule, not a model, so it is fully reproducible,
has no failure modes of its own, and keeps working even if the LLM API is down.

The rule: an account needs follow-up if it is not already paid AND it requires
attention — either it is already overdue (dpd >= 1) or it is flagged high risk.
There is no upper cap on how overdue an account can be: the more days past due,
the MORE attention it needs, so deeply-overdue accounts belong at the top of the
queue, not out of scope. Accounts that are calm (not yet due and not high risk)
are excluded — there is nothing to chase yet.

Priority score is intentionally simple and transparent: more days overdue and
higher risk and larger balance push an account up the queue. A collections lead
can read the formula and agree or disagree with it — which is the point. No
hidden model deciding who gets contacted first.
"""

from __future__ import annotations
import pandas as pd

# Risk tiers as an ordinal scale for scoring.
_RISK_ORDER = {"very_low": 0, "low": 1, "medium": 2, "high": 3, "very_high": 4}

# Tiers we treat as "high risk" for attention purposes. Kept in sync with the
# "high risk" line in schema.DOMAIN_VOCABULARY.
HIGH_RISK_TIERS = ("high", "very_high")


# Segment dimensions a follow-up ask may be scoped to (e.g. "...in Mumbai").
# Restricted to categorical columns so the scope is a simple, validatable equality.
SCOPE_COLUMNS = ("city", "product", "borrower_type", "risk_tier")


def needs_followup(df: pd.DataFrame, scope: dict | None = None) -> pd.DataFrame:
    """Return the subset of accounts that need a follow-up, unsorted.

    Attention criteria: not yet paid, and either already overdue or flagged high
    risk. No upper dpd cap — deeply-overdue accounts need the most attention.

    `scope` optionally narrows to a segment (e.g. {"city": "Mumbai"}) so a scoped
    ask uses this same rule rather than reconstructing it elsewhere. Only the
    columns in SCOPE_COLUMNS are honoured; unknown keys are ignored.
    """
    mask = (
        (df["status"] != "paid")
        & (
            (df["dpd"] >= 1)                            # already overdue, or...
            | (df["risk_tier"].isin(HIGH_RISK_TIERS))  # ...flagged high risk while unpaid
        )
    )
    for col, val in (scope or {}).items():
        if col in SCOPE_COLUMNS:
            mask &= (df[col] == val)
    return df[mask].copy()


def priority_score(df: pd.DataFrame) -> pd.Series:
    """
    Transparent, rule-based priority. Higher = contact sooner.

    Weights are deliberately round and legible so the logic can be read off the
    formula. This is a ranking heuristic, not a trained risk model, and it is
    labelled as such in the design doc.
    """
    dpd_component = df["dpd"] * 10           # each day overdue = 10 points
    risk_component = df["risk_tier"].map(_RISK_ORDER) * 25   # tier step = 25
    # Outstanding scaled to a modest range so it breaks ties without dominating.
    bal_component = (df["outstanding"] / 1000).clip(upper=50)
    return dpd_component + risk_component + bal_component


def followup_queue(df: pd.DataFrame, scope: dict | None = None) -> pd.DataFrame:
    """The detection output: accounts needing follow-up, ranked by priority."""
    q = needs_followup(df, scope)
    q = q.assign(priority=priority_score(q))
    q = q.sort_values("priority", ascending=False)
    cols = [
        "account_id", "borrower_name", "product", "city", "risk_tier",
        "status", "due_date", "days_to_due", "dpd", "outstanding",
        "bucket", "priority",
    ]
    return q[cols].reset_index(drop=True)


def followup_summary(df: pd.DataFrame, scope: dict | None = None) -> dict:
    """Counts per bucket within the follow-up queue, for the UI header."""
    q = needs_followup(df, scope)
    return {
        "total": len(q),
        "by_bucket": q["bucket"].value_counts().to_dict(),
        "total_outstanding": int(q["outstanding"].sum()),
    }


if __name__ == "__main__":
    from .data import load_accounts
    df = load_accounts()
    print("Summary:", followup_summary(df))
    print("\nTop 10 priority accounts:")
    print(followup_queue(df).head(10).to_string(index=False))
