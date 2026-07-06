"""
detection.py — follow-up detection. Pure pandas, zero LLM.

This is the deterministic heart of the system. It answers "which accounts need
a reminder right now?" with a rule, not a model, so it is fully reproducible,
has no failure modes of its own, and keeps working even if the LLM API is down.

The rule (from the brief): an account needs follow-up if it is not already paid
AND it sits in the window from "due within the next 7 days" through "7 days past
due". Accounts further past due (8+ dpd) are a different, harder collections
motion and are deliberately out of scope for this reminder tool — we note that
rather than silently including or excluding them.

Priority score is intentionally simple and transparent: more days overdue and
higher risk and larger balance push an account up the queue. A collections lead
can read the formula and agree or disagree with it — which is the point. No
hidden model deciding who gets contacted first.
"""

from __future__ import annotations
import pandas as pd

# Risk tiers as an ordinal scale for scoring.
_RISK_ORDER = {"very_low": 0, "low": 1, "medium": 2, "high": 3, "very_high": 4}

# The follow-up window (single source of truth for the detection rule). Kept in
# sync with the "needs follow-up" line in schema.DOMAIN_VOCABULARY.
FOLLOWUP_MAX_DPD = 7       # include up to 7 days past due; 8+ is hard collections
FOLLOWUP_PREDUE_DAYS = 7   # and accounts due within the next 7 days (pre-due window)


def needs_followup(df: pd.DataFrame) -> pd.DataFrame:
    """Return the subset of accounts that need a follow-up, unsorted."""
    mask = (
        (df["status"] != "paid")
        & (df["days_to_due"] <= FOLLOWUP_PREDUE_DAYS)  # due within a week, or overdue
        & (df["dpd"] <= FOLLOWUP_MAX_DPD)              # but not yet deep into hard collections
    )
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


def followup_queue(df: pd.DataFrame) -> pd.DataFrame:
    """The detection output: accounts needing follow-up, ranked by priority."""
    q = needs_followup(df)
    q = q.assign(priority=priority_score(q))
    q = q.sort_values("priority", ascending=False)
    cols = [
        "account_id", "borrower_name", "product", "city", "risk_tier",
        "status", "due_date", "days_to_due", "dpd", "outstanding",
        "bucket", "priority",
    ]
    return q[cols].reset_index(drop=True)


def followup_summary(df: pd.DataFrame) -> dict:
    """Counts per bucket within the follow-up queue, for the UI header."""
    q = needs_followup(df)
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
