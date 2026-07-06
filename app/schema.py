"""
schema.py — the single source of truth about the dataset.

This module is deliberately the ONE place that describes the data. Two very
different consumers read from it:

  1. The LLM query-mapper — it gets a human-readable description of every
     column, its type, its allowed values, and the domain vocabulary so it can
     translate English into a query spec.
  2. The spec validator — it reads the SAME definitions to check, in code, that
     a spec the LLM produced only references real columns, real operators, and
     (for categorical columns) values that actually exist in the data.

Keeping both readers on one definition is what stops the prompt and the
validator from drifting apart. If a column is added, it is added here once.

"Today" resolves to the real current date, so the assistant reasons as of *now*
like a live collections tool would. The CSV's own dpd column is a frozen
2026-07-01 snapshot and is recomputed against this date in data.py — never
trusted directly. The eval suite pins the date via COLLECTIONS_TODAY so its
golden answers stay reproducible.
"""

from __future__ import annotations
import os
from datetime import date


def _resolve_today() -> date:
    """Reference 'today' for all temporal math (dpd, days_to_due).

    Defaults to the real current date so the assistant answers as of now. The
    CSV's own dpd is a stale snapshot (frozen at 2026-07-01, the data's generation
    date) and is recomputed against this in data.py; it is never trusted directly.

    Override with COLLECTIONS_TODAY=YYYY-MM-DD to pin a date — the eval suite sets
    this to 2026-07-01 so its golden answers stay reproducible.
    """
    override = os.environ.get("COLLECTIONS_TODAY")
    return date.fromisoformat(override) if override else date.today()


TODAY = _resolve_today()

CSV_PATH = "data/collections_sample.csv"

# Categorical columns and their FULL set of allowed values. The validator uses
# these to reject a spec that filters on e.g. city="Bombay" when the data only
# contains "Mumbai" — a silent-empty-result bug that otherwise looks like a
# real answer of "0 accounts".
CATEGORICAL_VALUES = {
    "product": ["PL", "CC"],
    "city": [
        "Ahmedabad", "Bengaluru", "Chennai", "Delhi", "Ghaziabad", "Hyderabad",
        "Jaipur", "Kochi", "Lucknow", "Mumbai", "Pune", "Surat",
    ],
    "risk_tier": ["very_low", "low", "medium", "high", "very_high"],
    "borrower_type": ["new", "repeat"],
    "status": ["paid", "partial", "unpaid"],
}

# Numeric / date columns that filters may compare against with >, <, between, etc.
NUMERIC_COLUMNS = {
    "amount_due": "Original amount owed on the account, in rupees.",
    "amount_paid": "Amount the borrower has paid so far, in rupees.",
    "outstanding": "Amount still owed = amount_due - amount_paid, in rupees.",
    "dpd": "Days past due. 0 for accounts not yet due or paid on time. "
           "Recomputed from due_date in code; never trusted blindly.",
    "days_to_due": "Derived. Days until the due date. Positive = due in the "
                   "future (pre-due), 0 = due today, negative = already overdue.",
}

# Columns the LLM is allowed to GROUP BY (categorical only — grouping by a
# continuous column like outstanding is almost never what a user means).
GROUPABLE_COLUMNS = list(CATEGORICAL_VALUES.keys())

# Columns an aggregate function may run on (numeric only).
AGGREGATABLE_COLUMNS = ["outstanding", "amount_due", "amount_paid", "dpd"]

# Human-readable column descriptions for the LLM prompt.
COLUMN_DESCRIPTIONS = {
    "account_id": "Unique account identifier, e.g. PL100001. Filter with eq/in for an exact account lookup.",
    "product": "Product type. PL = personal loan, CC = credit card.",
    "borrower_name": "Borrower's full name. Filter with eq for an exact-name lookup (case-insensitive); no partial/fuzzy match.",
    "borrower_email": "Borrower's email. Filter with eq for an exact lookup.",
    "city": "City the borrower is in.",
    "pincode": "Postal code (6-digit, stored as a number). Filter with eq/in/gt/lt.",
    "risk_tier": "Credit risk tier, ordered very_low < low < medium < high < very_high.",
    "borrower_type": "new = first-time borrower, repeat = has borrowed before.",
    "due_date": "Date the payment was/is due (YYYY-MM-DD).",
    **NUMERIC_COLUMNS,
    "status": "Payment status. paid = fully settled, partial = some paid, unpaid = nothing paid.",
}

# Every column a Q&A filter may reference. Filtering is allowed on ALL columns
# (identifiers and names included, for account/borrower lookups); aggregation and
# grouping stay restricted (see AGGREGATABLE_COLUMNS / GROUPABLE_COLUMNS).
FILTERABLE_COLUMNS = list(COLUMN_DESCRIPTIONS.keys())

# Domain vocabulary — the fuzzy English-to-column mappings the schema alone
# can't express. This is injected verbatim into the LLM system prompt. Every
# line here is a place the model could otherwise misinterpret; the eval suite
# has a golden question pinning each one.
DOMAIN_VOCABULARY = """\
Domain vocabulary — map these consistently:
- "overdue" / "past due" / "late" -> dpd >= 1  (NOT dpd >= 0; that wrongly includes not-yet-due accounts)
- "pre-due" / "upcoming" / "due soon" -> days_to_due >= 1  (due date is in the future)
- "due today" -> days_to_due == 0
- "1-7 days overdue" (or any "X-Y days") -> dpd between X and Y, inclusive of both ends
- "unpaid" -> status = "unpaid"; "partial"/"partially paid" -> status = "partial"; "settled"/"cleared"/"paid off" -> status = "paid"
- "needs follow-up" / "needs a reminder" -> status != "paid" AND (dpd >= 1 OR risk_tier in ["high", "very_high"]) — accounts that require attention: unpaid and either already overdue or flagged high risk, ranked by priority. There is no upper dpd cap; deeply-overdue accounts need the MOST attention.
- "high risk" -> risk_tier in ["high", "very_high"]; "low risk" -> risk_tier in ["very_low", "low"]
- "outstanding" / "owed" / "balance" -> the `outstanding` column
- "personal loan(s)" -> product = "PL"; "credit card(s)" -> product = "CC"
- "new borrowers" -> borrower_type = "new"; "repeat borrowers" -> borrower_type = "repeat"
- City names are exact values in the data (e.g. "Mumbai", never "Bombay"). Use the city as the user names it; downstream validation checks it exists.
- To look up a specific borrower, filter borrower_name eq "<full name>"; for a specific account, account_id eq "<id>". These are exact matches (names case-insensitive) — there is no partial or fuzzy matching.
"""


def llm_schema_context() -> str:
    """Render the full schema context block for injection into the LLM prompt."""
    lines = ["Columns available in the accounts table:\n"]
    for col, desc in COLUMN_DESCRIPTIONS.items():
        allowed = ""
        if col in CATEGORICAL_VALUES:
            allowed = f"  (allowed values: {', '.join(CATEGORICAL_VALUES[col])})"
        lines.append(f"- {col}: {desc}{allowed}")
    lines.append("\n" + DOMAIN_VOCABULARY)
    return "\n".join(lines)


if __name__ == "__main__":
    # Quick manual check: print the context the LLM will see.
    print(llm_schema_context())
