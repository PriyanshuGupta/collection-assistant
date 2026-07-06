"""
data.py — the data layer.

Responsibilities, in order:
  1. Load the CSV once.
  2. Parse dates.
  3. RECOMPUTE dpd from due_date and reconcile it against the file's dpd column.
     The file's dpd is treated as untrusted input. On this synthetic data the two
     agree perfectly, but in production that column drifts (it's a snapshot taken
     at some past batch run), so we recompute and log any disagreement rather than
     trusting it. This is a deliberate data-quality guardrail, not paranoia.
  4. Derive the fields the rest of the system reasons about (days_to_due, bucket).
  5. Hand back a DataFrame the rest of the app treats as read-only.

Everything downstream (detection, Q&A execution, drafting) reads the frame this
module produces. Nothing else re-reads the CSV.
"""

from __future__ import annotations
import logging
import pandas as pd

from .schema import TODAY, CSV_PATH

logger = logging.getLogger(__name__)

# The follow-up detection window lives in detection.py (FOLLOWUP_MAX_DPD /
# FOLLOWUP_PREDUE_DAYS) — the one place that owns the rule.


def _recompute_dpd(due: pd.Timestamp) -> int:
    """Days past due as of TODAY. 0 if not yet due."""
    delta = (pd.Timestamp(TODAY) - due).days
    return max(0, delta)


def load_accounts(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """Load, validate, and enrich the accounts table. Returns a fresh DataFrame."""
    df = pd.read_csv(csv_path)

    # --- parse dates ---
    df["due_date"] = pd.to_datetime(df["due_date"])

    # --- recompute and reconcile dpd (untrusted input) ---
    df["dpd_recomputed"] = df["due_date"].apply(_recompute_dpd)

    # Only reconcile on non-paid accounts. A paid account's stored dpd can
    # legitimately reflect how late it was when it was paid, which is historical
    # and not something we recompute against "today".
    nonpaid = df["status"] != "paid"
    mismatch = df.loc[nonpaid, "dpd"] != df.loc[nonpaid, "dpd_recomputed"]
    n_mismatch = int(mismatch.sum())
    if n_mismatch:
        # Expected whenever "today" has moved past the CSV's 2026-07-01 snapshot:
        # the stored dpd is stale and we override it with the live value. Not an
        # error — just the reason we never trust the file's dpd directly. Logged
        # at info so it doesn't read as alarming in a normal run.
        logger.info(
            "dpd reconciliation: %d non-paid accounts differ from the CSV's "
            "snapshot dpd; using the value recomputed against today.", n_mismatch
        )
    else:
        logger.info("dpd reconciliation: all non-paid accounts agree with due_date.")

    # Trust the recomputed value for non-paid accounts; keep stored dpd for paid.
    df["dpd"] = df["dpd"].where(~nonpaid, df["dpd_recomputed"])
    df = df.drop(columns=["dpd_recomputed"])

    # --- derived fields ---
    df["days_to_due"] = (df["due_date"] - pd.Timestamp(TODAY)).dt.days

    df["bucket"] = df.apply(_bucket_of, axis=1)

    return df


def _bucket_of(row) -> str:
    """Human-readable lifecycle bucket for an account."""
    if row["status"] == "paid":
        return "paid"
    d = row["days_to_due"]
    dpd = row["dpd"]
    if d >= 1:
        return "pre_due"
    if d == 0:
        return "due_today"
    if 1 <= dpd <= 7:
        return "dpd_1_7"
    if 8 <= dpd <= 30:
        return "dpd_8_30"
    return "dpd_30_plus"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = load_accounts()
    print(f"Loaded {len(df)} accounts")
    print("\nBucket distribution:")
    print(df["bucket"].value_counts())
    print("\nSample derived fields:")
    print(df[["account_id", "status", "due_date", "dpd", "days_to_due", "bucket"]].head())
