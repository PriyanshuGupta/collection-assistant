"""
recovery.py — pre-approved restructuring options (the recovery co-pilot's money moves).

Every plan is PRE-APPROVED policy: eligibility conditions and figures are defined
here by the business, computed in code, and returned as OPTIONS a human approves —
the agent never invents a plan, amount, tenure, or waiver, and never commits one.
This is the catalog a collections head owns; changing a condition or a plan is an
edit here, not a model decision.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import ceil

MIN_EMI_OUTSTANDING = 5000                             # below this, not worth structuring
LONG_TENURE_MIN = 10000                                # larger balances get the longer plan
SETTLEMENT_WAIVER = {"high": 0.10, "very_high": 0.15}  # policy-max one-time waiver


def _rs(x) -> str:
    return f"Rs {int(x):,}"


@dataclass
class Plan:
    id: str
    label: str
    detail: str          # human-readable, with code-computed figures


def restructure_options(row) -> list[Plan]:
    """Pre-approved plans this account is eligible for, figures computed in code."""
    out, status, tier = int(row["outstanding"]), row["status"], row["risk_tier"]
    if status == "paid" or out <= 0:
        return []                                      # nothing to restructure

    plans: list[Plan] = []
    # Installment plans (interest-free principal split) — the everyday recovery lever.
    if out >= MIN_EMI_OUTSTANDING:
        plans.append(Plan("emi_6", "6-month payment plan",
            f"Clear {_rs(out)} over 6 monthly installments of about {_rs(ceil(out / 6))} (interest-free)."))
    if out >= LONG_TENURE_MIN:
        plans.append(Plan("emi_12", "12-month payment plan",
            f"Clear {_rs(out)} over 12 monthly installments of about {_rs(ceil(out / 12))} (interest-free)."))
    # One-time settlement — only where full recovery is unlikely (high-risk).
    if tier in SETTLEMENT_WAIVER:
        w = SETTLEMENT_WAIVER[tier]
        plans.append(Plan("settlement", "One-time settlement",
            f"Settle {_rs(out)} for a one-time payment of {_rs(round(out * (1 - w)))} "
            f"({int(w * 100)}% waiver — reserved for high-risk accounts)."))
    return plans
