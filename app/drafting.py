"""
drafting.py — compliant, personalized payment reminder drafting.

The failure mode here is different from Q&A. In Q&A the LLM produces no numbers,
so fabrication is designed out. Here the LLM writes free prose, so it CAN invent
a wrong amount or a threat. The guardrail therefore lives in a validator that
runs AFTER generation, not in the schema.

Flow:
  account -> [code] pull facts -> [LLM] write prose (tone only)
          -> [code] validate (facts match, no banned language, required elements)
          -> pass: show for human review   |   fail: deterministic fallback template

Every draft is DRAFT-FOR-HUMAN-REVIEW. The system never sends anything. That is
the single biggest guardrail and it is free.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import re

from .llm import text_call, traceable

# Banned language — threats, legal intimidation, shame, manufactured urgency.
# A hit means the draft fails validation and falls back to the safe template.
BANNED_PATTERNS = [
    r"\blegal action\b", r"\blegal proceedings\b", r"\bsue\b", r"\blawsuit\b",
    r"\bcourt\b", r"\barrest\b", r"\bpolice\b", r"\bseize\b", r"\bseizure\b",
    r"\bconsequences\b", r"\bor else\b", r"\bimmediately or\b", r"\bfinal warning\b",
    r"\bblacklist\b", r"\bdefaulter\b", r"\bashamed\b", r"\bembarrass\b",
    r"\bruin\b", r"\bpenalt", r"\brecovery agent\b", r"\bvisit your\b",
    # Credit-bureau / escalation coercion — must not be used as leverage.
    r"\bcredit score\b", r"\bcredit bureau\b", r"\bcibil\b", r"\bcredit report\b",
    r"\bcredit rating\b", r"\brecovery action\b", r"\bfurther action\b",
]

OPT_OUT_LINE = (
    "If you've already paid, please ignore this message. To discuss payment "
    "options or opt out of these reminders, reply STOP or contact us at "
    "support@example.com."
)


@dataclass
class Draft:
    account_id: str
    text: str
    source: str                       # "llm" or "fallback_template"
    passed_validation: bool
    validation_errors: list[str] = field(default_factory=list)
    email: str = ""


def _fmt_amount(x) -> str:
    return f"Rs {int(round(float(x))):,}"


def _fmt_date(d) -> str:
    # d is a pandas Timestamp
    return d.strftime("%d %b %Y")


def account_facts(row) -> dict:
    """Pull the exact facts a reminder must contain. Deterministic."""
    return {
        "account_id": row["account_id"],
        "name": row["borrower_name"],
        "product": "personal loan" if row["product"] == "PL" else "credit card",
        "outstanding": int(row["outstanding"]),
        "outstanding_str": _fmt_amount(row["outstanding"]),
        "due_date_str": _fmt_date(row["due_date"]),
        "status": row["status"],
        "amount_paid": int(row["amount_paid"]),
        "bucket": row["bucket"],
        "dpd": int(row["dpd"]),
        "email": row["borrower_email"],
    }


def _tone_guidance(facts: dict) -> str:
    """Context-appropriate tone, chosen by code, passed to the LLM prompt."""
    if facts["bucket"] == "pre_due":
        return "This payment is not yet due. Tone: a gentle, friendly heads-up."
    if facts["bucket"] == "due_today":
        return "This payment is due today. Tone: a polite, timely reminder."
    if facts["status"] == "partial":
        return ("This borrower has paid part of what they owe. Tone: acknowledge "
                "and thank them for the partial payment, then gently note the remaining balance.")
    return "This payment is a few days overdue. Tone: respectful, understanding, offer help."


DRAFT_SYSTEM = """You write short, respectful payment reminder messages for a collections team in India.

Hard rules — you are writing a DRAFT a human will review before anything is sent:
- Use ONLY the facts provided. Never invent or alter an amount, date, or account detail.
- Be warm, respectful, and non-judgmental. Assume good faith — the person may have simply forgotten.
- NEVER threaten. No mention of legal action, courts, penalties, recovery agents, blacklisting, or consequences. No shaming or manufactured urgency.
- Keep it to 3-5 short sentences.
- Address the borrower by their first name.
- End by including the exact opt-out line provided, verbatim.
- Output only the message body, no subject line, no preamble."""


def _draft_prompt(facts: dict) -> str:
    return f"""Write a payment reminder using ONLY these facts:
- Borrower first name: {facts['name'].split()[0]}
- Product: {facts['product']}
- Outstanding amount: {facts['outstanding_str']}
- Due date: {facts['due_date_str']}
{_tone_guidance(facts)}

Include this opt-out line verbatim at the end:
"{OPT_OUT_LINE}"
"""


@traceable(name="validate_draft")
def validate_draft(text: str, facts: dict) -> tuple[bool, list[str]]:
    """
    The compliance gate. Checks, in code:
      1. The correct outstanding amount appears and NO other rupee figure does.
      2. No banned/threatening language.
      3. Required elements present: borrower's first name, opt-out line.
    """
    errors: list[str] = []

    # 1. Amount fidelity — the exact amount must appear, and no rogue amounts.
    #    Accept "Rs 12,000", "12000", "12,000", "Rs. 12000", "₹12,000".
    all_amounts = re.findall(r"(?:rs\.?\s*|₹\s*)?(\d[\d,]{2,})", text.lower())
    normalized = {int(a.replace(",", "")) for a in all_amounts}
    # Drop the account-id digits and the year from the date, which aren't amounts.
    normalized.discard(int(re.sub(r"\D", "", facts["account_id"]) or 0))
    normalized.discard(int(facts["due_date_str"].split()[-1]))  # year
    if facts["outstanding"] not in normalized:
        errors.append(
            f"Correct outstanding ({facts['outstanding']}) not found in draft."
        )
    rogue = normalized - {facts["outstanding"], facts["amount_paid"]}
    if rogue:
        errors.append(f"Draft contains unexpected number(s): {sorted(rogue)}")

    # 2. Banned language
    low = text.lower()
    for pat in BANNED_PATTERNS:
        if re.search(pat, low):
            errors.append(f"Contains banned/threatening phrase matching /{pat}/")

    # 3. Required elements
    first = facts["name"].split()[0].lower()
    if first not in low:
        errors.append("Borrower's first name is missing.")
    if "opt out" not in low and "stop" not in low:
        errors.append("Opt-out mechanism is missing.")

    return (len(errors) == 0), errors


def fallback_template(facts: dict) -> str:
    """Deterministic, always-compliant reminder. Used when the LLM draft fails."""
    first = facts["name"].split()[0]
    if facts["bucket"] == "pre_due":
        lead = (f"This is a friendly reminder that your {facts['product']} "
                f"payment of {facts['outstanding_str']} is due on {facts['due_date_str']}.")
    elif facts["status"] == "partial":
        lead = (f"Thank you for your payment so far. A balance of "
                f"{facts['outstanding_str']} on your {facts['product']} remains, "
                f"which was due on {facts['due_date_str']}.")
    else:
        lead = (f"We wanted to remind you that your {facts['product']} payment of "
                f"{facts['outstanding_str']}, due on {facts['due_date_str']}, is currently outstanding.")
    return (f"Hi {first},\n\n{lead} If you have any questions or would like to "
            f"discuss payment options, we're happy to help.\n\n{OPT_OUT_LINE}")


@traceable(name="compose_reminder")
def draft_reminder(row, *, retry_on_fail: bool = True) -> Draft:
    """
    Full drafting pipeline: facts -> LLM prose -> validate -> pass or fallback.
    Fixed control flow; the LLM is one confined step.
    """
    # No money is owed -> a reminder would be nonsensical (and, for a paid account,
    # harassment). Refuse before any generation. Covers all callers, not just the agent.
    if row["status"] == "paid" or int(row["outstanding"]) <= 0:
        return Draft(str(row["account_id"]),
                     "This account is fully paid — nothing is outstanding, so no "
                     "reminder is needed.",
                     source="not_needed", passed_validation=True,
                     email=row["borrower_email"])

    facts = account_facts(row)
    text = text_call(DRAFT_SYSTEM, [{"role": "user", "content": _draft_prompt(facts)}],
                     label="draft")
    ok, errors = validate_draft(text, facts)

    if not ok and retry_on_fail:
        # One retry, telling the model exactly what failed.
        retry_msg = (_draft_prompt(facts) +
                     f"\n\nYour previous draft failed these checks: {errors}. Fix them.")
        text = text_call(DRAFT_SYSTEM, [{"role": "user", "content": retry_msg}],
                         label="draft_retry")
        ok, errors = validate_draft(text, facts)

    if ok:
        return Draft(facts["account_id"], text, "llm", True, email=facts["email"])
    # Fallback is compliant by construction.
    return Draft(facts["account_id"], fallback_template(facts),
                 "fallback_template", True, validation_errors=errors,
                 email=facts["email"])
