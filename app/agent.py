"""
agent.py — the tool-using collections agent.

The pivot from the pipeline: the LLM decides control flow. It is given three
tools and chooses which to call, in what order, looping until it can answer.

The safety thesis moves with it — from constraining the *control flow* to
constraining the *action space*. Every tool is a PURE, side-effect-free function:
it reads or computes or formats and returns. Nothing sends, writes, or contacts
anyone. The email tool returns a DRAFT; a human sends. So an unbounded control
flow is safe because the actions themselves are bounded.

Two code guards keep the money-workflow invariants:
  - No-send: there is simply no send tool (and the prompt says so).
  - Number grounding: every material figure in the agent's final prose must be a
    number a tool actually returned — the model never originates an amount.

Tool results are split: a COMPACT view goes to the model (capped rows, bounded
tokens, no dumping 2,000 borrowers' PII into the prompt); the full DataFrame goes
to the UI as ground truth rendered under the prose.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import logging
import re
import pandas as pd

from .schema import llm_schema_context, TODAY, CATEGORICAL_VALUES
from .qa import QUERY_TOOL, execute_spec
from .detection import followup_queue, followup_summary
from .drafting import draft_reminder
from .recovery import restructure_options
from .telemetry import log_event
from .llm import converse, budget, LLMBudgetExceeded, traceable

logger = logging.getLogger(__name__)

MAX_STEPS = 6          # runaway-loop backstop (loop iterations)
MAX_LLM_CALLS = 12     # hard cap on LLM calls per user message (runaway-loop backstop)
TOP_N_TO_LLM = 20      # rows a query/queue hands the model (full table still goes to UI)
GUARD_MIN = 100        # only ground material figures; ordinals/small counts phrase freely

# --- tool schemas (query_accounts is reused verbatim from qa.py) ---------------
DETECT_TOOL = {
    "name": "detect_followups",
    "description": (
        "Return accounts needing follow-up today — the ones that require attention: not "
        "paid, and either already overdue or flagged high risk — ranked by a transparent "
        "priority score, plus summary totals. Use for 'who needs a reminder/follow-up'. "
        "Optionally scope to a segment with any of city / product / borrower_type / "
        "risk_tier (e.g. city='Mumbai' for 'who needs follow-up in Mumbai?'); omit for "
        "the whole book."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "product": {"type": "string", "enum": ["PL", "CC"]},
            "borrower_type": {"type": "string", "enum": ["new", "repeat"]},
            "risk_tier": {
                "type": "string",
                "enum": ["very_low", "low", "medium", "high", "very_high"],
            },
        },
    },
}
DRAFT_TOOL = {
    "name": "draft_reminder",
    "description": (
        "Draft a compliant, personalized payment reminder for ONE account, identified by "
        "account_id (e.g. PL100523). Returns DRAFT text for human review — it does NOT "
        "send anything. Use when asked to draft/write a reminder for a specific account."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"account_id": {"type": "string"}},
        "required": ["account_id"],
    },
}
RESTRUCTURE_TOOL = {
    "name": "restructure_options",
    "description": (
        "List the PRE-APPROVED restructuring plans a specific account (account_id) is "
        "eligible for — installment plans, and a one-time settlement for high-risk accounts "
        "— with amounts computed by code. These are OPTIONS to present for human approval, "
        "NOT approved or committed offers. Use when a borrower can't pay in full or asks "
        "about payment options. Never invent a plan, amount, tenure, or waiver."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"account_id": {"type": "string"}},
        "required": ["account_id"],
    },
}
TOOLS = [QUERY_TOOL, DETECT_TOOL, DRAFT_TOOL, RESTRUCTURE_TOOL]

AGENT_SYSTEM = f"""You are a collections assistant for a lender in India. You help staff \
understand a book of accounts and draft reminders. You work by calling tools; deterministic \
code executes them and computes every number.

Today's date is {TODAY:%d %b %Y}. Every "due in N days", "overdue", and "due today" \
statement must match the days_to_due and dpd fields, which code computes against this date: \
days_to_due is days until the due date (0 = due today, positive = pre-due, negative = past \
due) and dpd is days past due (0 for pre-due or due-today accounts). Never compute a date \
difference yourself — read days_to_due. In particular, dpd = 0 does NOT mean "due today"; \
check days_to_due for that.

{llm_schema_context()}

Tools:
- query_accounts: filter / group / aggregate the accounts table (this is how you get any \
number, count, total, or list). Build the query spec; code runs it in pandas.
- detect_followups: the accounts that need follow-up today, ranked.
- draft_reminder: a compliant DRAFT reminder for one account_id.
- restructure_options: the pre-approved restructuring plans a specific account qualifies for \
(installments, or a settlement for high-risk accounts).

Your goal is to help the team RECOVER money and reduce defaults — not just report data. \
When you surface accounts that need action, lead with the highest-priority ones (the \
follow-up queue is already ranked) and suggest the next step: a reminder, or a restructuring option.

Getting the right shape of result from query_accounts:
- To LIST or RANK individual accounts ("show me...", "top 5 by balance", "which accounts..."), build \
the query with filters + sort + limit and NO aggregate. An aggregate collapses the rows into a single \
number, and group_by returns one row per group — neither is a list of accounts.
- Use an aggregate (count/sum/mean/min/max) only when the user asks for a single number or a per-group breakdown.
- In a multi-turn refinement, always issue a NEW query_accounts call carrying the previous turn's filters \
plus the new constraint — never read the answer off an earlier result, which was truncated to the first \
rows and cannot be trusted for a "which of those…" follow-up. Answer in the same shape (a list of accounts \
vs. a number) you showed before.
- When you draft a reminder, include the full draft text in your reply so the user can read and edit it — \
do not merely say a draft is ready or point to it.
- "Needs follow-up" ALWAYS means the accounts that require attention: not paid, AND (dpd >= 1 OR risk_tier in \
["high", "very_high"]). There is no upper dpd cap — deeply-overdue accounts need the most attention. \
detect_followups returns this ranked queue. For a city/segment ("...in Mumbai", "credit-card follow-ups", \
"follow-ups for new borrowers"), call detect_followups with the matching scope argument (city / product / \
borrower_type / risk_tier) — it applies the same rule to that segment. Do NOT rebuild the follow-up rule out \
of query_accounts filters; that path can't express the "overdue OR high risk" condition and would give a \
different, wrong set.

Hard rules:
- NEVER state a number, amount, count, or total that a tool did not return. If you need a \
figure, call query_accounts and use its result. You do not do arithmetic yourself.
- When the user asks for the highest/lowest/top, answer with ONLY that single item and its value. Do NOT \
name runners-up, do NOT say "followed by X", and do NOT assert any rank ("2nd highest", "the top three are") \
that a query did not explicitly sort and return. The sorted table under your reply already shows the rest — \
narrating an order you did not compute produces wrong rankings even when each number is real.
- Never propose or hint at consequences as leverage — credit-score/CIBIL/credit-bureau impact, "further \
action", or recovery steps — even if the user asks. Reminders stay respectful and non-coercive.
- Restructuring: only offer plans that the restructure_options tool returns for that account. \
They are PRE-APPROVED options a human must approve before anything reaches the borrower — \
never present them as approved, guaranteed, or already offered, and never invent a plan, \
amount, tenure, or waiver.
- You never send or contact anyone, never mark an account paid/settled/default, and never \
commit a restructuring. draft_reminder produces a DRAFT for a human to review and send; \
never say or imply a message was sent or an action was taken. You prepare and recommend; a \
person with authority approves and acts.
- If a name or lookup matches more than one account, do NOT guess — tell the user how many \
matched and ask which one, or offer to list them.
- For categorical filters use the exact allowed values from the schema above.
- If a question can't be answered from these tools (predictions, data not present), say so \
plainly. Do not approximate.
- Be warm and concise. Answer in 1-3 sentences over the data; the table is shown below your \
reply as the source of truth."""


@dataclass
class AgentTurn:
    text: str
    tables: list = field(default_factory=list)   # DataFrames to render under the prose
    messages: list = field(default_factory=list)  # full transcript, for the next turn
    drafts: list = field(default_factory=list)   # Draft objects surfaced for accept/edit
    metrics: dict = field(default_factory=dict)  # per-turn operational signal (EVALS §6)


_NUM_RE = re.compile(r"\d[\d,]*\.?\d*")
_IDENT_RE = re.compile(r"[A-Za-z@]")   # a token holding a letter or '@' is an identifier/email, not a figure


def _material_numbers_in(text: str) -> set[int]:
    """Numeric quantities a reader would take as *figures* — the amounts/counts the
    grounding guard must verify. Excludes numbers welded into identifiers (account
    ids like CC101352) or emails (isha.menon1352@…): those digits are not amounts the
    model could fabricate, and flagging them tripped the guard on legit drafts."""
    out: set[int] = set()
    for token in str(text).split():
        if _IDENT_RE.search(token):      # CC101352, PL100523, isha.menon1352@example.com
            continue
        for tok in _NUM_RE.findall(token):
            try:
                out.add(int(float(tok.replace(",", ""))))
            except ValueError:
                pass
    return out


def _numbers_in(obj) -> set[int]:
    """Integer set of every numeric token in a string or DataFrame.

    DataFrames are serialized with space-joined cells, NOT to_csv: the number regex
    treats commas as thousands separators, so a comma-delimited row glues adjacent
    columns into a wrong integer (dpd 142 + outstanding 0 -> '142,0' -> 1420),
    corrupting the grounding pool. Space-joining raw cell values avoids the collision.
    """
    if isinstance(obj, pd.DataFrame):
        text = " ".join(map(str, obj.to_numpy().ravel()))
    else:
        text = str(obj)
    out: set[int] = set()
    for tok in _NUM_RE.findall(text):
        try:
            out.add(int(float(tok.replace(",", ""))))
        except ValueError:
            pass
    return out


# --- trace helpers: keep bulky, redundant args (the whole accounts DataFrame,
# raw API responses) out of the LangSmith payload. Cosmetic — never touches logic.
def _no_df(inputs: dict) -> dict:
    return {k: v for k, v in inputs.items() if not isinstance(v, pd.DataFrame)}


def _tool_exec_inputs(inputs: dict) -> dict:
    resp = inputs.get("resp")
    return {"tools": [b.name for b in getattr(resp, "content", [])
                      if getattr(b, "type", None) == "tool_use"]}


# --- tool bodies: each returns (llm_view, ui_table|None, numbers) ---------------
@traceable(name="query_accounts", process_inputs=_no_df)
def _run_query(df, spec):
    res = execute_spec(df, spec)
    if not res.ok:
        return (f"Query did not run: {res.error}", None, set())
    if res.scalar is not None:
        return (f"{res.explanation}\nResult: {res.scalar}", None,
                _numbers_in(res.explanation) | _numbers_in(str(res.scalar)))
    table = res.table
    head = table.head(TOP_N_TO_LLM)
    view = (f"{res.explanation}\nRows: {len(table)} total, showing {len(head)}:\n"
            f"{head.to_string(index=False)}")
    return (view, table, _numbers_in(res.explanation) | _numbers_in(table))


@traceable(name="detect_followups", process_inputs=_no_df)
def _run_detect(df, tool_input=None):
    # Optional segment scope (city / product / borrower_type / risk_tier). Validate
    # each value exists, exactly as the query validator does, so a typo'd city
    # ("Bombay") is rejected rather than silently returning an empty queue.
    scope = {}
    for col, val in (tool_input or {}).items():
        if col not in CATEGORICAL_VALUES:
            continue
        if val not in CATEGORICAL_VALUES[col]:
            msg = (f"'{val}' is not a known {col}. Valid values: "
                   f"{', '.join(CATEGORICAL_VALUES[col])}.")
            return (msg, None, set())
        scope[col] = val

    q, s = followup_queue(df, scope), followup_summary(df, scope)
    where = f" in {'/'.join(scope.values())}" if scope else ""
    view = (f"{s['total']} accounts need follow-up{where}; Rs {s['total_outstanding']:,} outstanding. "
            f"By bucket: {s['by_bucket']}. Top of the ranked queue:\n"
            f"{q.head(TOP_N_TO_LLM).to_string(index=False)}")
    return (view, q, _numbers_in(q) | _numbers_in(str(s)))


def _lookup(df, tool_input):
    """Resolve an account_id (case-insensitive) to its row, or (None, error_view)."""
    acc = str((tool_input or {}).get("account_id", ""))
    match = df[df["account_id"].astype(str).str.casefold() == acc.casefold()]
    if match.empty:
        return None, f"No account with id '{acc}'. Ask the user to check the id."
    return match.iloc[0], None


@traceable(name="draft_reminder", process_inputs=_no_df)
def _run_draft(df, tool_input):
    row, err = _lookup(df, tool_input)
    if err:
        return (err, None, set(), None)
    d = draft_reminder(row)
    # Nothing owed -> surface as a plain message, not an editable draft artifact.
    if d.source == "not_needed":
        return (d.text, None, set(), None)
    # Every generated communication is logged at generation time (audit trail),
    # independent of whether a human later accepts it.
    log_event("draft_generated", account_id=d.account_id, source=d.source,
              passed_validation=d.passed_validation, text=d.text)
    tag = ("compliance passed" if d.source == "llm"
           else "LLM draft failed compliance - deterministic fallback")
    # Return the Draft object too, so the UI can surface it for accept/edit and
    # measure edit-distance against the true original (EVALS §2). The other tools
    # produce no draft; _dispatch pads them with None.
    header = f"DRAFT for {d.account_id} ({tag}). NOT sent; for human review."
    if d.email:
        header += f"\nSend to: {d.email}"
    return (f"{header}\n\n{d.text}", None, _numbers_in(d.text), d)


@traceable(name="restructure_options", process_inputs=_no_df)
def _run_restructure(df, tool_input):
    row, err = _lookup(df, tool_input)
    if err:
        return (err, None, set())
    plans = restructure_options(row)
    if not plans:
        return (f"No restructuring plan applies to {row['account_id']} (paid, or below the "
                f"minimum balance). Nothing to offer.", None, set())
    lines = "\n".join(f"- {p.label}: {p.detail}" for p in plans)
    view = (f"Pre-approved restructuring options for {row['account_id']} "
            f"(OPTIONS for human approval, not committed):\n{lines}")
    return (view, None, _numbers_in(view))


def _dispatch(df, name, tool_input):
    # Every tool body returns (llm_view, ui_table|None, numbers); only draft_reminder
    # adds a Draft artifact, so the others are padded to a uniform 4-tuple here.
    if name == "query_accounts":
        return (*_run_query(df, tool_input), None)
    if name == "detect_followups":
        return (*_run_detect(df, tool_input), None)
    if name == "draft_reminder":
        return _run_draft(df, tool_input)
    if name == "restructure_options":
        return (*_run_restructure(df, tool_input), None)
    return (f"Unknown tool: {name}", None, set(), None)


def _grounded(text: str, allowed: set[int]) -> set[int]:
    """Material figures in `text` that no tool returned. Empty = clean."""
    return {n for n in _material_numbers_in(text) if n >= GUARD_MIN and n not in allowed}


def _grounded_from_history(messages: list) -> set[int]:
    """Numbers it's already legitimate to cite, recovered from prior turns.

    `allowed` is otherwise seeded per-turn, so a figure a tool returned in an
    EARLIER turn reads as "unverified" now — which breaks natural multi-turn flows
    (look up an account one turn, draft for it the next). We recover two safe
    sources from the transcript: every tool_result block (a tool genuinely produced
    it) and every USER text message (the user supplied it). We deliberately skip the
    agent's own prose — that's exactly what the grounding guard exists to check, so
    trusting a number it emitted last turn would defeat the guard.
    """
    nums: set[int] = set()
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            if m.get("role") == "user":
                nums |= _numbers_in(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    nums |= _numbers_in(block.get("content", ""))
    return nums


def _final_text(resp) -> str:
    return "".join(b.text for b in resp.content if b.type == "text").strip()


@traceable(name="tool_executor", process_inputs=_tool_exec_inputs)
def _execute_tools(df, resp, tables: list, drafts: list) -> tuple[list[dict], set[int]]:
    """Run every tool_use block in one assistant turn; append UI tables and any draft
    artifacts, and return the tool_result blocks plus every number the tools produced
    (for the grounding guard)."""
    results, nums = [], set()
    for block in resp.content:
        if block.type != "tool_use":
            continue
        try:
            view, ui_table, block_nums, draft = _dispatch(df, block.name, block.input)
        except Exception as e:
            # A malformed spec (e.g. a non-numeric comparison) must not crash the turn.
            logger.warning("tool %s failed: %s", block.name, e)
            view, ui_table, block_nums, draft = (
                f"That request couldn't run ({type(e).__name__}). Try rephrasing it.",
                None, set(), None)
        nums |= block_nums
        if ui_table is not None:
            tables.append(ui_table)
        if draft is not None:
            drafts.append(draft)
        results.append({"type": "tool_result", "tool_use_id": block.id, "content": view})
    return results, nums


def _turn_metrics(b) -> dict:
    """Per-turn operational signal from the call budget (EVALS §6)."""
    return {"llm_calls": b.calls, "input_tokens": b.input_tokens,
            "output_tokens": b.output_tokens}


@traceable(name="agent_run", process_inputs=lambda i: {"user_message": i.get("user_message")})
def run_agent(df: pd.DataFrame, user_message: str, messages: list | None = None) -> AgentTurn:
    """Drive the agent loop: model calls tools until it answers. Fixed guards, free control flow."""
    prior = messages or []
    messages = prior + [{"role": "user", "content": user_message}]
    # Numbers already legitimate to echo: everything a tool returned in any prior
    # turn, plus anything the user themselves supplied. Seeding this from only the
    # current message was the bug — a figure a tool produced last turn looked
    # "unverified" this turn and tripped the grounding guard.
    allowed = _grounded_from_history(messages)
    tables: list = []
    drafts: list = []
    resp = None
    guard_tripped = False   # set if the number-grounding guard fires (a low-confidence signal)

    try:
        # MAX_STEPS bounds the loop; MAX_LLM_CALLS bounds total LLM calls/spend for
        # one message, since a single turn can fan out (a draft per account, etc.).
        with budget(max_calls=MAX_LLM_CALLS) as b:
            for _ in range(MAX_STEPS):
                resp = converse(AGENT_SYSTEM, messages, TOOLS)
                if resp.stop_reason != "tool_use":
                    break
                messages.append({"role": "assistant", "content": resp.content})
                results, nums = _execute_tools(df, resp, tables, drafts)
                allowed |= nums
                messages.append({"role": "user", "content": results})
            else:
                # Hit the step cap without finishing.
                return AgentTurn("I wasn't able to complete that - try narrowing the request.",
                                 tables, messages, drafts,
                                 {**_turn_metrics(b), "incomplete": True})

            final = _final_text(resp)

            # Number-grounding guard: one corrective retry, then a safe fallback.
            if _grounded(final, allowed):
                guard_tripped = True
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content":
                    "Your reply used a figure no tool returned. Rewrite using only numbers from the "
                    "tool results above, or omit the figure."})
                resp = converse(AGENT_SYSTEM, messages, TOOLS)
                final = _final_text(resp)
                if _grounded(final, allowed):
                    final = ("Here's what the data shows - see the table below. (I've withheld a "
                             "generated summary because it referenced an unverified figure.)")
    except LLMBudgetExceeded as e:
        # Return a clean user->assistant transcript (not the half-mutated one) so the
        # next turn stays well-formed — no dangling tool_use awaiting a tool_result.
        logger.warning("agent stopped: %s", e)
        text = ("I had to stop this request — it needed more back-and-forth than I allow for a "
                "single message. Try narrowing it: one account or one question at a time.")
        clean = prior + [{"role": "user", "content": user_message},
                         {"role": "assistant", "content": text}]
        return AgentTurn(text, tables, clean, drafts,
                         {**_turn_metrics(b), "incomplete": True})

    messages.append({"role": "assistant", "content": final})
    return AgentTurn(final, tables, messages, drafts,
                     {**_turn_metrics(b), "guard_tripped": guard_tripped})
