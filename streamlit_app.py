"""
streamlit_app.py — single chat interface over the tool-using agent.

The user types in one box. Behind it, the agent (app/agent.py) decides which of
its three pure tools to call and loops until it can answer. The LLM orchestrates;
code owns every number and every action. Nothing is ever sent — draft_reminder
produces a draft for human review.

The UI also captures ONLINE metrics (EVALS.md §2, §6, §7): thumbs up/down, draft
accept/edit-distance, escalation (self-serve counter), and per-turn latency/tokens.
Every signal is appended to the telemetry log via app/telemetry.log_event.

Run locally:  streamlit run streamlit_app.py
Requires ANTHROPIC_API_KEY in the environment (or a .env file).
"""

import difflib
import logging
import os
import time
import uuid
import streamlit as st

# Load .env if present (local dev convenience; on a host, set the secret instead).
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# On Streamlit Community Cloud there is no .env — the key lives in st.secrets.
# Mirror top-level secrets into os.environ so the rest of the app (which reads
# os.environ) behaves identically on the host and locally. Guarded: st.secrets
# raises when no secrets file exists, which is the normal local-dev case.
try:
    for _key in ("ANTHROPIC_API_KEY", "LANGSMITH_API_KEY", "LANGSMITH_TRACING",
                 "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"):
        if _key in st.secrets and not os.environ.get(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass  # no secrets.toml present (local dev) — nothing to mirror

from app.data import load_accounts
from app.detection import followup_queue
from app.agent import run_agent
from app.llm import traceable
from app.confidence import score_confidence, log_to_langsmith, current_run_id
from app.telemetry import log_event

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="Collections Assistant", page_icon="•", layout="centered")


@st.cache_data
def get_data():
    return load_accounts()


df = get_data()

st.title("Collections assistant")
st.caption(
    "Ask about accounts, see who needs follow-up, or draft a reminder. An agent picks "
    "the right tool; numbers are computed by code, not generated, and nothing is ever "
    "sent — drafts are for review."
)

# --- session state ---------------------------------------------------------
for k, v in {"history": [], "agent_messages": [], "rated": {}, "accepted": {}}.items():
    st.session_state.setdefault(k, v)
# One stable id per browser session — lets a downstream job stitch a turn stream
# back together (multi-turn convergence, EVALS §2).
st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])
SID = st.session_state.session_id


def _edit_distance(a: str, b: str) -> int:
    """Character ops to turn the model's draft `a` into the accepted text `b`.
    0 == accepted verbatim. Whitespace-normalized so a stray newline isn't an edit."""
    a, b = " ".join(a.split()), " ".join(b.split())
    ops = difflib.SequenceMatcher(None, a, b).get_opcodes()
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")


def render_drafts(idx: int, drafts: list):
    """Editable draft surface. Accepting logs edit-distance vs the true original
    (EVALS §2 draft acceptance) — 'accept' records a decision, it never sends."""
    accepted = st.session_state.accepted
    for j, d in enumerate(drafts):
        akey = f"{idx}_{j}"
        st.caption(f"Draft for {d.account_id} — review, edit, then mark ready. Nothing is sent.")
        if getattr(d, "email", ""):
            st.caption(f"📧 Send to: {d.email}")
        edited = st.text_area("Reminder draft", value=d.text, key=f"draft_{akey}", height=180,
                              disabled=akey in accepted)
        if st.button("Mark ready for a human to send", key=f"acc_{akey}",
                     disabled=akey in accepted):
            dist = _edit_distance(d.text, edited)
            accepted[akey] = dist
            log_event("draft", session_id=SID, turn=idx, account_id=d.account_id,
                      source=d.source,                       # "llm" or "fallback_template"
                      original_len=len(d.text), edited_len=len(edited),
                      edit_distance=dist, accepted_verbatim=(dist == 0))
            st.toast("Marked ready for a human to send." if dist == 0
                     else f"Marked ready ({dist} char edits logged).")
        if akey in accepted:
            d0 = accepted[akey]
            st.caption("✓ Accepted verbatim." if d0 == 0 else f"✓ Accepted with {d0} edits.")


def render_assistant_extras(idx: int, turn: dict):
    """Online-metric capture under an assistant turn: thumbs feedback + escalation
    (EVALS §7 feedback/bug reports, §2 self-serve vs escalation)."""
    rated = st.session_state.rated
    q, a = turn.get("question", ""), turn["content"]
    c1, c2, c3 = st.columns([1, 1, 10])
    if c1.button("👍", key=f"up_{idx}", disabled=idx in rated):
        rated[idx] = "up"
        log_event("feedback", session_id=SID, turn=idx, rating="up", question=q, answer=a[:500])
    if c2.button("👎", key=f"down_{idx}", disabled=idx in rated):
        rated[idx] = "down"
        log_event("feedback", session_id=SID, turn=idx, rating="down", question=q, answer=a[:500])
    if c3.button("Escalate to BI", key=f"esc_{idx}"):
        log_event("escalation", session_id=SID, turn=idx, question=q)
        st.toast("Logged and routed to the BI queue (demo).")
    if idx in rated:
        c3.caption(f"You rated this: {rated[idx]}")


def _for_display(t):
    """Render date columns as plain dates — no 00:00:00. Display only; internal
    math stays on datetime64."""
    t = t.copy()
    for col in t.select_dtypes(include=["datetime", "datetimetz"]).columns:
        t[col] = t[col].dt.strftime("%d %b %Y")
    return t


def render_turn(idx: int, turn: dict):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        for t in turn.get("tables", []):
            st.dataframe(_for_display(t), use_container_width=True, hide_index=True)
        if turn["role"] == "assistant":
            render_drafts(idx, turn.get("drafts", []))
            render_assistant_extras(idx, turn)


# Replay display history (renders the capture controls for every past turn).
for i, turn in enumerate(st.session_state.history):
    render_turn(i, turn)


@traceable(name="agent_turn", run_type="chain")
def run_turn(message: str):
    """Run the agent for one user message. Wrapped in @traceable so the whole turn is
    one LangSmith run; returns (turn, run_id) so the confidence score can be attached
    to THIS run as feedback AFTER the answer is on screen — keeping the judge off the
    response's critical path (the user never waits on a score they don't see)."""
    turn = run_agent(df, message, st.session_state.agent_messages)
    st.session_state.agent_messages = turn.messages
    return turn, current_run_id()


if prompt := st.chat_input("Ask a question, or type 'who needs follow-up?'"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    idx = len(st.session_state.history)          # index this assistant turn will occupy
    t0 = time.perf_counter()
    turn = run_id = None
    with st.chat_message("assistant"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            content = ("**No API key set.** The assistant needs `ANTHROPIC_API_KEY` in the "
                       "environment. The follow-up queue below works without it.")
            tables, drafts, metrics = [followup_queue(df).head(20)], [], {}
        else:
            with st.spinner("Working…"):
                turn, run_id = run_turn(prompt)
            content, tables, drafts, metrics = turn.text, turn.tables, turn.drafts, turn.metrics
        st.markdown(content)                      # answer on screen BEFORE the judge runs
        for t in tables:
            st.dataframe(_for_display(t), use_container_width=True, hide_index=True)
        assistant_turn = {"role": "assistant", "content": content, "tables": tables,
                          "drafts": drafts, "question": prompt}
        render_drafts(idx, drafts)
        render_assistant_extras(idx, assistant_turn)
    latency = round(time.perf_counter() - t0, 2)   # answer latency — excludes the judge
    st.session_state.history.append(assistant_turn)

    # Online LLM-as-judge runs AFTER the answer is rendered — off the user's critical
    # path (the score isn't shown; it's harvested offline). Attach it to this turn's
    # LangSmith run and to the telemetry log; filter either on `confidence < threshold`
    # to harvest low-confidence turns for prompt fixes and the eval set.
    conf = score_confidence(prompt, turn) if turn is not None else None
    if conf is not None:
        log_to_langsmith(conf, run_id=run_id)
    log_event("turn", session_id=SID, turn=idx, question=prompt,
              latency_s=latency, n_tables=len(tables), n_drafts=len(drafts),
              confidence=(conf.score if conf else None),
              confidence_bucket=(conf.bucket if conf else None),
              confidence_reason=(conf.reason if conf else None),
              confidence_floors=(conf.floors if conf else []),
              **metrics)
