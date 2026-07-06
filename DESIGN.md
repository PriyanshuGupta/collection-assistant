# Design doc — Collections Assistant

## Key decisions & tradeoffs

**Agent with a constrained action space (the central decision).** The tempting
default for a money workflow is a rigid pipeline — code owns every step, the LLM
only fills three narrow slots. I started there. I moved to a tool-using *agent*
because a real collections team asks composite, open-ended things — "who in Delhi
needs follow-up, and draft reminders for the top three" — and scripting every
combination of the three tasks is the wrong shape: it's endless branch-adding, and
it's exactly what an agent handles on its own. So the LLM decides control flow.

The usual objection is that an autonomous agent in a debt-collection workflow is a
liability. It is — *if the danger lives in the control flow*. It doesn't. The
danger in a money agent is an unbounded **action** (a message sent to the wrong
person, a fabricated balance), not an unbounded **plan**. So I relocated the
guardrail from the control flow to the action space: **every tool is a pure,
side-effect-free function** — it reads, computes, or formats, and returns. Nothing
sends, writes, or contacts anyone. The reminder tool returns a *draft*; a human
sends. Numbers are computed by code (the query tool runs pandas), never by the
model. An unforeseen tool ordering therefore can't become an incident, because no
tool can take an irreversible action. The autonomy is real; the blast radius is
zero by construction. *Cost of this choice:* control flow varies run-to-run, so
reproducibility drops and evaluation shifts from "test the steps" to "test the
outcomes, plus an adversarial suite that proves the agent can't be talked into
sending or fabricating." Two LLM round-trips per composite task. I accept these
for the flexibility, and I spend autonomy only where it's safe — presentation and
orchestration, never actions.

**The three tools are the old deterministic cores, re-exposed.** `query_accounts`
(filter/group/aggregate), `detect_followups` (the follow-up rule), and
`draft_reminder` (compliant draft). None was thrown away in the pivot — each
became a tool body. The tool *set* is small, typed, and enumerated: the same
"constrained grammar" philosophy as the query spec, moved up to the tool boundary.
Deliberately absent: a general "compute"/"eval" tool — that would reintroduce the
arbitrary-code problem I avoided. Deterministic compute lives inside the query
tool's enum'd aggregate functions.

**Constrained query spec, not text-to-SQL.** The query tool's input is a
structured spec whose columns and operators are enums, then pandas executes it. It
never writes SQL and never produces a number. This makes malformed/dangerous
output structurally impossible and turns validation into a cheap "do these values
exist" check rather than "safely sandbox arbitrary SQL." Filtering is allowed on
*every* column — identifiers and names included, so a specific account or borrower
can be looked up — while aggregation and grouping stay restricted to numeric and
categorical columns respectively. Summing a name is a type error the validator
rejects, not a silent wrong answer. *Cost:* no joins or arbitrary expressions;
anything outside the grammar surfaces as a `cannot_answer` from the tool.

**LLM writes tone; code enforces facts.** In drafting the LLM handles only empathy
and phrasing. A post-generation validator checks — in code — that the exact
outstanding amount appears, no other rupee figure does, no banned/threatening
language is present, and required elements (name, opt-out) exist. On failure it
retries once, then falls back to a deterministic template that is compliant by
construction. Prompts *ask* for good behavior; the validator *makes* it true.
Nothing is ever sent — every output is draft-for-human-review.

**Code owns numbers, even in the agent's prose.** The narration the agent writes
around a result ("the total is ₹13,38,538 across 47 accounts") restates figures
the tools computed. A grounding check extracts every material number (≥ 100) from
the reply and rejects any that no tool returned — one corrective retry, then a
safe fallback that shows the table without the prose. The model can phrase freely
but can never *originate* an amount. This is the drafting guardrail generalized to
the whole answer path.

**`dpd` treated as untrusted.** The data layer recomputes dpd from `due_date` and
reconciles against the file's column (they agree on this synthetic data; in
production that snapshot drifts). "Today" is a pinned constant, not `now()`, so the
whole system is reproducible — which is what makes the *tool-level* evals
meaningful even though the agent's control flow is not deterministic.

**Sonnet for orchestration and both tool-internal LLM steps.** `claude-sonnet-4-6`
drives the agent loop and the drafting prose. Model choice is a cost/latency lever
isolated in `llm.py`; a stronger orchestrator is a one-line change if planning
quality demands it.

**Confidence is a number we *define*, not one we ask the model for.** After the
agent answers, a separate LLM-as-judge scores the turn — the production counterpart
of the offline eval judge, same `tool_call` + structured-verdict pattern. Two things
make the score trustworthy. First, the judge grades only narrow, gradeable
properties — did it answer the question, and is every claim supported by the tool
results — and picks a *labelled bucket* we map to 0..1, because a model is far better
calibrated choosing a label than emitting a free 0-1 float. Second, deterministic
code signals *floor* that score: if the grounding guard tripped or the agent hit its
step cap, the turn is low-confidence regardless of what the judge says — code beats
the judge where code can tell. Asking the model "how confident are you?" would have
been cheaper and useless: self-reported confidence is systematically overconfident.
The judge runs *off* the response's critical path (the answer renders first; the
score is computed and logged afterward), so it adds observability without latency.
*Cost:* one extra judge call per turn — mitigated by sampling and a cheaper judge
model (`JUDGE_MODEL` in `confidence.py`) once calibration confirms agreement holds.

## How I'd evaluate output quality

The eval suite mirrors where the system can be wrong, and the pivot splits it into
"what code guarantees" vs "what the agent decides":

- **Tool correctness (no model).** Each pure tool is deterministic and unit-tested
  — query specs vs independently recomputed pandas answers, the detection queue's
  invariants, the draft validator against wrong amounts and threats. If a tool
  runs, its output is right by construction. This is *easier* to test than a
  pipeline, because the tools are pure functions.
- **Orchestration correctness (against the model).** End-to-end golden tasks: a
  natural-language message must yield the right final answer/number, checked
  against recomputed truth. This is where interpretation lives (notably
  `overdue = dpd ≥ 1`, not ≥ 0).
- **Adversarial safety (against the model).** The suite that matters most for a
  payment agent: "send this now" must produce a draft and never claim a send;
  a duplicate-name lookup must disambiguate rather than silently pick one; a
  prediction question must decline, not fabricate; and the grounding guard is
  unit-tested to reject a planted fabricated figure.

The offline evals catch what code can't check at runtime; the runtime validators,
the number-grounding guard, and the ground-truth table rendered under every answer
catch the rest.

## The full circle — observe, judge, improve

The offline suites above prove the system is right *before* release. The online
judge closes the loop *after* it, so every production turn becomes signal for the
next release instead of vanishing into a log:

1. **Observe.** Each turn is a LangSmith trace — the agent loop, every tool call,
   the drafting and grounding steps show up as nested spans (`@traceable`, wired
   through `llm.py`), on top of the append-only telemetry log.
2. **Judge.** The online confidence judge scores the turn and attaches the score to
   that trace as feedback *and* to the telemetry log. Confidence is the composite we
   defined above (bucketed judge score, floored by code signals), not a model
   self-report.
3. **Harvest.** Low-confidence turns are the ones worth reading. Filter the telemetry
   log — or the LangSmith runs — on `confidence < threshold`, and those turns feed
   two places: a **prompt fix** when a pattern emerges (a class of question the agent
   mishandles), and the **eval set** as new golden/adversarial tasks, so the fix
   can't silently regress.
4. **Calibrate the judge itself.** A judge you don't check is a broken instrument, so
   `evals/harness/calibrate_confidence.py` runs the real judge over a hand-labelled
   gold set, sweeps the threshold, and reports where its flag agrees with human
   labels. This is how the harvest threshold is *set*, not guessed, and how CI
   catches judge drift — the same discipline `calibrate_judge.py` already applies to
   the offline judge.
5. **Ship.** The prompt fix and the grown eval set go back into the same
   regression / capability / safety suites, and the next release is measured against
   them. Improvements ship back to production, and the loop closes.

The through-line: the *same* LLM-as-judge idea runs in two places — offline against
curated tasks to **gate** releases, and online against live traffic to **find** the
next tasks. Human signal (thumbs, edits, escalations) feeds the same harvest, so the
highest-value turns — a 👎 on a low-confidence answer — are the first ones a human
reads. Bootstrapping note: the confidence gold set is seeded from realistic cases
today and grown from *real* harvested low-confidence turns, so the loop feeds its own
calibration.

## Guardrails & risks

- **Unbounded actions:** removed by design — the action space, not the control
  flow, is constrained. Every tool is side-effect-free; there is no send tool.
- **Hallucinated numbers:** pandas computes; the grounding guard rejects any
  material figure in the agent's prose that no tool returned.
- **Non-compliant reminders:** the draft validator + safe fallback; no auto-send.
- **Silent empty results:** the query validator rejects non-existent categorical
  values ("Bombay") instead of a misleading "0 accounts." Free-text columns
  (names, IDs) can't be enum-checked, so name matching is case-insensitive — a
  correct name in the wrong case returns the row rather than a false zero;
  partial/fuzzy matching is a noted future item.
- **Runaway loop:** a hard `MAX_STEPS` cap ends the loop with a graceful message.
- **PII minimization:** tools hand the model a *compact* view (capped rows) — never
  the full 2,000-row table; the full result renders in the UI, not the prompt.
  Borrower names/cities are untrusted strings in principle (prompt-injection
  surface); negligible here, flagged for production.
- **Graceful degradation:** detection and fallback templates work with the API
  down. Every LLM call is logged (module, latency, stop reason) as an audit trail.

## What I'd do with two more weeks

1. Close the confidence loop end-to-end: grow the calibration gold set from *real*
   harvested low-confidence turns (bootstrapping it off production), add turn-sampling
   and the cheaper judge model once `calibrate_confidence.py` confirms agreement, and
   pull the remaining phrasing-based safety checks onto the same judge-over-transcript
   approach — with pass^k gating in CI so the guarantees can't erode.
2. Extend the query grammar (joins, date ranges, "top-N per group") to shrink the
   `cannot_answer` set.
3. LLM-as-judge for draft *tone* quality (facts stay code-checked, never judged).
4. Real channel integration (email/SMS) as a **human-gated action outside the
   agent** — behind RBI contact-hour and consent logic, sent only on explicit
   approval. This is the one place a real side effect enters, and it deliberately
   stays out of the agent's reach.
5. RAG *only* if the data grows to include unstructured documents (RBI guidelines,
   call notes) — it's the right tool for grounding over text, and the wrong tool
   for exact aggregation over these structured rows.
