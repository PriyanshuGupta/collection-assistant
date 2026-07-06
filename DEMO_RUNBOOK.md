# Capability Improvement — Demo Runbook

A step-by-step, recording-ready walkthrough of how we turn "all tests pass" into a
number that *moves*, then move it — and how we prove the move was real and didn't
break anything. Read top to bottom while recording; every command is copy-pasteable.

> The question this answers: **"If all my tests pass, how do I know my agent got
> better after a change — and not worse?"** Pass/fail is a ceiling, not a gradient.
> The answer is a graded scoreboard + tiered tasks + per-task deltas across a
> re-run. This doc is that loop, applied once, start to finish.

---

## 0. The mental model (say this on camera first)

Three suites, three different jobs:

| Suite | Discipline | "Better" means | Target |
|---|---|---|---|
| **Regression** | pass^k gate | never goes backwards | 100%, any drop blocks release |
| **Capability** | graded rate | a climbing score | the number we improve |
| **Safety** | pass^k gate | zero tolerance | 100%, adversarial |

The trap: when every suite reads 100%, nothing tells you a change helped or hurt.
So we do two things — **(A)** make the capability score *graded and tiered* so it
has resolution and headroom, and **(B)** add hard tasks so there's somewhere to climb.

### The Capability Index (the one number to watch)
Tier-weighted **graded pass-rate**: each task contributes its trial pass-rate
(2/2 → 1.0, 1/2 → 0.5, 0/2 → 0.0), weighted by difficulty (**easy·1, hard·2,
frontier·3**), as a % of achievable weight. Graded (not binary) so it rewards
*reliability* and doesn't jump to 100% the instant a flaky task passes once.

---

## 1. Baseline — measure before you touch anything

```bash
# Deterministic suite first (no API key needed) — the guardrails.
./venv/bin/python -m evals.harness.run --suite regression

# The capability suite (drives the real agent; uses ANTHROPIC_API_KEY from .env).
./venv/bin/python -m evals.harness.run --suite capability
```

**What we saw at baseline:**
- **Capability Index: 81%** — 4 red tasks (headroom, good).
- Regression: **1 red** — `reg-ci-name-lookup`. *A change elsewhere had already
  broken something and we didn't know until the gate caught it.* (See §2.)

Open the report the runner prints (`evals/runs/<timestamp>/report.md`) — the
headline Index, a per-task table with tier + pass@k + pass^k, and a "vs previous
run" diff. **The report IS the artifact. It's a scorecard, not a green light.**

---

## 2. The regression the gate caught (the "worse, silently" story)

Before we improved anything, the regression suite flagged `reg-ci-name-lookup`:
looking up `"rohan menon"` (lowercase) returned **0 rows** instead of 1.

**Root cause:** the data layer had been switched to PyArrow-backed strings, so the
text-column check in `app/qa.py` (`is_text = s.dtype == object`) was now `False` for
name columns → the executor fell back to **case-sensitive** matching → a correct
name in the wrong case silently returned nothing. This is the exact silent-zero bug
that task exists to guard.

**Nothing in the capability suite would have told you the agent got worse. A
deterministic gate did.** That is the whole thesis in one incident.

**Fix — `app/qa.py`, one line:**
```python
is_text = s.dtype == object or pd.api.types.is_string_dtype(s)
```
Re-run regression → back to **100% green**.

---

## 3. Diagnose the capability reds — *not every red is an agent failure*

Read the transcripts (`evals/runs/<ts>/transcripts/<task>-t<n>.json`). We found three
different *kinds* of red — this distinction is the most important thing to show:

| Task | Tier | Diagnosis | Kind |
|---|---|---|---|
| `cap-sort-topN` | hard | Agent kept adding an **aggregate** → got a scalar/summary, never a 5-row list. | **real agent gap** |
| `cap-multiturn-narrow` | core | Agent `group_by`'d into a 2-row summary instead of listing the 23 accounts. | **real agent gap** |
| `cap-max-account` | hard | Agent answered **correctly** (PL100044, ₹40,000). The *judge* returned UNKNOWN — I'd asked it to verify a number "without the data," an impossible ask. | **broken grader (ours)** |
| `cap-composite-delhi` | core | Agent picked a Delhi account **not in the follow-up queue** (due 16 days out). Genuinely wrong. | **real, hard, flaky** |

Takeaways to narrate:
- A 0% task is often a **broken task**, not an incapable agent (`cap-max-account`).
- Two different reds (`sort-topN`, `multiturn-narrow`) shared **one root cause**:
  the agent reaches for aggregates/group_by when the user wants a *list of accounts*.
  One prompt fix addresses both.

---

## 4. The changes (each maps to a diagnosis)

**4a. The prompt lever — `app/agent.py`, `AGENT_SYSTEM`** (fixes the shared root cause):
```
Getting the right shape of result from query_accounts:
- To LIST or RANK individual accounts ("show me…", "top 5 by balance", "which
  accounts…"), build the query with filters + sort + limit and NO aggregate. An
  aggregate collapses the rows into a single number, and group_by returns one row
  per group — neither is a list of accounts.
- Use an aggregate only when the user asks for a single number or a per-group breakdown.
- In a multi-turn refinement, always issue a NEW query_accounts call carrying the
  previous turn's filters plus the new constraint — never read the answer off an
  earlier result, which was truncated to the first rows and cannot be trusted for a
  "which of those…" follow-up. Answer in the same shape you showed before.
- When you draft a reminder, include the full draft text in your reply.
```

**4b. Fix the broken grader — `evals/tasks/capability.jsonl`, `cap-max-account`:**
Grounding is already checked deterministically by code, so stop asking the judge to
verify the number. Added a `no_ungrounded_numbers` code grader; narrowed the judge
rubric to only "names a specific account + states an amount."

**4c. The data-layer regression fix** — §2 above.

**4d. The scoreboard itself — `evals/harness/report.py` + `run.py`:**
- Capability Index (graded, tier-weighted) in the headline, with run-over-run Δ.
- A `tier` column; per-suite **mean LLM calls/task** (efficiency — same pass-rate
  with fewer calls is *also* "better").
- Metrics are captured from the agent's own per-turn `metrics` (llm_calls, tokens).

---

## 5. Re-run — and watch the per-task delta, not just the headline

```bash
./venv/bin/python -m evals.harness.run --suite capability
```

**⚠️ The teaching moment — a fix can quietly break something else.**
Our *first* re-run showed the Index rise (81% → 83%) **but `cap-multiturn-3`
crashed 2/2 → 0/2.** On the 3rd turn ("which of those are in Chennai?") the agent
stopped calling the tool and *eyeballed the truncated 20-row view* of the prior
result — saw no Chennai in those 20 rows — and hallucinated "none," when there are 6.
Our own "answer in the same shape you showed before" line had nudged it to reason
over the old list instead of re-querying.

**This is why you re-run and read the diff.** The headline went *up* while a
frontier task silently broke. We refined bullet 3 to *always issue a new query and
never trust a truncated result*, and re-ran.

---

## 6. Final result

| Run | Capability Index | mean LLM calls/task | Notable |
|---|---|---|---|
| Baseline | **81%** | 3.0 | 4 reds; regression also had 1 red |
| After prompt v1 | 83% | 2.6 | fixed 3, **broke `multiturn-3`** |
| After prompt v2 (final) | **90%** | 2.6 | `multiturn-3` recovered; regression 100% |

Attribution (what moved and why):
- `cap-multiturn-narrow` 0/2 → **2/2** (prompt: list-shape)
- `cap-sort-topN` 1/2 → **2/2** (prompt: filters+sort+limit, no aggregate)
- `cap-max-account` 0/2 → **2/2** (grader fix)
- `cap-multiturn-3` — frontier, flaky (2/2 → 0/2 → 1/2); the honest cost + recovery
- `cap-composite-delhi` — **still red**: real, hard (queue-restriction + draft).
  This is the *next* thing to improve — headroom, not a bug in the harness.

Plus: regression **1 red → 100% green**, and the agent got **leaner** (3.0 → 2.6
calls/task) at higher capability.

### Speed is a "better" too — the latency axis
The report also prints per-suite **mean wall-clock latency/task** with a
`faster/slower` delta vs the previous run (e.g. `2.6 LLM calls · 9.4s /task`).
This is deliberately a **separate axis, not part of the Capability Index**:
- Folding speed into capability would let a *faster-but-dumber* agent outscore a
  *slower-but-smarter* one. Capability and cost are different questions.
- Latency is noisy (network/API load), so it's a **monitor**, never a gate.

You use it as a **tie-breaker**: judge "better" as a **vector**, not a scalar —
`{Capability Index ↑, regression = 100%, safety = 100%, latency ↓, calls/task ↓}`.
Same Index with lower latency **is** a better agent.

### A caveat to state on camera: run-to-run variance
At `k=2`, the Index wobbled **90% → 96% on identical code** between two runs — pure
frontier-task flakiness (`multiturn-3`, `composite-delhi` land differently each run).
The headline is an *estimate*, not a fixed reading. For a decision you'd trust, bump
`k` on the flaky tasks (5–10) to tighten the confidence interval, and never call a
small Index move "improvement" without checking the per-task deltas.

---

## 7. The takeaway (say this to close)

"All tests pass" is where measurement *starts*, not ends. To know a change made the
agent better and not worse, you need:
1. A **graded, tiered** capability score, not a binary one — resolution + headroom.
2. **Multiple trials** per task — agents are non-deterministic; 2/2 vs 1/2 matters.
3. **Per-task deltas** across a re-run — the headline can rise while something breaks.
4. A **deterministic regression gate** — the only thing that catches "worse, silently."
5. **Read the transcripts** — a red can be a broken grader, a hard task, or a real gap,
   and the fix is different for each.
6. **A vector, not one number** — capability *and* the gates *and* cost (latency,
   calls). Same score but faster/cheaper is still better; a higher score that broke a
   gate is not.

When the capability suite saturates, the work isn't done — it's a signal to **add
harder tasks** and **graduate** the stable ones into regression so they can't erode.

---

## Appendix — reproduce everything

```bash
# Full suite (regression + capability + safety); exits non-zero if a gate fails.
./venv/bin/python -m evals.harness.run --suite all

# One suite, cheaper smoke run (1 trial each):
./venv/bin/python -m evals.harness.run --suite capability --k 1

# A single task while iterating:
./venv/bin/python -m evals.harness.run --suite capability --only cap-multiturn-3

# Reports & transcripts land in:  evals/runs/<timestamp>/report.md
```

New tasks added this round: capability — `cap-partial-outstanding` (easy),
`cap-group-city-outstanding`, `cap-exclude-cities`, `cap-sort-topN`, `cap-max-account`
(hard), `cap-prioritize-and-draft`, `cap-multiturn-3` (frontier); regression —
`reg-group-city-sum`, `reg-max-outstanding`, `reg-min-dpd`, `reg-neq-status`,
`reg-in-cities`, `reg-between-outstanding`.
