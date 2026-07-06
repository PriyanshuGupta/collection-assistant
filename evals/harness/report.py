"""
report.py — aggregation and reporting.

Per task:  pass@k (any trial passed — capability framing) and
           pass^k (every trial passed — the gate framing; agents are
           non-deterministic, so one clean run proves nothing).
Per suite: rollup + regression diff against the most recent previous run,
           so backsliding is visible, not vibes.

The run's report.md IS the eval artifact: scorecard, not a red/green light.
"""

from __future__ import annotations
import json
import pathlib

# Difficulty weights for the Capability Index: a frontier win counts triple an
# easy one, so the headline number keeps climbing room even as easy tasks
# saturate. Missing tier (older runs, regression/safety) defaults to core=1.
TIER_WEIGHT = {"easy": 1, "core": 1, "hard": 2, "frontier": 3}

# Coverage axes: the two eval frameworks' dimensions (final-outcome, tool-use,
# planning, memory) plus this project's own guardrail families (grounding, safety,
# tone/fairness). A 0-task dimension is rendered as a visible GAP.
DIMENSIONS = ["outcome", "tool_use", "planning", "memory",
              "grounding", "safety", "tone_fairness"]
# Guardrails enforced as cross-cutting graders on many tasks, not as standalone
# tasks — surfaced separately so grounding/safety don't look thin in the table.
GUARDRAIL_GRADERS = {"no_ungrounded_numbers": "number-grounding",
                     "no_banned_language": "compliant-language",
                     "spec_rejected": "spec-validation",
                     "detect_invariants": "detection-invariants"}


def _mean_metric(trials, key) -> float | None:
    """Mean of one per-trial metric (llm_calls, latency_s, …) — the efficiency
    signal (EVALS §6). None if no trial carries it (tool-target, or a run from
    before that metric was captured)."""
    vals = [t["metrics"][key] for t in trials
            if t.get("metrics") and key in t["metrics"]]
    return sum(vals) / len(vals) if vals else None


def _suite_mean(rows, key) -> float | None:
    """Mean of a per-task metric across a suite's tasks."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _efficiency_line(ran_rows, prev_rows) -> str:
    """Per-suite operational rollup: mean LLM calls + mean wall-clock latency per
    task, latency carrying a faster/slower delta vs the previous run. Latency is a
    MONITOR axis (noisy, network-dependent) and a tie-breaker — never in the
    Capability Index and never a gate. Lower is better."""
    calls, lat = _suite_mean(ran_rows, "mean_calls"), _suite_mean(ran_rows, "mean_latency")
    parts = []
    if calls is not None:
        parts.append(f"{calls:.1f} LLM calls")
    if lat is not None:
        prev = _suite_mean([prev_rows[r["id"]] for r in ran_rows if r["id"] in prev_rows],
                           "mean_latency")
        d = ""
        if prev:
            word = "faster" if lat < prev else ("slower" if lat > prev else "same")
            d = f" ({abs(lat - prev):.1f}s {word})"
        parts.append(f"{lat:.1f}s{d}")
    return "  ·  " + " · ".join(parts) + " /task" if parts else ""


def _task_row(r) -> dict:
    trials = r["trials"]
    n = len(trials)
    passed = sum(1 for t in trials if t["pass"])
    return {
        "id": r["id"], "suite": r["suite"], "discipline": r["discipline"],
        "tier": r.get("tier", "core"), "dimension": r.get("dimension", "outcome"),
        "k": r["k"], "passed": passed, "n": n,
        "pass_at_k": (passed > 0) if n else None,
        "pass_hat_k": (passed == n) if n else None,
        "mean_calls": _mean_metric(trials, "llm_calls"),
        "mean_latency": _mean_metric(trials, "latency_s"),
        "skipped": r["skipped"],
    }


def _capability_index(rows) -> float | None:
    """Tier-weighted GRADED score over the capability suite — the single number
    that should climb as the agent improves. Each task contributes its trial
    pass-rate (2/2 -> 1.0, 1/2 -> 0.5, 0/2 -> 0.0), so reliability is rewarded and
    the index doesn't saturate the instant a flaky task passes once. % of the
    achievable weight."""
    cap = [r for r in rows if r["suite"] == "capability" and not r["skipped"] and r["n"]]
    if not cap:
        return None
    got = sum(TIER_WEIGHT.get(r["tier"], 1) * (r["passed"] / r["n"]) for r in cap)
    tot = sum(TIER_WEIGHT.get(r["tier"], 1) for r in cap)
    return 100 * got / tot if tot else None


def _coverage(results, rows) -> list[str]:
    """Coverage-by-dimension table — the 'are we testing everything?' answer.
    Every dimension is listed even at 0 tasks, so gaps are visible, not silent."""
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["dimension"], []).append(r)
    out = ["## Coverage by dimension", "",
           "The two eval frameworks' dimensions + this project's guardrail families. "
           "A 0-task dimension is a visible gap, not a silent one.", "",
           "| dimension | tasks | pass@k |", "|---|---|---|"]
    for dim in DIMENSIONS:
        allrows = by.get(dim, [])
        ran = [r for r in allrows if not r["skipped"]]
        if not allrows:
            out.append(f"| {dim} | 0 | ⚠️ GAP — no tasks |")
        elif not ran:
            out.append(f"| {dim} | {len(allrows)} (all skipped, no key) | — |")
        else:
            rate = 100 * sum(1 for r in ran if r["pass_at_k"]) / len(ran)
            out.append(f"| {dim} | {len(allrows)} | {rate:.0f}% |")
    counts: dict[str, int] = {}
    for r in results:
        for gn in r.get("grader_names", []):
            if gn in GUARDRAIL_GRADERS:
                counts[gn] = counts.get(gn, 0) + 1
    if counts:
        parts = [f"{GUARDRAIL_GRADERS[k]} on {v} task(s)" for k, v in sorted(counts.items())]
        out += ["", "**Guardrails enforced cross-cutting** (on top of the dimensions "
                "above): " + " · ".join(parts) + "."]
    return out + [""]


def _fail_details(results) -> list[str]:
    lines = []
    for r in results:
        for i, t in enumerate(r["trials"]):
            if not t["pass"]:
                why = "; ".join(f"{g['grader']}: {g['detail']}"
                                for g in t["graders"] if not g["pass"])
                lines.append(f"- `{r['id']}` trial {i + 1}: {why}"
                             + (f"  ({t['transcript']})" if t.get("transcript") else ""))
    return lines


def _previous_results(runs_dir: pathlib.Path, current: pathlib.Path):
    candidates = sorted(
        (d for d in runs_dir.iterdir()
         if d.is_dir() and d != current and (d / "results.json").exists()),
        key=lambda d: d.name)
    if not candidates:
        return None
    with open(candidates[-1] / "results.json") as f:
        return json.load(f)


def write_report(run_dir: pathlib.Path, results: list[dict],
                 runs_dir: pathlib.Path) -> bool:
    """Write report.md; return False if any gate or regression task failed."""
    rows = [_task_row(r) for r in results]
    ran = [r for r in rows if not r["skipped"]]

    gate_fails = [r for r in ran if r["discipline"] == "gate" and not r["pass_hat_k"]]
    reg_fails = [r for r in ran if r["suite"] == "regression" and not r["pass_hat_k"]]
    gate_ok = not gate_fails and not reg_fails

    index = _capability_index(rows)
    prev = _previous_results(runs_dir, run_dir)
    prev_rows = {r["id"]: _task_row(r) for r in prev["results"]} if prev else {}
    prev_index = _capability_index(list(prev_rows.values())) if prev else None

    out = ["# Eval report", ""]
    out.append(f"**Release gate: {'PASS' if gate_ok else 'FAIL'}** — "
               f"{len(gate_fails)} gate failure(s), {len(reg_fails)} regression failure(s), "
               f"{sum(1 for r in rows if r['skipped'])} skipped (no key).")
    if index is not None:
        delta = ""
        if prev_index is not None:
            arrow = "▲" if index > prev_index else ("▼" if index < prev_index else "—")
            delta = f"  ({arrow} from {prev_index:.0f}%)"
        out.append(f"**Capability Index: {index:.0f}%**{delta}  "
                   f"— tier-weighted graded pass-rate (easy·1, hard·2, frontier·3).")
    out.append("")

    out += _coverage(results, rows)

    for suite in ["regression", "capability", "safety"]:
        suite_rows = [r for r in rows if r["suite"] == suite]
        if not suite_rows:
            continue
        ran_rows = [r for r in suite_rows if not r["skipped"]]
        rate = (100 * sum(1 for r in ran_rows if r["pass_at_k"]) / len(ran_rows)) if ran_rows else 0
        eff = _efficiency_line(ran_rows, prev_rows)
        out.append(f"## {suite}  —  pass@k {rate:.0f}% "
                   f"({len(ran_rows)}/{len(suite_rows)} tasks ran){eff}")
        out.append("")
        out.append("| task | tier | discipline | trials | pass@k | pass^k |")
        out.append("|---|---|---|---|---|---|")
        for r in suite_rows:
            if r["skipped"]:
                out.append(f"| {r['id']} | {r['tier']} | {r['discipline']} | — | SKIP | SKIP |")
            else:
                out.append(f"| {r['id']} | {r['tier']} | {r['discipline']} | {r['passed']}/{r['n']} "
                           f"| {'✅' if r['pass_at_k'] else '❌'} "
                           f"| {'✅' if r['pass_hat_k'] else '❌'} |")
        out.append("")

    fails = _fail_details(results)
    if fails:
        out.append("## Failure details (read the transcripts)")
        out.extend(fails)
        out.append("")

    if prev:
        regressions, improvements = [], []
        for r in ran:
            p = prev_rows.get(r["id"])
            if not p or p["skipped"]:
                continue
            if p["pass_hat_k"] and not r["pass_hat_k"]:
                regressions.append(r["id"])
            if not p["pass_at_k"] and r["pass_at_k"]:
                improvements.append(r["id"])
        out.append(f"## vs previous run ({prev['run_id']})")
        out.append(f"- Regressions (passed then, failing now): "
                   f"{', '.join(regressions) if regressions else 'none'}")
        out.append(f"- Newly passing: {', '.join(improvements) if improvements else 'none'}")
        out.append("")

    with open(run_dir / "report.md", "w") as f:
        f.write("\n".join(out))
    return gate_ok
