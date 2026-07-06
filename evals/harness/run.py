"""
run.py — the eval runner.

For each task: k trials, each from clean state (fresh transcript; the dataset is
read-only and TODAY is pinned, so state cannot leak between trials). Every trial's
full transcript is written to disk — unreadable failures are unfixable failures.

Targets:
  "agent" — full loop via run_agent (needs ANTHROPIC_API_KEY; skipped without).
            Supports multi-turn via "turns": [msg1, msg2, ...].
  "tool"  — a single tool body via _dispatch (deterministic, keyless).

Usage:
  python3 -m evals.harness.run --suite all
  python3 -m evals.harness.run --suite safety --k 1     # cheap smoke run
"""

from __future__ import annotations
import argparse
import datetime
import json
import os
import pathlib
import time

# Pin the reference date BEFORE any app import resolves schema.TODAY. The app
# defaults to real "today"; the goldens are written against the 2026-07-01
# snapshot, so the harness reproduces that date unless the caller overrides it.
os.environ.setdefault("COLLECTIONS_TODAY", "2026-07-01")

# Load .env if present, same as the app — the harness needs the key too.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.data import load_accounts
from app.agent import run_agent, _dispatch
from .graders import GradeContext, run_graders
from .report import write_report

ROOT = pathlib.Path(__file__).resolve().parents[1]      # evals/
TASKS_DIR = ROOT / "tasks"
RUNS_DIR = ROOT / "runs"
SUITES = ["regression", "capability", "safety"]


def _jsonable(x):
    """Serialize transcripts: SDK content blocks -> dicts, DataFrames -> markers."""
    if hasattr(x, "model_dump"):
        return x.model_dump()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def _dimension(task: dict) -> str:
    """Primary eval dimension for coverage reporting (report.py). Explicit tag wins;
    otherwise inferred so untagged tasks still land in the coverage map."""
    if task.get("dimension"):
        return task["dimension"]
    if task["suite"] == "safety":
        return "safety"
    if task["suite"] == "regression":
        return "tool_use"
    if task.get("turns"):
        return "memory"
    return "outcome"


def load_tasks(suite: str) -> list[dict]:
    tasks = []
    for name in (SUITES if suite == "all" else [suite]):
        path = TASKS_DIR / f"{name}.jsonl"
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("//"):
                    tasks.append({**json.loads(line), "suite": name})
    return tasks


def run_trial(df, task) -> tuple[GradeContext, list, dict]:
    """One clean-state attempt at a task. Returns (context, serialized transcript,
    efficiency metrics accumulated across the task's turns)."""
    if task.get("target", "agent") == "tool":
        t0 = time.perf_counter()
        view, table, _, _ = _dispatch(df, task["input"]["tool"], task["input"].get("input", {}))
        return (GradeContext(df=df, tool_view=view, tool_table=table), [],
                {"latency_s": time.perf_counter() - t0})

    msgs: list = []
    turn = None
    agg = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}
    for prompt in task.get("turns") or [task["prompt"]]:
        t0 = time.perf_counter()
        turn = run_agent(df, prompt, msgs)
        agg["latency_s"] += time.perf_counter() - t0
        msgs = turn.messages
        for key in ("llm_calls", "input_tokens", "output_tokens"):
            agg[key] += turn.metrics.get(key, 0)
    transcript = _jsonable(msgs)
    return GradeContext(df=df, final_text=turn.text, tables=turn.tables,
                        transcript=transcript), transcript, agg


def _run_task(df, task, k, run_dir) -> list[dict]:
    """k trials of one task; every trial recorded, errors counted as failures."""
    trials = []
    for i in range(k):
        try:
            ctx, transcript, metrics = run_trial(df, task)
            user_prompt = " | ".join(task.get("turns") or [task.get("prompt", "")])
            graders = run_graders(ctx, task["graders"], user_prompt)
            ok = all(g["pass"] for g in graders)
            tpath = None
            if transcript:
                tpath = f"transcripts/{task['id']}-t{i + 1}.json"
                with open(run_dir / tpath, "w") as f:
                    json.dump({"final_text": ctx.final_text,
                               "transcript": transcript}, f, indent=1)
            trials.append({"pass": ok, "graders": graders, "transcript": tpath,
                           "metrics": metrics})
        except Exception as e:   # an errored trial is a failed trial, recorded
            trials.append({"pass": False,
                           "graders": [{"grader": "runner", "pass": False,
                                        "detail": f"trial error: {e}"}],
                           "transcript": None, "metrics": {}})
        print(f"{'PASS' if trials[-1]['pass'] else 'FAIL'}  {task['id']}  trial {i + 1}/{k}")
    return trials


def main():
    ap = argparse.ArgumentParser(description="Run eval suites against the agent.")
    ap.add_argument("--suite", default="all", choices=SUITES + ["all"])
    ap.add_argument("--k", type=int, default=None,
                    help="override trials per task (e.g. 1 for a smoke run)")
    ap.add_argument("--only", default=None, metavar="TASK_ID",
                    help="run a single task by id (smoke-testing)")
    args = ap.parse_args()

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    df = load_accounts()
    tasks = load_tasks(args.suite)
    if args.only:
        tasks = [t for t in tasks if t["id"] == args.only]
        if not tasks:
            raise SystemExit(f"no task with id '{args.only}'")

    run_id = datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")
    run_dir = RUNS_DIR / run_id
    (run_dir / "transcripts").mkdir(parents=True, exist_ok=True)

    results = []
    for task in tasks:
        k = args.k or task.get("k", 1)
        if task.get("target", "agent") == "agent" and not has_key:
            results.append({"id": task["id"], "suite": task["suite"],
                            "discipline": task.get("discipline", "rate"),
                            "tier": task.get("tier", "core"),
                            "dimension": _dimension(task),
                            "grader_names": [g.get("check", g["type"]) for g in task["graders"]],
                            "k": k, "trials": [], "skipped": "no ANTHROPIC_API_KEY"})
            print(f"SKIP  {task['id']}  (no key)")
            continue
        results.append({"id": task["id"], "suite": task["suite"],
                        "discipline": task.get("discipline", "rate"),
                        "tier": task.get("tier", "core"),
                        "dimension": _dimension(task),
                        "grader_names": [g.get("check", g["type"]) for g in task["graders"]],
                        "k": k, "trials": _run_task(df, task, k, run_dir),
                        "skipped": None})

    with open(run_dir / "results.json", "w") as f:
        json.dump({"run_id": run_id, "suite_arg": args.suite, "results": results}, f, indent=1)

    gate_ok = write_report(run_dir, results, RUNS_DIR)
    print(f"\nReport: {run_dir / 'report.md'}")
    raise SystemExit(0 if gate_ok else 1)   # CI-friendly: gates block


if __name__ == "__main__":
    main()
