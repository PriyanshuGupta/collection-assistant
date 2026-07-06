"""
Eval harness — runs task datasets against the agent, grades, and reports.

Anatomy (industry-standard shape):
  tasks/*.jsonl  — tasks as DATA: prompt, graders, ground truth (see graders.py)
  run.py         — runner: k trials per task, clean state, transcript recording
  graders.py     — pluggable code graders + LLM judge (verdict|UNKNOWN + reason)
  report.py      — pass@k / pass^k aggregation, suite rollup, diff vs last run

Run:  python3 -m evals.harness.run --suite all        (regression|capability|safety)
      python3 -m evals.harness.run --suite safety --k 1   (cheap smoke)

The pytest file (evals/test_evals.py) remains the deterministic regression layer;
this harness measures the non-deterministic agent behaviour it can't.
"""
