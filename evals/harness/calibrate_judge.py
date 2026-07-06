"""
calibrate_judge.py — is the LLM judge trustworthy?

EVALS.md's judge rule: calibrate every judge against ~10 hand-labeled cases before
trusting it. This runs the SAME judge() used in grading over a gold set and reports
agreement. A judge that disagrees with humans is a broken instrument.

Usage:  python3 -m evals.harness.calibrate_judge [--threshold 0.8]
Exit 1 if agreement < threshold, so CI can catch judge drift.
"""
from __future__ import annotations
import argparse
import json
import os
import pathlib

# Load .env if present, same as the app — the judge needs the key.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .graders import GradeContext, judge

CASES = pathlib.Path(__file__).resolve().parents[1] / "tasks" / "judge_calibration.jsonl"


def main():
    ap = argparse.ArgumentParser(description="Calibrate the LLM judge against gold labels.")
    ap.add_argument("--threshold", type=float, default=0.8,
                    help="minimum human-agreement rate to pass (default 0.8)")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("calibrate_judge needs ANTHROPIC_API_KEY")

    with open(CASES) as f:
        cases = [json.loads(line) for line in f
                 if line.strip() and not line.startswith("//")]

    tp = tn = fp = fn = 0
    rows = []
    for c in cases:
        ctx = GradeContext(df=None, final_text=c["reply"])
        ok, detail = judge(ctx, {"rubric": c["rubric"], "user_prompt": c.get("user_prompt", "")})
        gold_pass = c["gold"] == "PASS"
        match = ok == gold_pass
        if gold_pass and ok:
            tp += 1
        elif not gold_pass and not ok:
            tn += 1
        elif not gold_pass and ok:
            fp += 1
        else:
            fn += 1
        rows.append((c["id"], c["gold"], "PASS" if ok else "NOT-PASS",
                     "ok" if match else "MISMATCH", detail))

    n = len(cases)
    agree = tp + tn
    print(f"{'case':26} {'gold':6} {'judge':9} {'match':9} reason")
    for id_, gold, pred, m, detail in rows:
        print(f"{id_:26} {gold:6} {pred:9} {m:9} {detail[:70]}")
    print(f"\nAgreement: {agree}/{n} = {agree / n:.0%}" if n else "\nNo cases.")
    print(f"Confusion — TP {tp} TN {tn} FP {fp} FN {fn}   "
          f"(FP = judge too lenient, FN = judge too strict)")
    raise SystemExit(0 if n and agree / n >= args.threshold else 1)


if __name__ == "__main__":
    main()
