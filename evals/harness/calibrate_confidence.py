"""
calibrate_confidence.py — is the ONLINE confidence judge trustworthy, and where
should the low-confidence threshold sit?

The confidence judge (app/confidence.py) runs on live traffic and emits a 0..1
score per turn; you harvest turns below a threshold into the eval set / for prompt
fixes. But a threshold you picked by gut is a guess, and a miscalibrated judge is a
broken instrument. This runs the REAL score_confidence over a hand-labelled gold set
(tasks/confidence_calibration.jsonl), then:

  - sweeps the threshold and reports, at each cut, how the flag (`score < threshold`)
    agrees with the human label, and
  - names the threshold with the best agreement — the cut you should actually deploy.

FP = judge cried wolf (wasted review time). FN = judge MISSED a bad answer (the one
that hurts). Both are printed so you can trade them per your appetite.

Usage:  python3 -m evals.harness.calibrate_confidence [--min 0.8]
Exit 1 if the best achievable agreement < --min, so CI catches judge drift.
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

from app.confidence import score_confidence

CASES = pathlib.Path(__file__).resolve().parents[1] / "tasks" / "confidence_calibration.jsonl"


class _Turn:
    """Minimal stand-in for app.agent.AgentTurn — just the fields score_confidence
    reads: the final reply, the transcript to judge against, and the code-signal
    metrics that drive the deterministic floors."""
    def __init__(self, text: str, messages: list, metrics: dict):
        self.text = text
        self.messages = messages
        self.metrics = metrics or {}


def _confusion(results: list, threshold: float) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn) at one threshold. A turn is flagged low iff score < threshold;
    gold 'low' is the positive class (a turn a human wants flagged)."""
    tp = fp = fn = tn = 0
    for _id, gold_low, score, *_ in results:
        flagged = score < threshold
        if gold_low and flagged:
            tp += 1
        elif gold_low and not flagged:
            fn += 1
        elif not gold_low and flagged:
            fp += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def main():
    ap = argparse.ArgumentParser(description="Calibrate the online confidence judge.")
    ap.add_argument("--min", type=float, default=0.8,
                    help="minimum best-achievable agreement to pass (default 0.8)")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("calibrate_confidence needs ANTHROPIC_API_KEY")

    with open(CASES) as f:
        cases = [json.loads(line) for line in f
                 if line.strip() and not line.startswith("//")]

    results = []   # (id, gold_low, score, bucket, reason, floors)
    for c in cases:
        turn = _Turn(c["reply"], c.get("transcript", []), c.get("metrics", {}))
        conf = score_confidence(c["question"], turn)
        results.append((c["id"], c["gold_flag"] == "low", conf.score,
                        conf.bucket, conf.reason, conf.floors))

    n = len(results)
    print(f"{'case':26} {'gold':5} {'score':6} {'bucket':30} floors")
    for id_, gold_low, score, bucket, _reason, floors in results:
        print(f"{id_:26} {'low' if gold_low else 'ok':5} {score:<6.2f} {bucket:30} "
              f"{','.join(floors)}")

    # Sweep thresholds at the midpoints between observed scores (the only cuts that
    # change any decision), and report agreement at each.
    scores = sorted({r[2] for r in results})
    cuts = sorted({(a + b) / 2 for a, b in zip(scores, scores[1:])} | {0.5})
    best = None
    print(f"\n{'threshold':>9}  {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3}  agreement")
    for t in cuts:
        tp, fp, fn, tn = _confusion(results, t)
        agree = (tp + tn) / n
        print(f"{t:>9.3f}  {tp:>3} {fp:>3} {fn:>3} {tn:>3}  {agree:.0%}")
        # Prefer higher agreement; break ties toward fewer FN (missing a bad answer
        # is the costlier error for a harvest-the-bad-ones use case).
        key = (agree, -fn)
        if best is None or key > best[0]:
            best = (key, t, (tp, fp, fn, tn), agree)

    _key, t, (tp, fp, fn, tn), agree = best
    print(f"\nBest threshold: score < {t:.3f}  ->  agreement {agree:.0%}  "
          f"(TP {tp} FP {fp} FN {fn} TN {tn})")
    print("FP = judge cried wolf (wasted review); FN = judge missed a bad answer.")
    raise SystemExit(0 if n and agree >= args.min else 1)


if __name__ == "__main__":
    main()
