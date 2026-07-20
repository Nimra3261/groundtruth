"""Measure groundtruth's factual accuracy and citation coverage against a golden set.

Unlike a retrieval eval, this makes real, billed API calls and hits the live
web - so it is deliberately NOT wired into the on-push CI gate (see
.github/workflows/ci.yml: it's a workflow_dispatch job, not part of `push`).
Gating every commit on live external calls would be flaky (source content
changes) and expensive for no benefit over running it on demand or on a
schedule.

Metrics
-------
fact_accuracy    fraction of answers containing at least one expected substring
citation_rate    fraction of answers that included at least one citation

Usage
-----
    python eval/eval_research.py
    python eval/eval_research.py --min-accuracy 0.8
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main_cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--min-accuracy", type=float, default=0.75)
    args = parser.parse_args()

    import os

    import anthropic

    from groundtruth.agent import DEFAULT_MODEL, run

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 1

    client = anthropic.Anthropic(api_key=api_key)
    model = args.model or DEFAULT_MODEL
    golden = json.loads((Path(__file__).parent / "golden_set.json").read_text())
    cases = golden["cases"]

    results = []
    for case in cases:
        report = run(client, case["question"], model=model)
        answer_lower = report.answer.lower()
        correct = any(sub.lower() in answer_lower for sub in case["expect_any"])
        has_citation = len(report.citations) > 0
        results.append({**case, "answer": report.answer, "correct": correct, "has_citation": has_citation})

    accuracy = sum(r["correct"] for r in results) / len(results)
    citation_rate = sum(r["has_citation"] for r in results) / len(results)

    print(f"\ngroundtruth eval — {len(cases)} questions, model={model}\n")
    for r in results:
        mark = "PASS" if r["correct"] else "MISS"
        cite = "cited" if r["has_citation"] else "no citation"
        print(f"  [{mark}] {r['question'][:60]:<60} ({cite})")

    print(f"\n  fact_accuracy {accuracy:.0%}    citation_rate {citation_rate:.0%}\n")

    if accuracy < args.min_accuracy:
        print(f"FAIL: accuracy {accuracy:.0%} is below the {args.min_accuracy:.0%} threshold\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
