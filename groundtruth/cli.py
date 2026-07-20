"""Command-line entry point.

    python -m groundtruth.cli "What changed in the EU AI Act enforcement timeline in 2026?"
"""

from __future__ import annotations

import argparse
import os
import sys

import anthropic

from .agent import DEFAULT_MODEL, run


def main() -> int:
    parser = argparse.ArgumentParser(description="Research a question with cited sources.")
    parser.add_argument("question", help="The question to research")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.", file=sys.stderr)
        return 1

    client = anthropic.Anthropic(api_key=api_key)
    report = run(client, args.question, model=args.model, progress=lambda msg: print(msg, file=sys.stderr))

    print(f"\n{report.answer}\n")
    if report.citations:
        print("Sources:")
        for c in report.citations:
            print(f"  - {c['claim']}\n    {c['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
