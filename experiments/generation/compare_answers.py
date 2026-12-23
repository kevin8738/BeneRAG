"""Appendix I.1 (greedy RAG output checks): raw-string agreement between regenerated and stored retrieval answers.

Regenerate the first N test questions with ``generate_branches.py --generator phi --job rag --set test --limit N`` (or
``generate_api_observations.py --generator gpt41 --job rag --limit N --confirm-api``, paid), then compare the
regenerated answers in ``<data>/targets/observations/checks/<generator>_rag_N.jsonl`` with the retrieval answers
of the same questions that the analyses read (161/200 for GPT-4.1 and 492/500 for Phi-3.5-mini in Appendix I.1).
Answers are stripped of boundary whitespace by the generators.

Inputs:  --regenerated and --stored JSONL files with qid and answer
Outputs: printed count of identical answers; --out JSON with the count and rate
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import iter_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regenerated", type=Path, required=True)
    parser.add_argument("--stored", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stored = {str(r["qid"]): r["answer"] for r in iter_jsonl(args.stored)}
    pairs = [(r["answer"], stored[str(r["qid"])]) for r in iter_jsonl(args.regenerated)]
    equal = sum(a == b for a, b in pairs)
    if args.out:
        write_json(args.out, {"n": len(pairs), "equal": equal, "rate": equal / len(pairs) if pairs else None})
    print(f"{equal}/{len(pairs)} identical")


if __name__ == "__main__":
    main()
