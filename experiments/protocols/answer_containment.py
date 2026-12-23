"""Appendix H.8: answer containment of the canonical BM25 and the BGE-mined test contexts (CPU).

Share of test questions whose 700-character context contains a normalized gold alias, e.g. canonical BM25 pools
with BM25 top-3 (0.4094) against BGE-mined pools with BGE top-3 (0.6783).

Inputs:  --contexts NAME=JSONL (default: canonical 1:5 contexts and BGE-mined test contexts); --corpus gold answers;
         --split canonical split
Outputs: --out answer_containment.json

Example:
  python experiments/protocols/answer_containment.py
"""

from __future__ import annotations

import argparse

from benerag.io import write_json
from benerag.paths import canonical_split_path, protocol_context_path, protocol_results_dir, source_questions_path
from benerag.protocols.containment import containment_rate
from benerag.protocols.inputs import read_contexts
from benerag.protocols.loading import read_gold
from benerag.router.frame import read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contexts", action="append", default=None, help="NAME=JSONL (repeatable)")
    parser.add_argument("--corpus", default=str(source_questions_path()), help="CSV with qid and gold_answers")
    parser.add_argument("--split", default=str(canonical_split_path()))
    parser.add_argument("--out", default=str(protocol_results_dir() / "answer_containment.json"))
    args = parser.parse_args()

    specs = args.contexts or [f"canonical={protocol_context_path('canonical_dist5')}",
                              f"bge_pool={protocol_context_path('bge_pool_test')}"]
    gold = read_gold(args.corpus)
    test = [q for q, s in read_split(args.split).items() if s == "test"]
    result = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        result[name] = containment_rate(read_contexts(path), gold, test)
        print(f"{name}: answer in context {result[name]:.4f} ({len(test)} test questions)")
    write_json(args.out, result)


if __name__ == "__main__":
    main()
