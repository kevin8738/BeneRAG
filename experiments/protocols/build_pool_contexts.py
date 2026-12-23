"""Tables 6, 19 and 20 (Appendices B.2, H.4, H.5): build the contexts of a query-specific pool variant (CPU, BM25).

Variants (``benerag.protocols.pool_contexts.POOL_CONTEXT_SPECS``) for the canonical test questions: ratio_1to1,
ratio_1to2 (Table 20), context_2000, partial_evidence, hotpot_canonical (Table 19 and Appendix H.4),
retrieval_sensitivity_{w280,w560,k1,k5,c500,c1000} (Table 6).

Inputs:  --source base table (qid, dataset, question, source_document); --split canonical split;
         --titles supporting titles (partial evidence only)
Outputs: --out contexts/<spec>.jsonl (qid, context)

Example:
  python experiments/protocols/build_pool_contexts.py --spec ratio_1to1
"""

from __future__ import annotations

import argparse
import time

from benerag.io import write_jsonl
from benerag.paths import canonical_split_path, protocol_context_path, source_questions_path, supporting_titles_path
from benerag.protocols.loading import read_pool_source, read_titles
from benerag.protocols.pool_contexts import POOL_CONTEXT_SPECS, build_pool_contexts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, choices=sorted(POOL_CONTEXT_SPECS))
    parser.add_argument("--source", default=str(source_questions_path()), help="CSV with qid, dataset, question, "
                        "source_document")
    parser.add_argument("--split", default=str(canonical_split_path()))
    parser.add_argument("--titles", default=str(supporting_titles_path()), help="supporting titles (partial)")
    parser.add_argument("--out", default=None, help="output JSONL (default contexts/<spec>.jsonl)")
    args = parser.parse_args()

    spec = POOL_CONTEXT_SPECS[args.spec]
    test, corpus = read_pool_source(args.source, args.split)
    titles = read_titles(args.titles) if spec.drop_supporting_paragraph else None
    started = time.time()

    def progress(dataset: str, n: int) -> None:
        if n % 1000 == 0:
            print(f"{args.spec}: {dataset} {n} contexts ({time.time() - started:.0f}s)", flush=True)

    records = build_pool_contexts(test, corpus, spec, titles, progress)
    out = write_jsonl(args.out or protocol_context_path(args.spec), records)
    print(f"{args.spec}: {len(records)} contexts -> {out}")


if __name__ == "__main__":
    main()
