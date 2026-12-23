"""Table 2 (source-domain rows): per-dataset quality of seed-42 BeneRAG on the held-out questions.

SQuAD, HotpotQA and AdversarialQA test questions; seed-42 BeneRAG at its pooled validation tau (0.57): n, Always LLM
F1, Always RAG F1, BeneRAG F1 and BeneRAG RR per dataset.

Reads:  the router frame and the score files benerag_s42 (--scores-dir / --score-map).
Writes: <out-dir>/dataset_rows.{json,md}.

Example:
    python experiments/evaluation/dataset_rows.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.dataset_rows import dataset_rows
from benerag.analysis.decisions import frozen_decisions
from benerag.analysis.reporting import metric_table, write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.paths import evaluation_dir
from benerag.router.frame import load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    use, tau = frozen_decisions(registry_from_args(args), val, test)
    rows = dataset_rows(test, use)
    write_result(
        args.out_dir,
        "dataset_rows",
        {"tau": tau, "rows": rows},
        "Dataset-level rows (source domains)",
        metric_table(rows, ["n", "Always LLM", "Always RAG", "BeneRAG", "RR"], first="Dataset"),
    )


if __name__ == "__main__":
    main()
