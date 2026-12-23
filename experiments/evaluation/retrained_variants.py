"""Tables 11, 13, 14 and Appendix E.2: retrained BeneRAG variants at their own validation thresholds.

  input_ablation     Table 11 (Appendix F.1; also the Weighted Q-B row of Table D.1)
  sample_count       Table 13 (Appendix G.1), number of no-retrieval samples K = 1 / 3 / 5
  benefit_margin     Table 14 (Appendix G.2), eps = 0.02 / 0.05 / 0.10 / 0.15, and the 143 changeable labels
  document_disjoint  Appendix E.2, document-disjoint 8:1:1 split (BeneRAG and Always RAG, evaluation size)

The runs are trained with experiments/router/train_router.py (tags txt-question / txt-samples / txt-qs, k1 / k5 on the
K = 1 / 5 frames, eps0.02 / eps0.10 / eps0.15, docsplit with the document-disjoint split map).

Reads:  the canonical frame and the K = 1 / K = 5 frames (--frame, --frame-k1, --frame-k5), the document-disjoint
        split map (--split-map) and the score files of the tagged runs (--scores-dir / --score-map).
Writes: <out-dir>/<table>.{json,md}.

Example:
    python experiments/evaluation/retrained_variants.py input_ablation --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.reporting import metric_table, write_result
from benerag.analysis.retrained_variants import TABLES, VariantContext
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.paths import document_split_path, evaluation_dir, router_frame_path

TITLES = {
    "input_ablation": "Observable-input ablation",
    "sample_count": "Number of no-retrieval samples",
    "benefit_margin": "Benefit-margin sensitivity",
    "document_disjoint": "Document-disjoint split",
}
COLUMNS = ["tau", "AUROC", "F1", "EM", "RR", "U_call"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=sorted(TABLES))
    add_input_arguments(ap)
    ap.add_argument("--frame-k1", default=str(router_frame_path(1)))
    ap.add_argument("--frame-k5", default=str(router_frame_path(5)))
    ap.add_argument(
        "--split-map", default=str(document_split_path()), help="qid, split map of the document-disjoint table"
    )
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    frames = {"canonical": args.frame, "k1": args.frame_k1, "k5": args.frame_k5}
    split_map = args.split_map if args.table == "document_disjoint" else None
    result = TABLES[args.table](VariantContext(registry_from_args(args), frames, split_map))
    lines = metric_table(result["rows"], COLUMNS)
    lines += [f"{k}: {v}" for k, v in result.items() if k != "rows"]
    write_result(args.out_dir, args.table, result, TITLES[args.table], lines)


if __name__ == "__main__":
    main()
