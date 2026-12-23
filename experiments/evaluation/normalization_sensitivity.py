"""Table 10 and Appendix E.3: normalization sensitivity of the benefit labels and the fixed BeneRAG policy.

The cached no-retrieval (majority of samples 1-3) and retrieval answers of the canonical test questions are
rescored with the official SQuAD normalization; the seed-42 BeneRAG decisions at tau 0.57 stay fixed.

Reads:  the router frame, the score files benerag_s42 and the merged branch outputs (--merged).
Writes: <out-dir>/normalization_sensitivity.{json,md}.

Example:
    python experiments/evaluation/normalization_sensitivity.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.decisions import frozen_decisions
from benerag.analysis.normalization import normalization_sensitivity
from benerag.analysis.reporting import markdown_table, write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.io import read_branch_outputs
from benerag.paths import evaluation_dir, merged_branch_outputs_path
from benerag.router.frame import load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()))
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    use, tau = frozen_decisions(registry_from_args(args), val, test)
    result = normalization_sensitivity(test, read_branch_outputs(args.merged, test["qid"]), use)
    lines = [f"Label flips {result['n_flipped']} of {result['n']} ({result['label_flip_rate']:.4f}); tau {tau}.", ""]
    lines += markdown_table(["Normalization", "BeneRAG", "Always RAG", "BeneRAG - Always RAG"],
                            [[k, r["BeneRAG"], r["Always RAG"], r["BeneRAG - Always RAG"]]
                             for k, r in ((k, result[k]) for k in ("canonical", "official"))])
    lines += [""] + markdown_table(["Dataset", "BeneRAG official", "Always RAG official"],
                                   [[d, r["BeneRAG official"], r["Always RAG official"]]
                                    for d, r in result["per_dataset"].items()])
    write_result(args.out_dir, "normalization_sensitivity", {"tau": tau, **result}, "Normalization sensitivity", lines)


if __name__ == "__main__":
    main()
