"""Tables I.1-I.4, the Appendix I.1 text and the Section 4.3 generator-matched diagnostic: Appendix I tables (CPU).

  generator_matched_errors   per generator: Always LLM / Always RAG F1, router RR and F1, F-C F1 at the matched
                             count, router - F-C with its paired CI (Table I.1)
  error_candidates           policy-independent candidate populations (Table I.2)
  exact                      unrounded subtype contributions to router - F-C (Table I.3; the conflicting-evidence
                             and sub-margin rows are printed to six decimals)
  source_error_uncertainty   source-generator counts, count differences and contributions with CIs (Table I.4)
  conflict / residual counts and the largest positive contribution per generator (Appendix I.1 text)
The generators are the source Qwen3.5-9B and the five unseen targets of Table I.1, Qwen2.5-7B among them. The case
frames are read back from their CSV files; the printed values use this CSV round trip.

Inputs:  --taxonomy-dir summary.json and cases_<generator>.csv of error_taxonomy.py
Outputs: --out appendix_i_tables.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.analysis.error_taxonomy import (
    CONFLICT,
    EXACT_ROWS,
    FC,
    OTHER,
    ROUTER,
    exact_contributions,
    matched_rate_row,
)
from benerag.io import read_json, write_json
from benerag.paths import errors_dir


def read_cases(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"qid": str}, encoding="utf-8-sig", keep_default_na=False)


def text_facts(result: dict) -> dict[str, object]:
    dist = result["distributions"]
    return {
        "conflict_counts": [dist[p]["harmful"][CONFLICT] for p in (ROUTER, FC)],
        "conflict_uncertain_short_answer": [
            dist[p]["conflict"]["conflict_uncertain_short_answer"] for p in (ROUTER, FC)
        ],
        "unassigned_residuals": {p: [dist[p]["harmful"][OTHER], dist[p]["missed"][OTHER]] for p in (ROUTER, FC)},
        "router_errors": {"missed": dist[ROUTER]["missed_total"], "harmful": dist[ROUTER]["harmful_total"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taxonomy-dir", type=Path, default=errors_dir("taxonomy"))
    ap.add_argument("--out", type=Path, default=errors_dir("appendix_i_tables.json"))
    args = ap.parse_args()
    summary = read_json(args.taxonomy_dir / "summary.json")
    results = summary["generators"]
    cases = {g: read_cases(args.taxonomy_dir / f"cases_{g}.csv") for g in results}
    source = summary["source"]
    write_json(
        args.out,
        {
            "row_labels": [row[0] for row in EXACT_ROWS],
            "exact": {g: exact_contributions(c) for g, c in cases.items()},
            "generator_matched_errors": {g: matched_rate_row(cases[g], r) for g, r in results.items()},
            "error_candidates": {g: r["eligible"] for g, r in results.items()},
            "source_error_uncertainty": results[source]["router_minus_fc"],
            "text_facts": {g: text_facts(r) for g, r in results.items()},
            "largest_positive_contribution": {g: r["largest_positive_contribution"] for g, r in results.items()},
        },
    )
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
