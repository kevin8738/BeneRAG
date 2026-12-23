"""Table 15 Rowen row (Appendix G.5): Rowen-CL token overhead per test question (CPU).

Mean input and output tokens of Rowen's calls as recorded by the generator over all 10,000 test questions
(templated prompts, outputs including the stop token).

Inputs:  --questions rowen_questions_test.csv; --records Rowen shard files of rowen_generate.py
Outputs: --out rowen_token_overhead.json (read by experiments/cost/token_accounting.py)

Example:
  python experiments/baselines/rowen_token_overhead.py --records "outputs/baselines/rowen/rowen_shard*.jsonl"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.baselines import rowen
from benerag.io import expand_paths, read_records, read_table, write_json
from benerag.paths import baselines_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out = baselines_dir("rowen")
    ap.add_argument("--questions", type=Path, default=out / "rowen_questions_test.csv")
    ap.add_argument("--records", nargs="+", default=[str(out / "rowen_shard*.jsonl")])
    ap.add_argument("--out", type=Path, default=out / "rowen_token_overhead.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    questions = read_table(args.questions, keep_default_na=False).sort_values("order")
    records = read_records(expand_paths(args.records))
    if len(records) != len(questions):
        raise SystemExit(f"{len(records)} Rowen records for {len(questions)} questions")
    measured_in, measured_out = rowen.measured_overhead([records[q] for q in questions["qid"]])
    report = {
        "rowen_in_measured_all": measured_in,
        "rowen_out_measured_all": measured_out,
        "n_measured": len(questions),
    }
    write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
