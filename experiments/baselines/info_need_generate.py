"""Appendix D.4: information-need generations of the source generator for the probability and Yes/No prompts (GPU).

Probability and Yes/No outputs for the validation and test questions, greedy, in batches of 64; the run resumes
after the questions already written.

Inputs:  --frame canonical router frame (splits); --merged merged branch outputs (question text)
Outputs: --out-dir generation_settings.json and gen_{val,test}.jsonl

Example:
  python experiments/baselines/info_need_generate.py --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.baselines import info_need
from benerag.io import append_records, read_records, read_table, write_json
from benerag.paths import baselines_dir, canonical_frame_path, merged_branch_outputs_path
from benerag.router.frame import load_split

KINDS = ("probability", "yes_no")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--merged", type=Path, default=merged_branch_outputs_path(), help="question text per qid")
    ap.add_argument("--out-dir", type=Path, default=baselines_dir("info_need"))
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def questions(merged: Path) -> dict[str, str]:
    """Question text per qid."""
    table = read_table(merged, columns=["qid", "question"], keep_default_na=False).drop_duplicates("qid")
    return dict(zip(table["qid"], table["question"], strict=True))


def main() -> None:
    args = parse_args()
    text = questions(args.merged)
    generator = info_need.InfoNeedGenerator(args.device)
    write_json(
        args.out_dir / "generation_settings.json", {"prompts": info_need.PROMPTS, "decoding": generator.settings()}
    )
    for split in args.splits:
        path = args.out_dir / f"gen_{split}.jsonl"
        done = set(read_records([path])) if path.exists() else set()
        todo = [q for q in load_split(args.frame, split, ("qid", "split"))["qid"] if q not in done]
        for start in range(0, len(todo), info_need.BATCH_SIZE):
            batch = todo[start : start + info_need.BATCH_SIZE]
            raw = {kind: generator.run(kind, [text[q] for q in batch]) for kind in KINDS}
            append_records(
                path,
                [
                    {"qid": q, "prob_raw": p, "yn_raw": y}
                    for q, p, y in zip(batch, raw["probability"], raw["yes_no"], strict=True)
                ],
            )


if __name__ == "__main__":
    main()
