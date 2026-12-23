"""Appendix A.1: integrity audit of the raw branch outputs (split coverage, valid confidence responses on test).

Run it on the source generator's raw outputs (default) or, with ``--raw-dir``, on those of Qwen2.5-7B-Instruct, the
Table 4 / Appendix H.1 transfer target and Appendix H.9 source generator.

Inputs:  --raw-dir (generate_branches.py outputs) and the canonical split
Outputs: <outputs>/generation/raw_integrity.json (default)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.generation.integrity import raw_integrity
from benerag.io import write_json
from benerag.paths import canonical_split_path, output_path, raw_branches_dir
from benerag.router.frame import read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=raw_branches_dir())
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--out", type=Path, default=output_path("generation", "raw_integrity.json"))
    args = parser.parse_args()
    report = raw_integrity(args.raw_dir, read_split(args.split))
    write_json(args.out, report)
    conf = report["conf"]
    print(
        f"confidence first-token parse failures: {conf['strict_parse_fail']} "
        f"({conf['strict_fail_test']} of {conf['test_n']} test questions)"
    )


if __name__ == "__main__":
    main()
