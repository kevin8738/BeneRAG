"""Eqs. (1)-(4) and the frames of Table 13: build the router frame from the merged branch outputs and the split.

One row per question: the serialized observation O(q) (Eq. (4), Appendix C.1), the branch scores y_0 / y_1 (Eq. (1))
of the majority answer of the first K samples and of the retrieval answer, z_ben (Eq. (3)) and the trigger features
of Appendix D.2. K = 3 is canonical (146,572 / 36,644 / 10,000 questions, Section 4.1); K = 1 and K = 5 give
Table 13. The split sizes are checked against the canonical ones.

Reads:  the merged branch-output CSV of the source generator (--merged) and the canonical split CSV (--split).
Writes: the router frame parquet (--out, default the K-sample frame of the data layout) and its .manifest.json.

Example:
    python experiments/router/build_frame.py --k 3
"""

from __future__ import annotations

import argparse
import logging

from benerag.io import sha256_file, write_json, write_table
from benerag.paths import canonical_split_path, merged_branch_outputs_path, router_frame_path
from benerag.router.frame import (
    CANONICAL_SPLIT_SIZES,
    K_SAMPLES,
    build_router_frame,
    check_split_sizes,
    read_merged_branch_outputs,
    read_split,
)

log = logging.getLogger("build_frame")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()), help="merged branch-output CSV")
    ap.add_argument("--split", default=str(canonical_split_path()), help="CSV with qid, split")
    ap.add_argument("--k", type=int, default=K_SAMPLES, help="number of sampled answers kept (paper: 3)")
    ap.add_argument("--out", help="output parquet (default: the router frame of K samples in the data layout)")
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args()
    merged = read_merged_branch_outputs(args.merged)
    frame = build_router_frame(merged, read_split(args.split), k=args.k)
    check_split_sizes(frame, CANONICAL_SPLIT_SIZES)
    out = write_table(args.out or router_frame_path(args.k), frame)
    manifest = {
        "rows": len(frame),
        "split_counts": frame["split"].value_counts().to_dict(),
        "k": args.k,
        "inputs_sha256": {"merged": sha256_file(args.merged), "split": sha256_file(args.split)},
        "frame_sha256": sha256_file(out),
    }
    write_json(out.with_suffix(".manifest.json"), manifest)
    log.info("%d rows -> %s", len(frame), out)


if __name__ == "__main__":
    main()
