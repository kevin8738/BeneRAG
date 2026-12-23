"""Protocols of Appendices B.2, G.4 and H.3-H.8: merge and score a protocol's answers and build its router frame (CPU).

The protocol frame is the canonical frame with the protocol's retrieval branch; ``train_router.py --frame`` reads it
to retrain routers on protocol labels (Tables 3, 21, G.1 and H.4).

Inputs:  --inputs protocols/<name>/inputs.parquet; --parts-dir generated answer chunks; --canonical-frame;
         --corpus gold answers
Outputs: --answers-out protocols/<name>/rag_answers.parquet; for protocols with train / validation answers also
         --frame-out protocols/<name>/frame.parquet and frame_manifest.json

Example:
  python experiments/protocols/collect_rag_answers.py --protocol bge_pool
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import read_table, write_json, write_table
from benerag.paths import (
    canonical_frame_path,
    protocol_answers_path,
    protocol_frame_path,
    protocol_inputs_path,
    protocol_parts_dir,
    source_questions_path,
)
from benerag.protocols.collect import merge_answers, protocol_frame
from benerag.protocols.loading import read_gold
from benerag.protocols.registry import PROTOCOLS, get_protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    parser.add_argument("--inputs", default=None)
    parser.add_argument("--parts-dir", default=None)
    parser.add_argument("--answers-out", default=None)
    parser.add_argument("--frame-out", default=None)
    parser.add_argument("--canonical-frame", default=str(canonical_frame_path()))
    parser.add_argument("--corpus", default=str(source_questions_path()), help="CSV with qid and gold_answers")
    args = parser.parse_args()

    protocol = get_protocol(args.protocol)
    inputs = read_table(args.inputs or protocol_inputs_path(protocol.name))
    answers = merge_answers(inputs, Path(args.parts_dir) if args.parts_dir else protocol_parts_dir(protocol.name))
    out = write_table(args.answers_out or protocol_answers_path(protocol.name), answers)
    print(f"{protocol.name}: {len(answers)} answers -> {out}")
    if not protocol.retrainable:
        return
    frame = protocol_frame(read_table(args.canonical_frame), answers, read_gold(args.corpus))
    out = write_table(args.frame_out or protocol_frame_path(protocol.name), frame)
    write_json(
        Path(out).with_name("frame_manifest.json"),
        {
            "protocol": protocol.name,
            "rows": len(frame),
            "replaced": ["rag_f1", "rag_em", "y_benefit"],
            "n_by_split": frame["split"].value_counts().to_dict(),
            "benefit_rate": frame.groupby("split")["y_benefit"].mean().to_dict(),
        },
    )
    print(f"{protocol.name}: frame with {len(frame)} rows -> {out}")


if __name__ == "__main__":
    main()
