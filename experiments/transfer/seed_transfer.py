"""Appendix H.1 (five-seed paragraph): frozen-policy transfer gain over the five BeneRAG training seeds.

Each seed's router is frozen at its own source-validation threshold and applied to the six targets. Target scores
are the columns written by ``score_targets.py``: ``benerag`` for seed 42 and ``benerag_s<seed>`` for the other seeds.

Inputs:  target frames and scores, source validation scores benerag_s<seed>_val.csv, canonical frame and split
Outputs: <out-dir>/seed_transfer.json (unrounded) and seed_transfer.md

Example:
    python experiments/transfer/seed_transfer.py --seeds 42,43,44,45,46
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import read_table, write_json
from benerag.paths import canonical_frame_path, canonical_split_path, run_stem, score_file, transfer_dir
from benerag.policy import source_threshold
from benerag.router import REFERENCE_SEED
from benerag.transfer.report import num, signed, table
from benerag.transfer.scoring import read_score_column
from benerag.transfer.seeds import SEEDS, seed_summary
from benerag.transfer.targets import LABELS, TARGETS, canonical_qids


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--split", default=str(canonical_split_path()))
    ap.add_argument("--frame", default=str(canonical_frame_path()))
    ap.add_argument("--frames-dir", default=str(transfer_dir("targets")))
    ap.add_argument("--scores-dir", default=str(transfer_dir("scores")))
    ap.add_argument("--out-dir", default=str(transfer_dir("results")))
    return ap.parse_args()


def target_column(seed: int) -> str:
    """Score-file column of a seed's router."""
    return "benerag" if seed == REFERENCE_SEED else f"benerag_s{seed}"


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s]
    qids = canonical_qids(args.split, "test")
    taus = {s: source_threshold(args.frame, args.split, score_file(run_stem("benerag", s), "val")) for s in seeds}
    results = {}
    for name in TARGETS:
        frame = read_table(Path(args.frames_dir) / f"{name}_test.parquet").set_index("qid").reindex(qids)
        path = Path(args.scores_dir) / f"{name}_test.csv"
        scores = {s: read_score_column(path, target_column(s), qids) for s in seeds}
        results[name] = seed_summary(frame["llm_f1"].to_numpy(float), frame["rag_f1"].to_numpy(float), scores, taus)
    out = Path(args.out_dir)
    write_json(out / "seed_transfer.json", {"taus": taus, "targets": results})
    rows = [[LABELS[n], f"{signed(r['dF1_mean'])} +- {num(r['dF1_sd'])}", f"{r['p_two_sided']:.3g}",
             f"{r['n_pos']}/{len(seeds)}"] for n, r in results.items()]
    lines = ["# Frozen BeneRAG transfer over training seeds", "",
             "Thresholds: " + ", ".join(f"seed {s} {t:.2f}" for s, t in taus.items()), "",
             *table(["Target", "dF1 vs Always RAG (mean +- SD)", "t-test p", "seeds > 0"], rows)]
    (out / "seed_transfer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'seed_transfer.json'}")


if __name__ == "__main__":
    main()
