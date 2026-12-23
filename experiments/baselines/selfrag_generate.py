"""Self-RAG rows of Tables D.1 and D.2 (Appendix D.3): Self-RAG answers and decisions on the test questions (GPU).

Self-RAG uses its own generator (selfrag_llama2_7b) with the aligned short-answer instruction; when it retrieves,
the first two chunks of the question's stored retrieval context (the same top-3 distractor-pool chunks the source
RAG branch saw) are scored by its critics. Test questions are split into interleaved shards (rows shard::n);
questions already in the shard file are skipped.

Inputs:  --merged merged branch outputs; --split-file canonical split; --contexts distractor contexts JSONL
Outputs: --out-dir selfrag_shard<shard>.jsonl (qid, dataset, answer, did_retrieve, retrieve_score)

Example:
  python experiments/baselines/selfrag_generate.py --shard 0 --num-shards 2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from benerag.baselines import selfrag
from benerag.io import append_records, iter_complete_records, read_records
from benerag.paths import (
    baselines_dir,
    canonical_split_path,
    distractor_contexts_path,
    merged_branch_outputs_path,
)
from benerag.router.frame import split_questions

PROMPT_STYLE = "aligned"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", type=Path, default=merged_branch_outputs_path())
    ap.add_argument("--split-file", type=Path, default=canonical_split_path())
    ap.add_argument(
        "--contexts",
        type=Path,
        default=distractor_contexts_path(),
        help="JSONL with qid and the joined retrieval context of each question",
    )
    ap.add_argument("--out-dir", type=Path, default=baselines_dir("selfrag"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def load_contexts(path: Path, qids: set[str]) -> dict[str, list[str]]:
    """Context chunks of the wanted questions."""
    return {
        str(r["qid"]): selfrag.split_context(r["context"]) for r in iter_complete_records(path) if str(r["qid"]) in qids
    }


def main() -> None:
    args = parse_args()
    rows = split_questions(args.merged, args.split_file, "test").iloc[args.shard :: args.num_shards]
    rows = rows.head(args.limit) if args.limit else rows
    out_path = args.out_dir / f"selfrag_shard{args.shard}.jsonl"
    done = set(read_records([out_path])) if out_path.exists() else set()
    todo = rows[~rows["qid"].isin(done)]
    contexts = load_contexts(args.contexts, set(todo["qid"]))
    engine = selfrag.SelfRAGEngine(args.device, PROMPT_STYLE)
    start = time.time()
    for i, row in enumerate(todo.itertuples(index=False), 1):
        chunks = contexts.get(row.qid, [])
        result = selfrag.answer_question(engine, str(row.question), lambda k, c=chunks: c[:k])
        append_records(out_path, [{"qid": row.qid, "dataset": row.dataset, **result}])
        if i % 50 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} questions ({(time.time() - start) / i:.2f} s/question)")


if __name__ == "__main__":
    main()
