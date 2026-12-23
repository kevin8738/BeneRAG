"""Appendix H.4 text: partial-evidence provenance, title-substring diagnostic and worst-case F1-gap bounds (CPU).

1. Replay the partial-evidence builder under the as-run, own-document and own-and-copies exclusion rules: how many
   final contexts still show the removed paragraph (own document / other documents) and how many contexts change.
2. '<title>:' substring diagnostic: share of canonical and partial-evidence HotpotQA contexts that name both / none
   of the two supporting titles, and the mechanism behind every partial context that still names both.
3. Worst-case bounds on BeneRAG's served-minus-RAG gap when the changed contexts may take any retrieval F1.
The replay rebuilds 4,185 contexts with BM25 (about 7 minutes).

Inputs:  --source base table; --split; --titles supporting titles; --partial-contexts and --canonical-contexts
         (build_pool_contexts.py); --answers partial-evidence rag_answers.parquet; --corpus gold answers;
         --canonical-frame; --router frozen router scores (default BeneRAG seed 42)
Outputs: --out-dir partial_evidence_audit.json, partial_evidence_replay.csv (or --replay-csv)

Example:
  python experiments/protocols/partial_evidence_audit.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.io import ScoreSource, read_table, write_json, write_table
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    protocol_answers_path,
    protocol_context_path,
    protocol_results_dir,
    run_stem,
    score_stem,
    source_questions_path,
    supporting_titles_path,
)
from benerag.protocols.collect import answer_scores
from benerag.protocols.inputs import read_contexts
from benerag.protocols.loading import frame_outcomes, frozen_thresholds, read_gold, read_pool_source, read_titles
from benerag.protocols.partial_evidence import (
    FIX_RULES,
    attribute_both,
    replay_partial_evidence,
    replay_summary,
    title_colon_containment,
    worst_case_gap_bounds,
)


def replay(args: argparse.Namespace, titles: dict) -> pd.DataFrame:
    if args.replay_csv and Path(args.replay_csv).exists():
        return read_table(args.replay_csv, keep_default_na=False)
    test, corpus = read_pool_source(args.source, args.split)
    started = time.time()

    def progress(n: int) -> None:
        if n % 500 == 0:
            print(f"replay {n} ({time.time() - started:.0f}s)", flush=True)

    result = replay_partial_evidence(test, corpus, titles, progress)
    write_table(args.replay_csv or f"{args.out_dir}/partial_evidence_replay.csv", result)
    return result


def bounds(args: argparse.Namespace, replayed: pd.DataFrame) -> dict[str, object]:
    outcomes = frame_outcomes(args.canonical_frame)
    test = outcomes["test"]
    router = ScoreSource.parse(args.router)
    tau = frozen_thresholds({router.name: router}, outcomes["val"])[router.name]
    hotpot = test.dataset_mask("hotpot_qa")
    qids = [q for q, h in zip(test.qids, hotpot, strict=True) if h]
    rag_by_qid = answer_scores(read_table(args.answers), read_gold(args.corpus))
    rag = np.array([rag_by_qid[q] for q in qids])
    decisions = router.load("test", test.qids)[hotpot] > tau
    out = {
        "router": router.name,
        "tau": tau,
        "n": len(qids),
        "rag_f1": float(rag.mean()),
        "served_f1": float(np.where(decisions, rag, test.llm[hotpot]).mean()),
        "rr": float(decisions.mean()),
    }
    for rule in FIX_RULES:
        changed = set(replayed.loc[replayed[f"changed_{rule}"] == 1, "qid"])
        out[rule] = worst_case_gap_bounds(decisions, test.llm[hotpot], rag, np.isin(qids, list(changed)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(source_questions_path()))
    parser.add_argument("--split", default=str(canonical_split_path()))
    parser.add_argument("--titles", default=str(supporting_titles_path()))
    parser.add_argument("--partial-contexts", default=str(protocol_context_path("partial_evidence")))
    parser.add_argument("--canonical-contexts", default=str(protocol_context_path("hotpot_canonical")))
    parser.add_argument("--answers", default=str(protocol_answers_path("partial_evidence")))
    parser.add_argument("--corpus", default=str(source_questions_path()), help="CSV with qid and gold_answers")
    parser.add_argument("--canonical-frame", default=str(canonical_frame_path()))
    parser.add_argument("--router", default=f"BeneRAG={score_stem(run_stem('benerag'))}")
    parser.add_argument("--replay-csv", default=None, help="reuse (or write) the per-question replay table")
    parser.add_argument("--out-dir", default=str(protocol_results_dir()))
    args = parser.parse_args()

    titles = read_titles(args.titles)
    replayed = replay(args, titles)
    partial = read_contexts(args.partial_contexts)
    containment = {
        "canonical": title_colon_containment(read_contexts(args.canonical_contexts), titles),
        "partial_evidence": title_colon_containment(partial, titles),
    }
    result = {
        "replay": replay_summary(replayed, partial),
        "containment": {k: {m: v for m, v in c.items() if m != "both_qids"} for k, c in containment.items()},
        "partial_both_attribution": attribute_both(replayed, containment["partial_evidence"]["both_qids"]),
        "bounds": bounds(args, replayed),
    }
    write_json(f"{args.out_dir}/partial_evidence_audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
