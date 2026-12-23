"""Directory layout: split lists (``splits/``), inputs (``BENERAG_DATA``) and outputs (``BENERAG_OUTPUTS``).

Every script takes explicit paths; the defaults below make the default output of each step the default input of the
next one. The data and output roots are read from the environment when a function is called (defaults ``./data`` and
``./outputs``); the split lists are part of the repository and are found next to the package. Everything under the
data root is written by the script named next to it, starting from the public datasets (Hugging Face datasets go to
the ``datasets`` cache).

    splits/                                  qid list in the repository (columns ``qid, split``)
      canonical_split.csv                    canonical train / val / test split (Appendix A.3);
                                             experiments/data/build_canonical_split.py documents the draw
    data/
      raw/                                   experiments/data/download_raw_sources.py
        natural_questions/dev/               Natural Questions validation shards (pinned Hub commit)
        musique/musique_ans_v1.0_dev.jsonl   MuSiQue-Ans dev questions (official data archive)
      corpus/
        source_questions.csv                 experiments/data/build_source_questions.py (SQuAD v1.1, HotpotQA,
                                             AdversarialQA; the source corpus of every step)
        hotpot_supporting_titles.json        experiments/data/build_supporting_titles.py
        document_disjoint_split.csv          experiments/data/build_document_split.py (Appendix E.2)
      contexts/
        distractor_contexts_dist5.jsonl      experiments/data/build_distractor_contexts.py (canonical 1:5 contexts)
        <variant>.jsonl                      experiments/protocols/build_pool_contexts.py
      bge_pool/{test,trainval}/              experiments/data/build_bge_pools.py
      shared_corpus/                         experiments/data/build_shared_corpus_index.py, choose_context_budget.py
      branches/
        inputs.parquet                       experiments/data/build_source_inputs.py
        raw/                                 experiments/generation/generate_branches.py (source generator)
        merged_branch_outputs_qwen35_9b.csv  experiments/data/merge_branch_outputs.py
        greedy_no_retrieval_test.jsonl       experiments/generation/generate_greedy_answers.py
        raw_qwen25_7b/                       experiments/generation/generate_branches.py --generator qwen25_7b
        merged_branch_outputs_qwen25_7b.csv  experiments/data/merge_branch_outputs.py --generator qwen25_7b
                                             (Qwen2.5-7B-Instruct: Table 4 target, Appendix H.9 source)
      frames/
        router_frame_qwen35_9b[_k<K>].parquet  experiments/router/build_frame.py
        router_frame_qwen25_7b.parquet       experiments/router/build_frame.py (Qwen2.5-7B-Instruct, Appendix H.9)
      targets/
        qid_sets.json, inputs.jsonl          experiments/data/build_target_inputs.py
        observations/                        experiments/generation/generate_branches.py, generate_api_observations.py
      transfer/<dataset>[_<n>]/              experiments/data/build_transfer_set.py
      transfer/suite/<dataset>/              experiments/data/build_suite_inputs.py, generate_branches.py,
                                             build_suite_frames.py
      repeats/                               experiments/generation/generate_repeats.py
    outputs/
      router/scores/<stem>_{val,test}.csv    experiments/router/train_router.py; stem = <estimator>[_<tag>]_s<seed>
      router/checkpoints/<stem>.pt           experiments/router/train_router.py --save-ckpt
      evaluation/                            experiments/evaluation/*
      baselines/<baseline>/                  experiments/baselines/*
      protocols/<protocol>/, protocols/results/   experiments/protocols/*
      transfer/{targets,scores,dataset_scores,results}/   experiments/transfer/*
      errors/                                experiments/errors/*
      cost/{token_accounting,joint_cost,execution_benchmark}/   experiments/cost/*
      generation/, data/                     integrity audit and dataset statistics
      figures/                               experiments/figures/*
"""

from __future__ import annotations

import os
from pathlib import Path

from benerag.router import REFERENCE_SEED

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ENV = "BENERAG_DATA"
OUTPUTS_ENV = "BENERAG_OUTPUTS"
SOURCE_TAG = "qwen35_9b"


def data_root() -> Path:
    """Root directory of all inputs (env ``BENERAG_DATA``, default ``./data``)."""
    return Path(os.environ.get(DATA_ENV, "data"))


def outputs_root() -> Path:
    """Root directory of all outputs (env ``BENERAG_OUTPUTS``, default ``./outputs``)."""
    return Path(os.environ.get(OUTPUTS_ENV, "outputs"))


def data_path(*parts: str | Path) -> Path:
    """Path below the data root."""
    return data_root().joinpath(*parts)


def output_path(*parts: str | Path) -> Path:
    """Path below the outputs root."""
    return outputs_root().joinpath(*parts)


# ----------------------------------------------------------------------------- split lists
def splits_dir() -> Path:
    """``splits/`` of the repository: the qid lists of the splits."""
    return REPO_ROOT / "splits"


def canonical_split_path() -> Path:
    """CSV with columns ``qid, split`` (train / val / test) of the canonical split (Appendix A.3)."""
    return splits_dir() / "canonical_split.csv"


# ----------------------------------------------------------------------------- corpus, contexts
def raw_sources_dir() -> Path:
    """Raw dataset files that are not read through ``datasets`` (NQ validation shards, MuSiQue-Ans dev JSONL)."""
    return data_path("raw")


def source_questions_path() -> Path:
    """Source corpus: question table of the three source datasets (229,021 rows), built from Hugging Face."""
    return data_path("corpus", "source_questions.csv")


def supporting_titles_path() -> Path:
    """JSON map qid -> HotpotQA supporting-paragraph titles of the canonical test questions."""
    return data_path("corpus", "hotpot_supporting_titles.json")


def document_split_path() -> Path:
    """CSV with columns ``qid, split`` of the document-disjoint split (Appendix E.2)."""
    return data_path("corpus", "document_disjoint_split.csv")


def distractor_contexts_path() -> Path:
    """JSONL of the canonical 1:5 BM25 distractor contexts (``qid``, ``context``, ``n_own``, ``n_dist``)."""
    return data_path("contexts", "distractor_contexts_dist5.jsonl")


def contexts_path(name: str) -> Path:
    """``qid -> context`` JSONL of a pool-context variant."""
    return data_path("contexts", f"{name}.jsonl")


def bge_pool_dir(part: str | None = None) -> Path:
    """BGE-mined candidate pools and their contexts (``part``: test or trainval)."""
    return data_path("bge_pool", part) if part else data_path("bge_pool")


def shared_corpus_dir() -> Path:
    """Shared SQuAD passage index, cached retrieval and context budget."""
    return data_path("shared_corpus")


# ----------------------------------------------------------------------------- source branch outputs and frames
def source_inputs_path() -> Path:
    """Source-generator inputs (qid, question, context) of the canonical split, in corpus order."""
    return data_path("branches", "inputs.parquet")


def raw_branches_dir() -> Path:
    """Raw source-generator outputs per job and shard, with their generation settings."""
    return data_path("branches", "raw")


def merged_branch_outputs_path() -> Path:
    """Merged no-retrieval / retrieval branch outputs of the source generator (one row per question)."""
    return data_path("branches", f"merged_branch_outputs_{SOURCE_TAG}.csv")


def greedy_answers_path() -> Path:
    """Greedy no-retrieval answers of the source generator on the canonical test questions."""
    return data_path("branches", "greedy_no_retrieval_test.jsonl")


def router_frame_path(k: int = 3) -> Path:
    """Router frame built from the merged branch outputs with the first ``k`` samples (canonical K = 3)."""
    suffix = "" if k == 3 else f"_k{k}"
    return data_path("frames", f"router_frame_{SOURCE_TAG}{suffix}.parquet")


def canonical_frame_path() -> Path:
    """The canonical router frame (K = 3)."""
    return router_frame_path(3)


def qwen25_raw_dir() -> Path:
    """Raw branch outputs of Qwen2.5-7B-Instruct per job and shard: the Table 4 / Appendix H.1 transfer target and
    the Appendix H.9 source generator."""
    return data_path("branches", "raw_qwen25_7b")


def qwen25_branch_outputs_path() -> Path:
    """Merged branch outputs of Qwen2.5-7B-Instruct on the canonical split (Appendix H.9; five samples for
    Appendix I)."""
    return data_path("branches", "merged_branch_outputs_qwen25_7b.csv")


def qwen25_frame_path() -> Path:
    """Router frame of Qwen2.5-7B-Instruct on the canonical split (Appendix H.9 / Table H.6)."""
    return data_path("frames", "router_frame_qwen25_7b.parquet")


# ----------------------------------------------------------------------------- transfer inputs
def targets_dir() -> Path:
    """Question sets and generator inputs of the target generators."""
    return data_path("targets")


def observations_dir() -> Path:
    """Stored target-generator outputs ``<target>_{llm,conf,rag}.jsonl``."""
    return data_path("targets", "observations")


def transfer_set_dir(name: str) -> Path:
    """One dataset-transfer question set (``questions.parquet``, ``contexts.jsonl``, ``build_audit.json``)."""
    return data_path("transfer", name)


def suite_dir(name: str) -> Path:
    """Source-generator inputs, outputs and router frame of one dataset-transfer set."""
    return data_path("transfer", "suite", name)


def development_qids_path() -> Path:
    """The 2,000-question TriviaQA development subset (``build_transfer_set.py --dataset triviaqa --n 2000``)."""
    return transfer_set_dir("triviaqa_2000") / "questions.parquet"


def repeats_dir() -> Path:
    """Repeated no-retrieval generations of the within-question analysis."""
    return data_path("repeats")


# ----------------------------------------------------------------------------- router outputs
def run_stem(estimator: str, seed: int = REFERENCE_SEED, tag: str = "") -> str:
    """File stem of a trained router: ``<estimator>[_<tag>]_s<seed>``."""
    return f"{estimator}_{tag}_s{seed}" if tag else f"{estimator}_s{seed}"


def scores_dir() -> Path:
    """Router score CSVs written by ``experiments/router/train_router.py``."""
    return output_path("router", "scores")


def checkpoints_dir() -> Path:
    """Router checkpoints."""
    return output_path("router", "checkpoints")


def score_stem(stem: str) -> Path:
    """Path prefix of a score pair ``<stem>_val.csv`` / ``<stem>_test.csv`` in the scores directory."""
    return scores_dir() / stem


def score_file(stem: str, split: str) -> Path:
    """Score CSV of one split of a router run."""
    return scores_dir() / f"{stem}_{split}.csv"


def checkpoint_path(stem: str) -> Path:
    """Saved checkpoint of a router run."""
    return checkpoints_dir() / f"{stem}.pt"


# ----------------------------------------------------------------------------- analysis outputs
def evaluation_dir(*parts: str) -> Path:
    """Evaluation tables and statistics."""
    return output_path("evaluation", *parts)


def baselines_dir(*parts: str) -> Path:
    """Outputs of the adaptive-retrieval baselines."""
    return output_path("baselines", *parts)


def protocol_dir(name: str) -> Path:
    """Inputs, generated answers and router frame of one retrieval protocol."""
    return output_path("protocols", name)


def protocol_results_dir() -> Path:
    """Protocol tables and statistics."""
    return output_path("protocols", "results")


def protocol_inputs_path(name: str) -> Path:
    """RAG inputs of one protocol (``experiments/protocols/prepare_rag_inputs.py``)."""
    return protocol_dir(name) / "inputs.parquet"


def protocol_parts_dir(name: str) -> Path:
    """Generated answer chunks of one protocol and their done markers."""
    return protocol_dir(name) / "parts"


def protocol_answers_path(name: str) -> Path:
    """Merged generated retrieval answers of one protocol."""
    return protocol_dir(name) / "rag_answers.parquet"


def protocol_frame_path(name: str) -> Path:
    """Router frame of one protocol (canonical frame with the protocol's retrieval branch)."""
    return protocol_dir(name) / "frame.parquet"


def protocol_context_path(name: str) -> Path:
    """``qid -> context`` file a protocol reads: the canonical contexts, a BGE pool, or a pool-context variant."""
    registered = {"canonical_dist5": distractor_contexts_path,
                  "bge_pool_trainval": lambda: bge_pool_dir("trainval") / "contexts.jsonl",
                  "bge_pool_test": lambda: bge_pool_dir("test") / "contexts.jsonl"}
    return registered[name]() if name in registered else contexts_path(name)


def transfer_dir(*parts: str) -> Path:
    """Generator- and dataset-transfer outputs (targets, scores, dataset_scores, results)."""
    return output_path("transfer", *parts)


def errors_dir(*parts: str) -> Path:
    """Routing-error analysis outputs."""
    return output_path("errors", *parts)


def cost_dir(*parts: str) -> Path:
    """Token accounting, joint cost and execution-benchmark outputs."""
    return output_path("cost", *parts)


def figures_dir() -> Path:
    """Manuscript figures."""
    return output_path("figures")
