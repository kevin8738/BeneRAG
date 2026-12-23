"""Appendix I.1 and Tables I.1-I.4: invocation errors (Eqs. (11)-(12)) by subtype vs common F-C, all six generators.

The frozen router (tau = 0.57) and the common F-C router ranked to the same retrieval count are compared on the source
generator and the five unseen generators of Table I.1 (Qwen2.5-7B, Llama-3.1-8B, EXAONE-3.5-2.4B, Phi-3.5-mini,
GPT-4.1). By default the generators are read from the default output layout of ``benerag.paths`` (source branch
outputs and router scores, the transfer target frames, observations and frozen-router scores). ``--generators``
takes a JSON file ``{"source": name, "order": [names], "generators": {name: spec}}`` instead, where each spec follows
``benerag.analysis.error_taxonomy.GeneratorSpec`` (relative paths are resolved against the data root).

Inputs:  --generators (optional); --split canonical split; --frame canonical router frame; --contexts distractor
         contexts JSONL; --provenance chunk_provenance.jsonl of chunk_provenance.py; --val-scores or --tau
Outputs: --out-dir summary.json (per generator: matched count, policy F1, candidate populations, error counts by
         category, subtype contributions with paired CIs, per-dataset counts; the source generator's fixed-decision
         stratum sensitivity; the largest positive contribution) and cases_<generator>.csv (one row per test question
         with the rule inputs, both policies' decisions and errors, and the assigned subtypes)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.analysis.error_taxonomy import (
    FC,
    ROUTER,
    GeneratorSpec,
    case_rows,
    generator_items,
    largest_positive_contribution,
    read_contexts,
    read_provenance,
    taxonomy,
)
from benerag.analysis.errors import stratum_sensitivity
from benerag.io import read_json, read_scores, read_table, write_json
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    data_path,
    distractor_contexts_path,
    errors_dir,
    merged_branch_outputs_path,
    observations_dir,
    qwen25_branch_outputs_path,
    run_stem,
    score_file,
    source_questions_path,
    transfer_dir,
)
from benerag.policy import source_threshold

# Row order of Table I.1: the source generator, then the unseen targets (Qwen2.5-7B is a target in Appendix I.1).
GENERATOR_ORDER = ("qwen35", "qwen25", "llama", "exaone", "phi", "gpt41")
OBSERVATION_TARGETS = ("llama", "exaone", "phi", "gpt41")


def resolve(path: str | None) -> str | None:
    """Absolute paths are kept; relative ones are read below the data root."""
    if path is None:
        return None
    return str(path) if Path(path).is_absolute() else str(data_path(path))


def default_config() -> tuple[str, list[str], dict[str, GeneratorSpec]]:
    """Generators at the default paths: the source branch outputs, the target frames, observations and scores."""
    targets, scores, obs = transfer_dir("targets"), transfer_dir("scores"), observations_dir()

    def target_scores(name: str) -> dict:
        return {"scores": (str(scores / f"{name}_test.csv"), "benerag"), "fc_scores": (str(scores / f"{name}_test.csv"), "fc"),
                "outcomes": str(targets / f"{name}_test.parquet")}

    specs = {"qwen35": GeneratorSpec("qwen35", (str(score_file(run_stem("benerag"), "test")), "score"),
                                     (str(score_file(run_stem("fc"), "test")), "score"),
                                     branch_table=str(merged_branch_outputs_path())),
             "qwen25": GeneratorSpec("qwen25", branch_table=str(qwen25_branch_outputs_path()),
                                     **target_scores("qwen25"))}
    for name in OBSERVATION_TARGETS:
        specs[name] = GeneratorSpec(name, gold=str(source_questions_path()), samples=str(obs / f"{name}_llm.jsonl"),
                                    extra_samples=str(obs / f"{name}_llm_extra.jsonl"),
                                    rag_answers=str(obs / f"{name}_rag.jsonl"), **target_scores(name))
    return "qwen35", list(GENERATOR_ORDER), specs


def load_config(path: Path | None) -> tuple[str, list[str], dict[str, GeneratorSpec]]:
    """Generator configuration from a JSON file, or the default paths when no file is given."""
    if path is None:
        return default_config()
    config = read_json(path)
    specs = {}
    for name, raw in config["generators"].items():
        spec = GeneratorSpec.from_dict(name, raw)
        for attr in ("branch_table", "outcomes", "gold", "samples", "extra_samples", "rag_answers"):
            setattr(spec, attr, resolve(getattr(spec, attr)))
        spec.scores = (resolve(spec.scores[0]), spec.scores[1])
        spec.fc_scores = (resolve(spec.fc_scores[0]), spec.fc_scores[1])
        specs[name] = spec
    return config["source"], list(config.get("order", specs)), specs


def test_qids(split_path: Path) -> list[str]:
    split = read_table(split_path)
    return split.loc[split.split.eq("test"), "qid"].tolist()


def source_features(frame_path: Path, qids: list[str]) -> pd.DataFrame:
    """Verbalized confidence and K=3 sample agreement (router inputs) of the source generator."""
    frame = read_table(frame_path, columns=["qid", "agreement_rate", "self_confidence_score"])
    return frame.set_index("qid").loc[qids]


def run(args: argparse.Namespace) -> None:
    source, order, specs = load_config(args.generators)
    qids = test_qids(args.split)
    tau = args.tau if args.tau is not None else source_threshold(args.frame, args.split, args.val_scores,
                                                                 args.val_column)
    contexts = read_contexts(args.contexts, qids)
    provenance = read_provenance(args.provenance)
    out_dir = Path(args.out_dir)
    results, source_cases = {}, None
    for name in order:
        spec = specs[name]
        cases, rescoring_error = case_rows(generator_items(spec, qids), contexts)
        if name == source:
            features = source_features(args.frame, qids)
            cases["conf"] = features.self_confidence_score.to_numpy(float)
            cases["agreement"] = features.agreement_rate.to_numpy(float)
        use_router = read_scores(spec.scores[0], qids, spec.scores[1]) > tau
        fc_scores = read_scores(spec.fc_scores[0], qids, spec.fc_scores[1])
        result, cases = taxonomy(cases, provenance, use_router, fc_scores)
        result["rescoring_max_abs_error"] = rescoring_error
        result["largest_positive_contribution"] = largest_positive_contribution(result)
        results[name] = result
        out_dir.mkdir(parents=True, exist_ok=True)
        cases.to_csv(out_dir / f"cases_{name}.csv", index=False, encoding="utf-8-sig")
        source_cases = cases if name == source else source_cases
        print(f"[taxonomy] {name}: RR {result['RR']} router - F-C {result['router_minus_fc']['total_F1_difference']}",
              flush=True)
    sensitivity = None
    if source_cases is not None:
        sensitivity = stratum_sensitivity(source_cases.n_samples_correct, source_cases.ctx_has_gold,
                                          source_cases.y0.to_numpy(), source_cases.y1.to_numpy(),
                                          source_cases[f"use_{ROUTER}"].to_numpy(bool),
                                          source_cases[f"use_{FC}"].to_numpy(bool))
    write_json(out_dir / "summary.json", {"tau": tau, "n": len(qids), "source": source, "generators": results,
                                          "sensitivity_source": sensitivity})
    print(f"-> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generators", type=Path, default=None,
                    help="JSON generator configuration (default: the outputs at the default paths)")
    ap.add_argument("--split", type=Path, default=canonical_split_path())
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    ap.add_argument("--provenance", type=Path, default=errors_dir("chunk_provenance.jsonl"))
    ap.add_argument("--tau", type=float, default=None, help="router threshold (default: selected on validation)")
    ap.add_argument("--val-scores", type=Path, default=score_file(run_stem("benerag"), "val"))
    ap.add_argument("--val-column", default="score")
    ap.add_argument("--out-dir", type=Path, default=errors_dir("taxonomy"))
    run(ap.parse_args())


if __name__ == "__main__":
    main()
