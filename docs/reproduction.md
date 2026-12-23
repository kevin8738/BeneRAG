# Reproducing BeneRAG

These commands correspond to the [ICLR 2027 paper](https://openreview.net/forum?id=PSHrXIB1Va), including
its appendices. Use the [manuscript map](manuscript_map.md) to find the script, inputs and expected values for
any table or figure. Run the Bash examples from the repository root after [installation](../README.md#installation).
They assume the default `data/` and `outputs/` directories and a CUDA GPU for generation and training.

## Resuming a run

Keep the settings files beside the generated data. Rerun the same command to resume an interrupted job.
If inputs or settings change, or old files lack the information needed to verify them, keep those files and
choose a fresh output location. A new run that uses an API can incur charges.

- Branch and API generation record the ordered inputs and generation settings beside the output. Use
  `--out` for a separate file. Partial runs with `--limit` or `--set` default to a `checks/` subdirectory,
  except for the extra test samples in Appendix I.1, which keep their `*_llm_extra.jsonl` paths.
- Use the same `--parts-dir` for protocol generation and collection. Every worker must use the same
  input order, model revision, decoding settings and batch size.
- For semantic evaluation, use the same `--merged`, `--frame` and `--out-dir` across `prepare`, `judge` and
  `score`. A retry requests only missing judgments. A different set of answers requires a fresh output directory.
- Training protects existing scores, run records and checkpoints. Use a new `--tag` for a separate run.
  Pass `--overwrite` only to replace the corresponding outputs deliberately.

## Exact budgets and ties

The 30%, 50% and 70% comparisons use successive draws from a fresh NumPy generator seeded with 42
for each score vector. The 50% comparison in Appendix H.6 therefore keeps the second draw even when
reported alone. Table 18 and the matched-count control in Appendix I.1 each use a standalone draw.
This distinction matters only when equal scores straddle the cutoff.

## Canonical inputs

Start with the [quickstart](../README.md#quickstart) through step 3, including training the seed-42 router.
Keep downloaded checkpoints separate from retraining runs. The fixed split contains 146,572 training, 36,644
validation and 10,000 test questions. Appendix A.3 describes the original draw. The optional
`experiments/data/build_canonical_split.py` checks a redraw from the original Qwen2.5 benefit labels.

```bash
python experiments/generation/raw_integrity.py
python experiments/router/token_lengths.py
python experiments/data/dataset_composition.py
python experiments/data/pool_statistics.py
python experiments/data/build_document_split.py
python experiments/router/build_frame.py --k 1
python experiments/router/build_frame.py --k 5
python experiments/generation/generate_greedy_answers.py
python experiments/generation/generate_repeats.py
```

## Router training

Tables 8 and 9 require 22 test score files. The quickstart creates one. The following runs produce the other
21, including the additional F-B run on the same device as BeneRAG. Train the ordinary F-B and the same-device
control in their respective environments when reproducing the hardware comparison in Appendix D.1.
Training also writes validation scores for threshold selection.

```bash
for seed in 43 44 45 46; do
    python experiments/router/train_router.py --estimator benerag --seed "$seed" --save-ckpt
done
for estimator in qb fc fb; do
    python experiments/router/train_router.py --estimator "$estimator" --seed 42 --save-ckpt
    for seed in 43 44 45 46; do
        python experiments/router/train_router.py --estimator "$estimator" --seed "$seed"
    done
done
python experiments/router/train_router.py --estimator qc --seed 42 --save-ckpt
python experiments/router/train_router.py --estimator fb --tag same-device --save-ckpt
python experiments/evaluation/exact_budget_tables.py
python experiments/evaluation/threshold_sweep.py
```

The remaining training runs cover the weighted question-only control, input and sample-count ablations,
benefit margins and document-disjoint split (Table D.1, Tables 11, 13 and 14, Appendix E.2).

```bash
python experiments/router/train_router.py --estimator qb_weighted
for variant in question samples qs; do
    python experiments/router/train_router.py --estimator benerag --text-variant "$variant" --tag "txt-$variant"
done
for k in 1 5; do
    python experiments/router/train_router.py --estimator benerag \
        --frame "data/frames/router_frame_qwen35_9b_k$k.parquet" --tag "k$k"
done
for eps in 0.02 0.10 0.15; do
    python experiments/router/train_router.py --estimator benerag --eps "$eps" --tag "eps$eps"
done
python experiments/router/train_router.py --estimator benerag \
    --split-map data/corpus/document_disjoint_split.csv --tag docsplit
```

## Source evaluation and ablations

```bash
python experiments/evaluation/supervision_diagnostics.py
python experiments/evaluation/five_seed_test_evaluation.py
python experiments/evaluation/dataset_rows.py
for table in input_ablation sample_count benefit_margin document_disjoint; do
    python experiments/evaluation/retrained_variants.py "$table"
done
python experiments/evaluation/per_dataset_threshold.py
python experiments/evaluation/normalization_sensitivity.py
python experiments/evaluation/greedy_substitution.py
python experiments/evaluation/confidence_calibration.py
python experiments/evaluation/confidence_ablation.py
python experiments/evaluation/input_swap.py score --checkpoint outputs/router/checkpoints/benerag_s42.pt
python experiments/evaluation/input_swap.py analyze
ckpt=outputs/router/checkpoints
python experiments/evaluation/within_question.py score \
    --checkpoint "benerag=$ckpt/benerag_s42.pt" --checkpoint "fc=$ckpt/fc_s42.pt" \
    --checkpoint "fb=$ckpt/fb_s42.pt" --checkpoint "qb=$ckpt/qb_s42.pt" \
    --checkpoint "fb_same-device=$ckpt/fb_same-device_s42.pt"
python experiments/evaluation/within_question.py analyze
python experiments/figures/matched_budget.py
```

**Paid API · Table 1.** The judge step sends 1,000 requests using `OPENAI_API_KEY`.

```bash
python experiments/evaluation/semantic_judge.py prepare
python experiments/evaluation/semantic_judge.py judge --confirm-api
python experiments/evaluation/semantic_judge.py score
```

## Baselines

These runs supply Tables D.1–D.2, Figure 3 and the cost measurements. Keep Adaptive-RAG and SKR checkpoints
for the execution benchmark.

```bash
python experiments/baselines/selfrag_generate.py
python experiments/baselines/seakr_probe.py prepare
python experiments/baselines/seakr_probe.py generate
python experiments/baselines/seakr_probe.py merge
python experiments/baselines/rowen_generate.py prepare
python experiments/baselines/rowen_generate.py generate
python experiments/baselines/rowen_token_overhead.py
python experiments/baselines/adaptive_rag_train.py --save-checkpoints
python experiments/baselines/skr_train.py
python experiments/baselines/info_need_generate.py
python experiments/baselines/info_need_evaluate.py
python experiments/evaluation/canonical_comparison.py
python experiments/figures/main_results.py
```

## Dataset transfer

Table 2 and Appendix H.7 use frozen source routers. The 2,000 development questions are excluded from the
reported TriviaQA result. Use the first no-retrieval answer from each dataset for its own confidence prompt.

```bash
python experiments/data/download_raw_sources.py
python experiments/data/build_transfer_set.py --dataset triviaqa --n 2000
for dataset in triviaqa nq musique; do
    python experiments/data/build_transfer_set.py --dataset "$dataset"
done
python experiments/data/build_suite_inputs.py
for dataset in triviaqa nq musique; do
    suite="data/transfer/suite/$dataset"
    python experiments/generation/generate_branches.py --inputs "$suite/inputs.parquet" \
        --job llm --out "$suite/llm.jsonl"
    python experiments/generation/generate_branches.py --inputs "$suite/inputs.parquet" \
        --job conf --first-samples "$suite/llm.jsonl" --out "$suite/conf.jsonl"
    python experiments/generation/generate_branches.py --inputs "$suite/inputs.parquet" \
        --job rag --out "$suite/rag.jsonl"
done
python experiments/data/build_suite_frames.py
python experiments/transfer/score_dataset_transfer.py --device cuda:0
python experiments/transfer/dataset_transfer.py
```

## Generator transfer

Cache the pinned revisions for Table 4 and Appendix H. Llama requires approved Hugging Face access.
The EXAONE loader uses the model repository's Python code at its pinned revision. For the canonical and
Qwen2.5 branches, `merge_branch_outputs.py` reads the shards directly. For sharded target or dataset-transfer
runs, use `merge_generation_shards.py` to restore input order before the next step.

```bash
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28
hf download meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659
hf download microsoft/Phi-3.5-mini-instruct --revision 2fe192450127e6a83f7441aef6e3ca586c338b77
hf download LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --revision ccce25bd39c141fe053e0bc75818a8f5fe962802
python experiments/data/build_target_inputs.py
for generator in qwen25_7b llama phi exaone; do
    for job in llm conf rag; do
        python experiments/generation/generate_branches.py --generator "$generator" --job "$job"
    done
done
python experiments/data/merge_branch_outputs.py --generator qwen25_7b
python experiments/router/build_frame.py --merged data/branches/merged_branch_outputs_qwen25_7b.csv \
    --out data/frames/router_frame_qwen25_7b.parquet
for estimator in qb fc fb; do
    python experiments/router/train_router.py --estimator "$estimator" \
        --frame data/frames/router_frame_qwen25_7b.parquet --tag qwen25
done
python experiments/transfer/source_generator_comparison.py
```

The open-weight target input order preserves the original generation batches. Only canonical test rows enter
the transfer evaluation. The three Qwen2.5 training runs above supply the separate source-generator comparison
in Table H.6.

**Paid API · GPT-4.1 and Claude Sonnet 4.5.** Set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` for these two
targets. Each command skips completed rows. If a request fails, rerun the same command to fill in missing
rows before starting the next job.

```bash
for job in llm conf rag; do
    python experiments/generation/generate_api_observations.py --generator gpt41 --job "$job" --confirm-api || break
done
for job in llm conf_requery rag; do
    python experiments/generation/generate_api_observations.py --generator claude --job "$job" --confirm-api || break
done
```

After all six targets have outputs, score each frozen router and run the transfer analyses.

```bash
python experiments/transfer/build_target_frames.py
python experiments/transfer/score_targets.py --device cuda:0
for seed in 43 44 45 46; do
    name="benerag_s$seed"
    python experiments/transfer/score_targets.py --device cuda:0 \
        --router "$name=outputs/router/checkpoints/$name.pt" \
        --gate-scores "$name=outputs/router/scores/${name}_test.csv"
done
python experiments/transfer/generator_transfer.py
python experiments/transfer/threshold_calibration.py
python experiments/transfer/question_only_control.py
python experiments/transfer/seed_transfer.py
```

## Retrieval protocols

Tables 3, 6, 19–21, G.1 and H.4–H.5 vary the retrieval branch. Keep the source no-retrieval
answers fixed. Build the canonical frame before mining BGE pools. For the shared corpus, select the
context budget on validation data before generating any answers.

```bash
python experiments/data/build_supporting_titles.py
python experiments/data/build_shared_corpus_index.py
python experiments/data/retrieve_shared_corpus.py
python experiments/data/choose_context_budget.py
hf download BAAI/bge-base-en-v1.5 --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
for part in test trainval; do
    python experiments/data/build_bge_pools.py --stage mine --part "$part" --device cuda:0
    python experiments/data/build_bge_pools.py --stage rank --part "$part" --device cuda:0
done
for spec in ratio_1to1 ratio_1to2 context_2000 partial_evidence hotpot_canonical \
    retrieval_sensitivity_{w280,w560,k1,k5,c500,c1000}; do
    python experiments/protocols/build_pool_contexts.py --spec "$spec"
done
for protocol in clean ratio_1to1 ratio_1to2 context_2000 partial_evidence \
    retrieval_sensitivity shared_corpus bge_pool; do
    python experiments/protocols/prepare_rag_inputs.py --protocol "$protocol"
    python experiments/protocols/generate_rag_answers.py --protocol "$protocol" --device cuda:0
    python experiments/protocols/collect_rag_answers.py --protocol "$protocol"
done
for table in retrieval_sensitivity context_robustness ratio_sweep; do
    python experiments/protocols/frozen_condition_tables.py --table "$table"
done
python experiments/protocols/partial_evidence_audit.py
python experiments/protocols/answer_containment.py
```

Use the protocol-specific frames for retraining. Table 3 includes Q-B for seed 42. The five-seed
comparison in Table G.1 uses BeneRAG, F-B and F-C.

```bash
for protocol in clean bge_pool; do
    python experiments/router/train_router.py --estimator benerag \
        --frame "outputs/protocols/$protocol/frame.parquet" --tag "$protocol"
done
frame=outputs/protocols/shared_corpus/frame.parquet
python experiments/router/train_router.py --estimator qb --frame "$frame" --tag shared_corpus
for estimator in benerag fb fc; do
    for seed in 42 43 44 45 46; do
        python experiments/router/train_router.py --estimator "$estimator" --seed "$seed" \
            --frame "$frame" --tag shared_corpus
    done
done
for protocol in clean bge_pool shared_corpus; do
    python experiments/protocols/protocol_adaptation.py --protocol "$protocol"
done
python experiments/protocols/shared_corpus_seeds.py
```

## Cost and execution time

Tables 15–16 and Figure 4 require the baseline outputs and shared-corpus runs above. The following
commands use the paper's selected epochs and thresholds. After retraining, use the selection values in
`outputs/baselines/adaptive_rag/adaptive_rag_selection.json` and `outputs/baselines/skr/skr_selection.json`
if they differ. Run each timed repetition on the same idle GPU.

```bash
python experiments/cost/retrieval_rates.py
python experiments/cost/token_accounting.py
python experiments/cost/joint_cost_shared_corpus.py
python experiments/cost/freeze_benchmark_inputs.py \
    --benerag-checkpoint outputs/router/checkpoints/benerag_s42.pt \
    --benerag-val-scores outputs/router/scores/benerag_s42_val.csv \
    --qb-checkpoint outputs/router/checkpoints/qb_s42.pt \
    --qb-val-scores outputs/router/scores/qb_s42_val.csv \
    --adaptive-rag-checkpoint outputs/baselines/adaptive_rag/ckpt_e20 --adaptive-rag-tau 0.52 \
    --skr-checkpoint outputs/baselines/skr/checkpoint_epoch_10.pt --skr-tau 0.1860103481
python experiments/cost/run_execution_benchmark.py --rep 1 --methods all
python experiments/cost/run_execution_benchmark.py --rep 2 --methods fast
python experiments/cost/run_execution_benchmark.py --rep 3 --methods fast
python experiments/cost/run_selfrag_benchmark.py
python experiments/cost/analyze_execution_benchmark.py
python experiments/figures/execution_cost.py
```

## Routing errors

Appendix I uses two additional no-retrieval samples for each of the three open-weight observation targets
and GPT-4.1. The two greedy rechecks write separate files under `data/targets/observations/checks/`.
The GPT-4.1 extra samples, recheck and sufficiency judgments below **incur API charges**.

```bash
for generator in llama phi exaone; do
    python experiments/generation/generate_branches.py --generator "$generator" --job llm --k 2 --seed 43 --set test
done
python experiments/generation/generate_api_observations.py --generator gpt41 --job extra --confirm-api
python experiments/generation/generate_branches.py --generator phi --job rag --set test --limit 500
python experiments/generation/generate_api_observations.py --generator gpt41 --job rag --limit 200 --confirm-api
obs=data/targets/observations
python experiments/generation/compare_answers.py --regenerated "$obs/checks/phi_rag_500.jsonl" --stored "$obs/phi_rag.jsonl"
python experiments/generation/compare_answers.py --regenerated "$obs/checks/gpt41_rag_200.jsonl" --stored "$obs/gpt41_rag.jsonl"
python experiments/errors/chunk_provenance.py
python experiments/errors/error_taxonomy.py
python experiments/errors/appendix_i_tables.py
python experiments/errors/sample_error_cases.py
python experiments/errors/failure_map_stats.py
python experiments/errors/demo_cases.py
python experiments/errors/sufficiency_agreement.py cases
python experiments/errors/sufficiency_agreement.py judge --confirm-api --workers 8
python experiments/errors/sufficiency_agreement.py agree
python experiments/figures/failure_map.py
```
