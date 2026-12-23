# BeneRAG: Benefit Supervision for Black-Box Selective Retrieval

[![ICLR 2027 Accepted](https://img.shields.io/badge/ICLR%202027-Accepted-brightgreen.svg)](https://openreview.net/forum?id=PSHrXIB1Va)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://github.com/kevin8738/BeneRAG/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/kevin8738/BeneRAG/actions/workflows/tests.yml)

**Jungmin Lee, Kuejea Lee, Sungmin Kim, Giseo Park, DaeHan Ahn**

Official implementation · Accepted at **ICLR 2027** · [OpenReview](https://openreview.net/forum?id=PSHrXIB1Va) · [Paper](https://openreview.net/pdf?id=PSHrXIB1Va) · [Checkpoints](https://github.com/kevin8738/BeneRAG/releases/tag/checkpoints) · [Reproduction guide](docs/reproduction.md)

**TL;DR** — BeneRAG learns whether the deployed RAG branch will actually improve the current answer, enabling better retrieval allocation than correctness supervision under matched retrieval budgets.

<p align="center">
  <img src="assets/overview.png" width="85%" alt="BeneRAG learns from paired outcomes and routes each question using sampled answers and confidence.">
</p>

For each training question, BeneRAG compares the F1 scores of the two branches. A gain above 0.05 gives a
positive benefit label. The loss weights are the absolute F1 differences floored at 0.05 and divided by their training-set mean.
At inference, a DeBERTa-v3-base router reads the question, three sampled answers without retrieval and a
verbalized confidence score for the first sample. It retrieves when its score exceeds a validation-selected threshold.

## Results at a glance

At a 50% retrieval budget, BeneRAG outperforms the correctness router (F-C) by **4.06 F1 points** on average
across five training seeds. At validation-selected thresholds, mean F1 is **0.4435** with a **63.1%** retrieval
rate, compared with 0.4283 for Always RAG.

The table below reports the **seed-42** comparison from Table D.1. The canonical test set has 10,000 questions
from SQuAD v1.1, HotpotQA and AdversarialQA with 1:5 BM25 distractor pools. The source generator is Qwen3.5-9B.
BeneRAG uses τ = 0.57, selected on validation data to maximize `U_call = F1 − 0.1 × retrieval rate`.

| Policy | F1 | Retrieval rate | U_call |
|---|---:|---:|---:|
| Always LLM | 0.2443 | 0.0000 | 0.2443 |
| Always RAG | 0.4283 | 1.0000 | 0.3283 |
| Self-RAG (own generator) | 0.3378 | 0.9053 | 0.2472 |
| SeaKR (protocol-adapted) | 0.4235 | 0.9474 | 0.3287 |
| Rowen (protocol-adapted) | 0.4199 | 0.7839 | 0.3415 |
| Adaptive-RAG (protocol-adapted) | 0.4285 | 0.9413 | 0.3344 |
| SKR (protocol-adapted) | 0.4193 | 0.7654 | 0.3428 |
| **BeneRAG** | **0.4404** | **0.5942** | **0.3810** |

The same seed-42 router and threshold transfer without target-side fitting or tuning (Table 2).

| Dataset | Questions | Always LLM F1 | Always RAG F1 | BeneRAG F1 | BeneRAG retrieval rate |
|---|---:|---:|---:|---:|---:|
| TriviaQA | 5,993 | 0.6284 | 0.5905 | **0.6644** | 0.4771 |
| Natural Questions | 3,610 | 0.2754 | 0.3302 | **0.3509** | 0.5657 |
| MuSiQue-Ans | 2,417 | 0.1254 | 0.1566 | **0.1865** | 0.4940 |

**Scope.** The advantage over Always RAG can reverse with stronger retrieval, including shared-corpus,
distractor-free and BGE-mined settings (Section 4.4). Sampling answers and eliciting confidence also cost
inference time. Appendix G.5 reports the end-to-end measurements.

## Installation

Use Python 3.11. Run these commands from the repository root.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[data,retrieval,api,figures,dev]"
```

`data` installs `datasets` and `huggingface_hub` (public datasets and model files), `retrieval` installs `rank-bm25`
and `sentence-transformers` (BM25 and BGE pools), `api` installs the OpenAI and Anthropic clients (GPT-4.1 and
Claude Sonnet 4.5 targets, the GPT-4.1 judge), `figures` installs `pypdf`, `dev` installs `pytest` and `ruff`.
The installation includes SentencePiece support for the DeBERTa tokenizer. The pretrained router runs on CPU.
The paper’s generation and training commands target CUDA. Allow at least 24 GB of GPU memory for Qwen3.5-9B in
fp16. Only the API experiments use `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` from the environment.

## Quickstart

For inference on your own questions, skip to [Pretrained routers](#pretrained-routers). To reproduce the seed-42
threshold sweep (Figure 2c), run the following sequence. The generator loads only local files, so download its
pinned snapshot into the Hugging Face cache first.

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a

# 1. Source corpus and canonical contexts from the public datasets
python experiments/data/build_source_questions.py
python experiments/data/build_distractor_contexts.py --workers 32
python experiments/data/build_source_inputs.py

# 2. Both branches of the source generator, Qwen3.5-9B (GPU)
python experiments/generation/generate_branches.py --job llm     # K = 5 no-retrieval samples
python experiments/generation/generate_branches.py --job conf    # verbalized confidence
python experiments/generation/generate_branches.py --job rag     # greedy answer from the 1:5 context

# 3. Benefit labels, router frame and the BeneRAG router (GPU)
python experiments/data/merge_branch_outputs.py
python experiments/router/build_frame.py
python experiments/router/train_router.py --estimator benerag --seed 42 --save-ckpt

# 4. Choose the threshold on validation data and evaluate on the test set (CPU)
python experiments/evaluation/threshold_sweep.py
```

The canonical train / validation / test membership (146,572 / 36,644 / 10,000 questions) is fixed by the question IDs
in [`splits/canonical_split.csv`](splits/canonical_split.csv). The sweep writes `outputs/evaluation/threshold_sweep.json`.
For the multi-seed exact-budget comparison, follow the [full training and evaluation sequence](docs/reproduction.md#router-training).

## Pretrained routers

The trained routers of the paper are available in the [checkpoints release](https://github.com/kevin8738/BeneRAG/releases/tag/checkpoints).
Each DeBERTa-v3-base checkpoint is about 736 MB.

| File | Estimator | Seed |
|---|---|---|
| `benerag_s42.pt` ... `benerag_s46.pt` | BeneRAG (magnitude-weighted benefit BCE) | 42-46 |
| `fb_s42.pt` | F-B (unweighted benefit BCE) | 42 |
| `fb_same-device_s42.pt` | F-B trained in the BeneRAG training environment (Appendices D.1 and F.2) | 42 |
| `fc_s42.pt`, `qb_s42.pt`, `qc_s42.pt` | F-C, Q-B, Q-C controls | 42 |

Download the seed-42 router with the GitHub CLI. The first prediction also fetches the pinned DeBERTa encoder
and tokenizer from Hugging Face.

```bash
gh release download checkpoints -R kevin8738/BeneRAG --dir outputs/released/checkpoints \
    --pattern benerag_s42.pt --pattern SHA256SUMS
(cd outputs/released/checkpoints && grep ' benerag_s42.pt$' SHA256SUMS | shasum -a 256 -c -)
```

To score the canonical test set, first build its router frame in steps 1–3 of the [quickstart](#quickstart).
You can skip training when using a released checkpoint. Scoring and prediction use the input fields recorded
during training. The released Q-B and Q-C files lack this metadata and are recognized by their original
names (`qb_s42.pt` and `qc_s42.pt`). If you rename them, pass `--text-variant question`. For older custom
ablations, specify the input variant used for training.

```bash
python experiments/router/score_router.py --ckpt outputs/released/checkpoints/benerag_s42.pt \
    --out outputs/released/scores/benerag_s42_test.csv --split test
```

## Using a released router on new questions

Supply three sampled answers without retrieval and a verbalized confidence about the first one (Appendix A.1).
The example below uses fixed sample replies so it runs without calling a generator.

```python
from benerag.router.predict import Observation, RouterPredictor, observation_messages

question = "Who wrote the novel Middlemarch?"
messages = observation_messages(question)                 # {"llm": [...]}: send K = 3 times with sampling
samples = ["George Eliot", "George Eliot", "Mary Ann Evans"]   # your generator's three answers
conf_messages = observation_messages(question, samples[0])["conf"]
confidence_reply = "0.9"                                    # your generator's reply to conf_messages

router = RouterPredictor("outputs/released/checkpoints/benerag_s42.pt")
obs = Observation.from_reply(question, samples, confidence_reply)   # unified parser of Appendix H.1
score = router.scores([obs])[0]                             # b_theta(q), Eq. (5)
retrieve = score > 0.57                                    # seed-42 decision, Eq. (6)
print(float(score), bool(retrieve))
```

For a file of observations (one JSON object per line with `question`, `samples` and `confidence` or
`confidence_reply`):

```bash
python experiments/router/predict.py --ckpt outputs/released/checkpoints/benerag_s42.pt \
    --input observations.jsonl --out decisions.jsonl
```

The threshold 0.57 is the source router's validation choice; the paper keeps it fixed on unseen generators and
datasets (Section 4.4), and a deployment with its own validation data can re-select it with
`benerag.policy.select_threshold`.

## Repository structure

```
.
├── benerag/                  # library: method (labels, text, metrics, policy, router) and the data, generation,
│                             #   baseline, protocol, transfer, cost, analysis and figure code the experiments use
├── experiments/
│   ├── data/                 # source corpus, contexts, BGE pools, shared corpus, transfer question sets
│   ├── generation/           # branch outputs of the source generator and of the transfer targets
│   ├── router/               # router frames, training, scoring
│   ├── evaluation/           # Sections 4.2-4.3 and Appendices A, C-G
│   ├── baselines/            # Self-RAG, SeaKR, Rowen, Adaptive-RAG, SKR, information-need routers
│   ├── protocols/            # retrieval-protocol variants (Appendices B.2, G.4, H.3-H.8)
│   ├── transfer/             # generator and dataset transfer (Section 4.4, Appendix H)
│   ├── cost/                 # token accounting and execution benchmark (Appendix G.5)
│   ├── errors/               # routing-error analysis (Appendix I)
│   └── figures/              # Figures 2-5
├── splits/canonical_split.csv  # qid list of the canonical split (Appendix A.3)
├── docs/reproduction.md      # full reproduction commands by experiment
├── docs/manuscript_map.md    # every table, figure and number-bearing paragraph -> script and output
├── assets/overview.png       # Figure 1
└── tests/                    # unit tests (CPU only, no network)
```

Inputs are written under `BENERAG_DATA` (default `./data`) and results under `BENERAG_OUTPUTS` (default
`./outputs`); `benerag/paths.py` lists every file with the script that writes it. The defaults chain, so each script
reads the default outputs of the step before it, and every path can be given on the command line (`--help`). Each
script's docstring names the paper object it produces.

## Reproducing the paper

| Paper item | Script(s) |
|---|---|
| Figure 2, Tables 7-9 (Section 4.2, Appendix D.1) | `experiments/evaluation/supervision_diagnostics.py`, `exact_budget_tables.py`, `threshold_sweep.py`; `experiments/figures/matched_budget.py` |
| Table 1 (Section 4.3, Appendix E.1) | `experiments/evaluation/semantic_judge.py` (`prepare`, `judge --confirm-api`, `score`) |
| Figure 3, Tables D.1-D.2 (Section 4.3, Appendix D.3) | `experiments/baselines/*`, `experiments/evaluation/canonical_comparison.py`; `experiments/figures/main_results.py` |
| Table 2, Table H.3 (Section 4.4, Appendix H.7) | `experiments/evaluation/dataset_rows.py`; `experiments/transfer/score_dataset_transfer.py`, `dataset_transfer.py` |
| Table 3, Tables 21, G.1, H.4, H.5 (Section 4.4, Appendices G.4, H.3, H.5, H.8) | `experiments/protocols/protocol_adaptation.py`, `shared_corpus_seeds.py` |
| Table 4, Tables 17-18, H.1-H.2 (Section 4.4, Appendices H.1, H.2, H.6) | `experiments/transfer/score_targets.py`, `generator_transfer.py`, `threshold_calibration.py`, `question_only_control.py`, `seed_transfer.py` |
| Table 5, Appendix A.4 | `experiments/data/dataset_composition.py`; `experiments/evaluation/greedy_substitution.py` |
| Tables 6, 19, 20 (Appendices B.2, H.4, H.5) | `experiments/protocols/frozen_condition_tables.py`, `partial_evidence_audit.py` |
| Table 10, Appendices E.2–E.3 | `experiments/evaluation/normalization_sensitivity.py`; `retrained_variants.py document_disjoint` |
| Tables 11-14, F.1 (Appendices F.1, F.2, G.1, G.2) | `experiments/evaluation/retrained_variants.py`, `confidence_ablation.py`, `confidence_calibration.py`, `within_question.py`, `input_swap.py` |
| Appendices C.2, G.3, G.4 | `experiments/evaluation/per_dataset_threshold.py`, `threshold_sweep.py`, `five_seed_test_evaluation.py` |
| Tables 15-16, Figure 4 (Appendix G.5) | `experiments/cost/*`; `experiments/figures/execution_cost.py` |
| Table H.6 (Appendix H.9) | `experiments/transfer/source_generator_comparison.py` |
| Tables I.1-I.4, 22, Figure 5 (Appendix I) | `experiments/errors/*`; `experiments/figures/failure_map.py` |

See the [reproduction guide](docs/reproduction.md) for commands in dependency order and the
[manuscript map](docs/manuscript_map.md) for every reported table, figure, script and output.

## Reproducibility notes

- Bootstraps use B = 10,000 replicates from `numpy.random.default_rng(42)`; exact budgets break score ties with a
  seed-42 draw. The [reproduction guide](docs/reproduction.md#exact-budgets-and-ties) gives the draw order
  used by each comparison.
- Router training is deterministic (fixed seeds, deterministic kernels, fp32, TF32 off); bit-identical retraining
  needs the same device, torch build and CPU thread count. Re-scoring a released checkpoint on another device
  changes scores by about 1e-6.
- Generation is fp16, and greedy outputs can depend on the batch composition. Sampling seeds are fixed per
  2,500-question chunk for the Qwen3.5 and Qwen2.5 branches. The other local transfer targets use a seed per process or shard.
- GPT-4.1 and Claude Sonnet 4.5 outputs (transfer targets and judges) come from paid APIs and are not deterministic;
  the scripts refuse to call an API without `--confirm-api`.
- Self-RAG uses the pinned `.bin` checkpoint with `weights_only=True` and Transformers safety checks enabled.

## Tests

```bash
python -m pytest -q        # CPU only, no network
python -m ruff check .
```

## License

The code and trained routers are released under the [MIT license](LICENSE). The checkpoints include fine-tuned
DeBERTa-v3-base weights covered by [Microsoft’s MIT notice](THIRD_PARTY_NOTICES.md). The paper and its
[overview figure](assets/overview.png) are credited to Lee et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
as listed on [OpenReview](https://openreview.net/forum?id=PSHrXIB1Va). External datasets and models retain their own terms.

| Resource | License |
|---|---|
| SQuAD v1.1, HotpotQA, AdversarialQA | CC BY-SA 4.0 |
| Natural Questions | CC BY-SA 3.0 |
| MuSiQue-Ans | CC BY 4.0 |
| TriviaQA | not stated on its Hugging Face card; the official repository is Apache-2.0 |
| Qwen3.5-9B, Qwen2.5-7B-Instruct | Apache-2.0 |
| Llama-3.1-8B-Instruct | Llama 3.1 Community License (gated) |
| Phi-3.5-mini-instruct | MIT |
| EXAONE-3.5-2.4B-Instruct | EXAONE AI Model License |
| DeBERTa-v3-base (router encoder), BGE-base-en-v1.5 | MIT |
| bert-base-uncased (SKR), t5-large (Adaptive-RAG) | Apache-2.0 |
| Self-RAG Llama2-7B | MIT (built on Llama 2) |
| GPT-4.1, Claude Sonnet 4.5 | the providers' API terms |

`splits/canonical_split.csv` holds only question identifiers of SQuAD v1.1, HotpotQA and AdversarialQA.

## Citation

```bibtex
@inproceedings{lee2027benerag,
  title     = {{BeneRAG}: Benefit Supervision for Black-Box Selective Retrieval},
  author    = {Jungmin Lee and Kuejea Lee and Sungmin Kim and Giseo Park and DaeHan Ahn},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=PSHrXIB1Va}
}
```
