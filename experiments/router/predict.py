"""Section 3 (Eqs. (4)-(6)): routing scores and retrieval decisions of a trained router for new questions.

Each input line holds one question's observation from a black-box generator: ``question``, ``samples`` (the sampled
no-retrieval answers; the first three are used) and either ``confidence`` (a number in [0, 1]) or
``confidence_reply`` (the generator's raw reply to the confidence prompt, parsed with the rule of Appendix H.1).
``benerag.router.predict.observation_messages`` gives the prompts that elicit these fields.

Inputs:  --ckpt router checkpoint (e.g. benerag_s42.pt of the `checkpoints` release); --input JSONL of observations
Outputs: --out JSONL with every input field plus ``score`` (Eq. (5)) and ``retrieve`` (score > --tau, Eq. (6))

Example:
    python experiments/router/predict.py --ckpt outputs/router/checkpoints/benerag_s42.pt \
        --input observations.jsonl --out decisions.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import iter_jsonl, write_jsonl
from benerag.router.predict import SOURCE_TAU, Observation, RouterPredictor
from benerag.router.serialize import TEXT_VARIANTS


def observation(record: dict) -> Observation:
    """Observation of one input line (``confidence`` or ``confidence_reply``)."""
    if "confidence_reply" in record:
        return Observation.from_reply(record["question"], record["samples"], record["confidence_reply"])
    return Observation(record["question"], record["samples"], record.get("confidence"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--text-variant",
        choices=sorted(TEXT_VARIANTS),
        help="override checkpoint input fields (use question for renamed legacy Q-B / Q-C)",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tau", type=float, default=SOURCE_TAU, help="decision threshold (seed-42 BeneRAG: 0.57)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    records = list(iter_jsonl(args.input))
    router = RouterPredictor(args.ckpt, device=args.device, text_variant=args.text_variant)
    scores = router.scores([observation(r) for r in records])
    write_jsonl(
        args.out,
        ({**r, "score": float(s), "retrieve": bool(s > args.tau)} for r, s in zip(records, scores, strict=True)),
    )
    print(f"{len(records)} questions, {int((scores > args.tau).sum())} routed to retrieval at tau = {args.tau}")


if __name__ == "__main__":
    main()
