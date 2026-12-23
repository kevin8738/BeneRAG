"""Tables 3, 21, H.4 and H.5: frozen, threshold-recalibrated and retrained routers on a protocol frame (CPU).

  clean          Table 21, Appendix H.5 text and the Section 4.4 distractor-free sentence
  shared_corpus  Table 3, Appendix H.3, the seed-42 values of Appendix G.4 and the Section 4.4 shared-corpus text
  bge_pool       Tables H.4 and H.5, Appendix H.8 text and the Section 4.4 BGE paragraph

The frozen canonical BeneRAG keeps its canonical validation tau; the recalibrated BeneRAG and the common F-C
re-choose tau on the protocol's validation labels; retrained routers come from
``experiments/router/train_router.py --frame protocols/<name>/frame.parquet --tag <name>``.

Inputs:  --frame protocols/<name>/frame.parquet; --canonical-frame; --frozen, --common, --retrained NAME=STEM router
         score files (defaults: canonical BeneRAG, the protocol's common routers and its seed-42 routers retrained
         with --tag <name>)
Outputs: --out-dir adaptation_<name>.json, adaptation_<name>.md

Example:
  python experiments/protocols/protocol_adaptation.py --protocol bge_pool
"""

from __future__ import annotations

import argparse

from benerag.io import ScoreSource, read_table, write_json
from benerag.paths import canonical_frame_path, protocol_frame_path, protocol_results_dir, run_stem, score_stem
from benerag.protocols.adaptation import ADAPTATION_CONFIGS, ESTIMATORS, FROZEN, evaluate_adaptation
from benerag.protocols.evaluation import RouterSet
from benerag.protocols.loading import frame_outcomes, frozen_thresholds
from benerag.protocols.report import adaptation_markdown


def default_specs(protocol: str) -> dict[str, list[str]]:
    """Router score pairs of the manuscript tables in the default output layout."""
    config = ADAPTATION_CONFIGS[protocol]

    def specs(names: tuple[str, ...], tag: str = "") -> list[str]:
        return [f"{name}={score_stem(run_stem(ESTIMATORS[name], tag=tag))}" for name in names]

    return {"frozen": specs(FROZEN), "common": specs(config.common), "retrained": specs(config.retrained, protocol)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True, choices=sorted(ADAPTATION_CONFIGS))
    parser.add_argument("--frame", default=None, help="protocol frame (default protocols/<name>/frame.parquet)")
    parser.add_argument("--canonical-frame", default=str(canonical_frame_path()))
    parser.add_argument("--frozen", action="append", default=None, help="NAME=STEM[@COLUMN] (repeatable)")
    parser.add_argument("--common", action="append", default=None, help="NAME=STEM[@COLUMN] (repeatable)")
    parser.add_argument("--retrained", action="append", default=None, help="NAME=STEM[@COLUMN] (repeatable)")
    parser.add_argument("--out-dir", default=str(protocol_results_dir()))
    args = parser.parse_args()

    defaults = default_specs(args.protocol)
    frozen: dict[str, ScoreSource] = {s.name: s for s in map(ScoreSource.parse, args.frozen or defaults["frozen"])}
    taus = frozen_thresholds(frozen, frame_outcomes(args.canonical_frame)["val"])
    routers = RouterSet(frozen={name: (src, taus[name]) for name, src in frozen.items()},
                        common=[ScoreSource.parse(s) for s in args.common or defaults["common"]],
                        retrained=[ScoreSource.parse(s) for s in args.retrained or defaults["retrained"]])
    frame = read_table(args.frame or protocol_frame_path(args.protocol))
    result = evaluate_adaptation(frame, routers, ADAPTATION_CONFIGS[args.protocol])
    result.update({"protocol": args.protocol, "canonical_taus": taus})
    write_json(f"{args.out_dir}/adaptation_{args.protocol}.json", result)
    lines = adaptation_markdown(f"{args.protocol} protocol", result)
    with open(f"{args.out_dir}/adaptation_{args.protocol}.md", "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
