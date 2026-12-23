"""Answer containment of a retrieval context (Appendix H.8, the retrieval statistic of the dense-retrieval evaluation).

A context contains the answer when the normalized tokens of some non-empty gold alias occur as a contiguous run in
the normalized context tokens (canonical normalization, measured after the context's character cut); the test is
``benerag.data.shared_corpus.contains_gold``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from benerag.data.shared_corpus import contains_gold


def containment_rate(contexts: Mapping[str, str], gold_answers: Mapping[str, object],
                     qids: Sequence[str]) -> float:
    """Share of ``qids`` whose context contains a gold answer."""
    return float(np.mean([contains_gold(contexts[q], gold_answers[q]) for q in qids]))
