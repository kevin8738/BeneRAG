"""Section 4.1 and Appendix A.3: the source corpus, 229,021 questions of SQuAD v1.1, HotpotQA and AdversarialQA.

Reads the three datasets from Hugging Face at their pinned Hub commits (``benerag.data.source_datasets``) and writes
the question table every later step reads: ``qid``, ``dataset``, ``question``, ``gold_answers`` and
``source_document`` in corpus order (SQuAD v1.1 98,169; HotpotQA 97,852; AdversarialQA 33,000).

Inputs: Hugging Face datasets rajpurkar/squad, hotpotqa/hotpot_qa, UCLNLP/adversarial_qa.
Outputs: data/corpus/source_questions.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.source_datasets import hf_loader, source_question_table
from benerag.io import write_table
from benerag.paths import source_questions_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", help="datasets cache directory")
    parser.add_argument("--out", type=Path, default=source_questions_path())
    args = parser.parse_args()
    table = source_question_table(hf_loader(args.cache_dir))
    write_table(args.out, table)
    print(table["dataset"].value_counts().to_dict())


if __name__ == "__main__":
    main()
