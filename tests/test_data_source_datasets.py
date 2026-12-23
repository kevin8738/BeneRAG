from benerag.data.source_datasets import (
    SOURCE_COLUMNS,
    SOURCES,
    hotpot_document,
    hotpot_supporting_titles,
    source_question_table,
)

HOTPOT = {
    "id": "h1",
    "question": "Q",
    "answer": "yes",
    "context": {"title": ["T1", "T2"], "sentences": [["It's one."], ["A.", " B."]]},
    "supporting_facts": {"title": ["T2", "T1", "T2"], "sent_id": [0, 0, 1]},
}
EXAMPLES = {
    ("rajpurkar/squad", "plain_text", "train"): [
        {"id": "s1", "question": "Who? ", "context": "Ctx", "answers": {"text": ["Ann", "Ann"]}}
    ],
    ("rajpurkar/squad", "plain_text", "validation"): [],
    ("hotpotqa/hotpot_qa", "distractor", "train"): [HOTPOT],
    ("hotpotqa/hotpot_qa", "distractor", "validation"): [
        {**HOTPOT, "id": "h2", "supporting_facts": {"title": ["Z"], "sent_id": [0]}}
    ],
}


def loader(source, config, split):
    if source.repo == "UCLNLP/adversarial_qa":
        return [{"id": f"{split}0", "question": "q", "context": "c", "answers": {"text": ["x"]}}]
    return EXAMPLES[(source.repo, config, split)]


def test_source_table_order_and_fields():
    table = source_question_table(loader)
    assert table.columns.tolist() == list(SOURCE_COLUMNS)
    assert table["qid"].tolist() == [
        "s1",
        "h1",
        "h2",
        "dbidaf_train0",
        "dbidaf_validation0",
        "dbert_train0",
        "dbert_validation0",
        "droberta_train0",
        "droberta_validation0",
    ]
    assert table.loc[0, "gold_answers"] == "['Ann', 'Ann']" and table.loc[0, "question"] == "Who? "
    assert table.loc[1, "gold_answers"] == "['yes']"


def test_every_source_is_pinned_to_a_hub_commit():
    assert all(len(source.revision) == 40 for source in SOURCES)


def test_hotpot_document_prints_sentence_arrays():
    doc = hotpot_document({"title": ["T1", "T2"], "sentences": [["It's one."], ["A.", " B."]]})
    assert doc == "T1: [\"It's one.\"]\n\nT2: ['A.' ' B.']"


def test_supporting_titles_are_distinct_sorted_and_restricted_to_the_qids():
    titles = hotpot_supporting_titles(loader, ["h1", "s1"])
    assert titles == {"h1": ["T1", "T2"]}
    assert list(hotpot_supporting_titles(loader, ["h2", "h1"])) == ["h1", "h2"]
