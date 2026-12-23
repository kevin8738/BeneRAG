from benerag.protocols.containment import containment_rate


def test_containment_rate_normalizes_and_skips_empty_aliases():
    contexts = {"a": "The Eiffel Tower, in PARIS!", "b": "berlin", "c": "anything"}
    gold = {"a": "['paris']", "b": "['Rome', ' ']", "c": "['']"}
    assert containment_rate(contexts, gold, ["a"]) == 1.0
    assert containment_rate(contexts, gold, ["a", "b", "c"]) == 1 / 3
