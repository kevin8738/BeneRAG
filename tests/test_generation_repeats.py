import numpy as np
import pandas as pd

from benerag.generation import repeats as rp


def test_base_sample_is_dataset_stratified():
    test = pd.DataFrame({"qid": [f"q{i:03d}" for i in range(100)], "dataset": ["a"] * 60 + ["b"] * 40})
    picked = rp.base_questions(test, n=10)
    assert len(picked) == 10 and len(set(picked)) == 10
    assert sum(q < "q060" for q in picked) == 6
    assert picked == rp.base_questions(test, n=10)


def test_extension_order_and_blocks():
    qids = [f"q{i}" for i in range(12)]
    order = rp.extension_order(qids, ["q0", "q1"])
    rest = sorted(set(qids) - {"q0", "q1"})
    assert order == [rest[i] for i in np.random.default_rng(20261109).permutation(10)]
    plan = rp.block_plan(["q0", "q1"], order, block_size=4)
    assert [b for b, _ in plan] == [-1, 0, 1, 2] and [len(q) for _, q in plan] == [2, 4, 4, 2]


def test_seeds_label_variation_and_stopping():
    assert rp.pass_seed(-1, 3) == 1003 and rp.pass_seed(2, 4) == 20204
    records = [{"qid": "a", "rep": r, "llm_f1": f} for r, f in enumerate([0.0, 1.0])] + \
              [{"qid": "b", "rep": r, "llm_f1": 0.0} for r in range(2)]
    assert rp.label_varying(records, ["a", "b"], {"a": 0.5, "b": 0.5}, reps=2) == 1
    assert not rp.should_stop(-1, 400) and rp.should_stop(0, 300) and not rp.should_stop(3, 299)
