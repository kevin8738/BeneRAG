import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benerag.analysis.errors import (
    JUDGE_PAYLOAD_FIELDS,
    JUDGE_PROMPT,
    judge_case,
    judge_messages,
    judgment_binding,
    judgment_summary,
    read_judge_cases,
    read_judgments,
    read_sufficiency_labels,
    sufficiency_judge_cases,
    validate_judgment,
)

CONTEXT = "Agra is home to the Taj Mahal.\nDelhi is the capital."
ROWS = pd.DataFrame(
    {
        "qid": ["q1", "q2", "q3"],
        "dataset": ["squad_v1", "hotpot_qa", "squad_v1"],
        "question": ["Where is the Taj Mahal?", "Capital of India?", "Who wrote it?"],
        "gold_answers": [str(["Agra"]), str(["New Delhi", "Delhi"]), str(["Smith"])],
        "llm_answers": [
            json.dumps(["Agra", "Agra", "Delhi", "x", "y"]),
            json.dumps(["Mumbai"] * 5),
            json.dumps(["Smith"] * 5),
        ],
        "rag_answer": ["Delhi", "Delhi", "Smith"],
        "llm_f1": [1.0, 0.0, 1.0],
        "rag_f1": [0.0, 1.0, 1.0],
    }
)
SCORES = np.array([0.9, 0.1, 0.2])
CONTEXTS = {"q1": CONTEXT, "q2": CONTEXT, "q3": CONTEXT}
JUDGMENT = {
    "primary_cause": "distractor_or_conflicting_evidence",
    "secondary_causes": ["missing_or_truncated_evidence"],
    "context_sufficiency": "sufficient",
    "semantic_comparison": "a0_better",
    "confidence": "high",
    "evidence_quotes": ["Agra is home to the Taj Mahal."],
    "rationale": "a1 follows the Delhi sentence.",
}


def judge_cases_frame() -> pd.DataFrame:
    return sufficiency_judge_cases(ROWS, SCORES, 0.5, CONTEXTS)


def test_judge_cases_hold_every_payload_field_and_only_router_errors():
    cases = judge_cases_frame()
    assert cases.qid.tolist() == ["q1", "q2"]
    assert cases.error_type.tolist() == ["harmful_invocation", "missed_benefit"]
    assert set(JUDGE_PAYLOAD_FIELDS) <= set(cases.columns)
    assert cases.a0.tolist() == ["Agra", "Mumbai"]


def test_judge_messages_survive_the_case_file(tmp_path):
    cases = judge_cases_frame()
    cases.to_csv(tmp_path / "judge_cases.csv", index=False, encoding="utf-8")
    stored = read_judge_cases(tmp_path / "judge_cases.csv")
    for before, after in zip(cases.to_dict("records"), stored.to_dict("records"), strict=True):
        assert judge_messages(before) == judge_messages(after)
    system, user = judge_messages(stored.iloc[0].to_dict())
    assert system == {"role": "system", "content": JUDGE_PROMPT}
    payload = json.loads(user["content"])
    assert list(payload) == list(JUDGE_PAYLOAD_FIELDS)
    assert payload["gold_answers"] == ["Agra"] and payload["y0"] == 1.0
    stored.drop(columns=["context_origin"]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        read_judge_cases(tmp_path / "bad.csv")


def test_validate_judgment_drops_quotes_not_in_the_context():
    judgment = validate_judgment(copy.deepcopy(JUDGMENT), CONTEXT)
    assert judgment["evidence_quotes"] == JUDGMENT["evidence_quotes"] and not judgment["evidence_quotes_filtered"]
    paraphrased = dict(copy.deepcopy(JUDGMENT), evidence_quotes=["Agra hosts the Taj Mahal.", "Delhi is the capital."])
    judgment = validate_judgment(paraphrased, CONTEXT)
    assert judgment["evidence_quotes"] == ["Delhi is the capital."] and judgment["evidence_quotes_filtered"]
    assert validate_judgment(copy.deepcopy(judgment), CONTEXT) == judgment


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"primary_cause": "other"},
        {"secondary_causes": ["distractor_or_conflicting_evidence"]},
        {"secondary_causes": ["unsupported_or_ambiguous", "unsupported_or_ambiguous"]},
        {"context_sufficiency": "enough"},
        {"semantic_comparison": "better"},
        {"confidence": "certain"},
        {"rationale": "  "},
        {"evidence_quotes": ["a", "b", "c", "d"]},
        {"evidence_quotes": "a"},
    ],
)
def test_validate_judgment_rejects_contract_violations(change):
    with pytest.raises(ValueError):
        validate_judgment(dict(copy.deepcopy(JUDGMENT), **change), CONTEXT)


def test_validate_judgment_requires_every_field():
    with pytest.raises(ValueError):
        validate_judgment({k: v for k, v in JUDGMENT.items() if k != "rationale"}, CONTEXT)


class FakeClient:
    """Chat-completions stand-in that records the request and returns one prepared reply."""

    def __init__(self, content: str, finish_reason: str = "stop"):
        self.requests = []
        self.reply = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))],
            id="resp-1",
            model="gpt-4.1-2025-04-14",
            system_fingerprint="fp",
            usage=None,
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        return self.reply


def test_judge_case_uses_the_judge_settings_and_validates_the_reply():
    case = judge_cases_frame().iloc[0].to_dict()
    binding = {"cases_sha256": "c", "prompt_sha256": "p", "model": "gpt-4.1", "seed": 42, "temperature": 0}
    client = FakeClient(json.dumps(JUDGMENT))
    record = judge_case(client, case, JUDGE_PROMPT, binding)
    request = client.requests[0]
    assert {k: request[k] for k in ("model", "temperature", "seed", "max_tokens", "response_format")} == {
        "model": "gpt-4.1",
        "temperature": 0,
        "seed": 42,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
    }
    assert request["messages"] == judge_messages(case)
    assert record["qid"] == "q1" and record["error_type"] == "harmful_invocation" and record["binding"] == binding
    assert record["judgment"]["evidence_quotes_filtered"] is False
    with pytest.raises(ValueError):
        judge_case(FakeClient(json.dumps(JUDGMENT), finish_reason="length"), case, JUDGE_PROMPT, binding)


def test_judgments_are_bound_to_their_inputs_and_resume(tmp_path):
    cases = judge_cases_frame()
    cases.to_csv(tmp_path / "judge_cases.csv", index=False, encoding="utf-8")
    (tmp_path / "judge_prompt.txt").write_text(JUDGE_PROMPT, encoding="utf-8")
    binding = judgment_binding(tmp_path / "judge_cases.csv", tmp_path / "judge_prompt.txt")
    records = [
        {
            "qid": q,
            "error_type": e,
            "binding": binding,
            "judgment": dict(JUDGMENT, evidence_quotes=[]),
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
        for q, e in zip(cases.qid, cases.error_type, strict=True)
    ]
    path = tmp_path / "judgments.jsonl"
    path.write_text(json.dumps(records[0]) + "\n" + json.dumps(records[1])[:20] + "\n", encoding="utf-8")
    assert list(read_judgments(path, binding)) == ["q1"]
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(records[1]) + "\n")
    judged = read_judgments(path, binding)
    summary = judgment_summary(read_judge_cases(tmp_path / "judge_cases.csv"), judged)
    assert summary["n"] == 2 and summary["usage"] == {"prompt_tokens": 20, "completion_tokens": 4}
    assert summary["context_sufficiency"]["missed_benefit"] == {"sufficient": 1}
    assert read_sufficiency_labels(path) == {
        "q1": ("harmful_invocation", "sufficient"),
        "q2": ("missed_benefit", "sufficient"),
    }
    with pytest.raises(ValueError):
        read_judgments(path, dict(binding, cases_sha256="other"))
    with pytest.raises(ValueError):
        judgment_summary(read_judge_cases(tmp_path / "judge_cases.csv"), {"q1": judged["q1"]})
