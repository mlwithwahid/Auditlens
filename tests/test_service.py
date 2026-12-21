import json

import pytest

from core.agents import AnalystAgent, Figure
from core.llm import Completion, FakeProvider
from core.service import analyze
from core.verify.runner import SQLRunOutcome


class ScriptedFakeProvider(FakeProvider):
    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)
        self.messages_seen = []

    def complete(self, messages, model):
        self.call_count += 1
        self.messages_seen.append(messages)
        return Completion(text=self.responses.pop(0), input_tokens=10, output_tokens=5)


def _analysis_inputs(tmp_path, monkeypatch, responses):
    dataset_path = tmp_path / "source.csv"
    dataset_path.write_text("amount\n1\n2\n", encoding="utf-8")
    analyst_prompt = tmp_path / "analyst_prompt.txt"
    verifier_prompt = tmp_path / "verifier_prompt.txt"
    analyst_prompt.write_text("test analyst prompt", encoding="utf-8")
    verifier_prompt.write_text("test verifier prompt", encoding="utf-8")
    provider = ScriptedFakeProvider(responses)
    monkeypatch.setattr(
        AnalystAgent,
        "_run_in_sandbox",
        staticmethod(lambda code, dataset: [Figure(label="Rows", value=2, unit="rows")]),
    )
    monkeypatch.setattr(
        "core.verify.agent.run_sql",
        lambda sql, parquet_path, cleaning_logs: SQLRunOutcome(
            columns=["row_count"],
            rows=[[2]],
        ),
    )
    options = {
        "provider": provider,
        "analyst_prompt_file": analyst_prompt,
        "verifier_prompt_file": verifier_prompt,
        "cache_dir": tmp_path / "cache",
        "spend_file": tmp_path / "spend.json",
        "work_dir": tmp_path / "work",
    }
    return dataset_path, provider, options


def test_analyze_returns_verified_figures_without_sharing_analyst_output(
    tmp_path,
    monkeypatch,
):
    dataset_path, provider, options = _analysis_inputs(
        tmp_path,
        monkeypatch,
        [
            json.dumps({
                "type": "code",
                "code": "print('sandbox result')",
                "assumptions": ["All rows are included."],
            }),
            '{"kind":"sql","sql":"SELECT COUNT(*) AS row_count FROM data"}',
        ],
    )

    result = analyze(dataset_path, "How many rows?", **options)

    assert result.reply_type == "answer"
    assert result.figures[0].value == 2
    assert result.ledger_entries[0].status == "VERIFIED"
    assert result.ledger_entries[0].verifier_value == 2
    assert result.assumptions == ["All rows are included."]
    assert result.cost_usd > 0
    verifier_message = provider.messages_seen[1][0]["content"]
    assert "sandbox result" not in verifier_message
    assert "All rows are included." not in verifier_message


@pytest.mark.parametrize(
    ("response", "reply_type", "message"),
    [
        (
            '{"type":"refusal","message":"Cannot answer safely."}',
            "refusal",
            "Cannot answer safely.",
        ),
        (
            '{"type":"clarifying_question","question":"Which month should I use?"}',
            "clarification",
            "Which month should I use?",
        ),
    ],
)
def test_refusal_and_clarification_skip_verification(
    tmp_path,
    monkeypatch,
    response,
    reply_type,
    message,
):
    dataset_path, provider, options = _analysis_inputs(tmp_path, monkeypatch, [response])
    monkeypatch.setattr(
        "core.service.verify",
        lambda *args, **kwargs: pytest.fail("verification must be skipped"),
    )

    result = analyze(dataset_path, "Question", **options)

    assert result.reply_type == reply_type
    assert result.message == message
    assert result.figures == []
    assert result.ledger_entries == []
    assert provider.calls == 1


def test_verification_infrastructure_failure_becomes_not_run_without_details(
    tmp_path,
    monkeypatch,
):
    dataset_path, _, options = _analysis_inputs(
        tmp_path,
        monkeypatch,
        [
            '{"type":"code","code":"print(1)","assumptions":[]}',
        ],
    )
    monkeypatch.setattr(
        "core.service.verify",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError(f"{tmp_path}\\private.csv TEST_API_KEY_SENTINEL")
        ),
    )

    result = analyze(dataset_path, "Question", **options)

    assert result.ledger_entries[0].status == "NOT_RUN"
    assert str(tmp_path) not in result.ledger_entries[0].reason
    assert "TEST_API_KEY_SENTINEL" not in result.ledger_entries[0].reason
