import json
import subprocess

import pytest

from core.agents import (
    AnalystAgent,
    AnalystExecutionError,
    AnalystResult,
    ClarifyingQuestionResponse,
    RefusalResponse,
)
from core.llm import Completion, FakeProvider
from core.sandbox.runner import SandboxResult


class ScriptedFakeProvider(FakeProvider):
    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)
        self.messages_seen = []
        self.models_seen = []

    def complete(self, messages, model):
        self.call_count += 1
        self.messages_seen.append(messages)
        self.models_seen.append(model)
        text = self.responses.pop(0)
        return Completion(text=text, input_tokens=10, output_tokens=5)


def make_agent(tmp_path, provider):
    prompt_file = tmp_path / "analyst_system.txt"
    prompt_file.write_text("test-only prompt", encoding="utf-8")
    return AnalystAgent(
        provider=provider,
        prompt_file=prompt_file,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )


def test_refusal_uses_default_model_and_only_sends_masked_profile(tmp_path):
    dataset_file = tmp_path / "customers.csv"
    dataset_file.write_text(
        "email,amount\nperson@example.com,12\n",
        encoding="utf-8",
    )
    provider = ScriptedFakeProvider([
        '{"type":"refusal","message":"Cannot answer this question."}',
    ])
    agent = make_agent(tmp_path, provider)

    result = agent.run(dataset_file, "Summarize the amounts")

    assert isinstance(result, RefusalResponse)
    assert result.message == "Cannot answer this question."
    assert provider.models_seen == ["gemini-3.5-flash-lite"]
    model_input = provider.messages_seen[0][0]["content"]
    assert "person@example.com" not in model_input
    assert "pe****@example.com" in model_input
    assert "amount,12" not in model_input
    assert "/data/customers.csv" in model_input


def test_clarifying_question_response_is_validated_and_returned(tmp_path):
    dataset_file = tmp_path / "sample.csv"
    dataset_file.write_text("value\n1\n", encoding="utf-8")
    provider = ScriptedFakeProvider([
        '{"type":"clarifying_question","question":"Which period should I use?"}',
    ])

    result = make_agent(tmp_path, provider).run(dataset_file, "Compare results")

    assert isinstance(result, ClarifyingQuestionResponse)
    assert result.question == "Which period should I use?"


def test_invalid_model_output_retries_with_safe_error(tmp_path):
    dataset_file = tmp_path / "sample.csv"
    dataset_file.write_text("value\n1\n", encoding="utf-8")
    provider = ScriptedFakeProvider([
        "not-json",
        '{"type":"refusal","message":"Unable to proceed."}',
    ])

    result = make_agent(tmp_path, provider).run(dataset_file, "Analyze")

    assert isinstance(result, RefusalResponse)
    assert provider.calls == 2
    assert "not valid JSON" in provider.messages_seen[1][-1]["content"]


def test_failed_code_retries_and_validates_figure_output(tmp_path, monkeypatch):
    dataset_file = tmp_path / "sample.csv"
    dataset_file.write_text("value\n1\n2\n", encoding="utf-8")
    provider = ScriptedFakeProvider([
        '{"type":"code","code":"print(1)"}',
        '{"type":"code","code":"print(2)"}',
    ])
    sandbox_calls = []

    def fake_run_code(code, data_dir):
        sandbox_calls.append((code, sorted(path.name for path in data_dir.iterdir())))
        if len(sandbox_calls) == 1:
            return SandboxResult(
                ok=False,
                stdout="",
                stderr="private dataset value",
                exit_code=1,
                timed_out=False,
                duration_s=0.1,
                truncated=False,
            )
        return SandboxResult(
            ok=True,
            stdout='[{"label":"Rows","value":2,"unit":"rows"}]',
            stderr="",
            exit_code=0,
            timed_out=False,
            duration_s=0.1,
            truncated=False,
        )

    monkeypatch.setattr("core.agents.analyst.run_code", fake_run_code)
    result = make_agent(tmp_path, provider).run(dataset_file, "Count rows")

    assert isinstance(result, AnalystResult)
    assert result.code == "print(2)"
    assert result.figures[0].model_dump() == {
        "label": "Rows",
        "value": 2,
        "unit": "rows",
    }
    assert provider.calls == 2
    assert "exit code 1" in provider.messages_seen[1][-1]["content"]
    assert "private dataset value" not in provider.messages_seen[1][-1]["content"]
    assert all(names == ["sample.csv"] for _, names in sandbox_calls)


@pytest.mark.parametrize(
    ("prompt_contents", "error", "message"),
    [
        (None, FileNotFoundError, "system prompt is missing"),
        ("   ", ValueError, "system prompt is empty"),
    ],
)
def test_missing_or_empty_prompt_fails_clearly(tmp_path, prompt_contents, error, message):
    prompt_file = tmp_path / "analyst_system.txt"
    if prompt_contents is not None:
        prompt_file.write_text(prompt_contents, encoding="utf-8")
    provider = ScriptedFakeProvider([])
    agent = AnalystAgent(
        provider=provider,
        prompt_file=prompt_file,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )

    with pytest.raises(error, match=message):
        agent.run(tmp_path / "does-not-need-to-exist.csv", "Analyze")

    assert provider.calls == 0


def test_code_that_never_succeeds_stops_after_two_retries(tmp_path, monkeypatch):
    dataset_file = tmp_path / "sample.csv"
    dataset_file.write_text("value\n1\n", encoding="utf-8")
    provider = ScriptedFakeProvider([
        '{"type":"code","code":"print(1)"}',
        '{"type":"code","code":"print(2)"}',
        '{"type":"code","code":"print(3)"}',
    ])

    def failed_run_code(code, data_dir):
        del code, data_dir
        return SandboxResult(
            ok=False,
            stdout="",
            stderr="",
            exit_code=1,
            timed_out=False,
            duration_s=0.1,
            truncated=False,
        )

    monkeypatch.setattr("core.agents.analyst.run_code", failed_run_code)

    with pytest.raises(AnalystExecutionError, match="after 2 retries"):
        make_agent(tmp_path, provider).run(dataset_file, "Analyze")

    assert provider.calls == 3


@pytest.mark.docker
def test_code_runs_in_docker_and_returns_figures(tmp_path):
    try:
        docker = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pytest.skip("Docker is not available")
    if docker.returncode != 0:
        pytest.skip("Docker daemon is not available")

    dataset_file = tmp_path / "sample.csv"
    dataset_file.write_text("amount\n3\n4\n", encoding="utf-8")
    code = (
        "import json\n"
        "import pandas as pd\n"
        "data = pd.read_csv('/data/sample.csv')\n"
        "print(json.dumps([{'label': 'Total', 'value': int(data['amount'].sum()), "
        "'unit': 'amount'}]))"
    )
    provider = ScriptedFakeProvider([
        json.dumps({"type": "code", "code": code}),
    ])

    result = make_agent(tmp_path, provider).run(dataset_file, "Sum amount")

    assert isinstance(result, AnalystResult)
    assert result.figures[0].value == 7
