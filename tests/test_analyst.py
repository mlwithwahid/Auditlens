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
from core.agents.analyst import (
    AnalystOutputError,
    _parse_figures,
    _parse_model_response,
)
from core.ingest import load_table, profile
from core.llm import Completion, FakeProvider
from core.sandbox.runner import SandboxResult
from core.verify import VerifierAgent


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
    assert "/data/table.parquet" in model_input


def test_variant_file_name_and_profile_come_from_selected_file(tmp_path):
    dataset_file = tmp_path / "superstore_format_noise.csv"
    dataset_file.write_text(
        "email,amount\nmessy.person@example.com,99\n",
        encoding="utf-8",
    )
    provider = ScriptedFakeProvider([
        '{"type":"refusal","message":"Cannot answer this question."}',
    ])

    make_agent(tmp_path, provider).run(dataset_file, "Summarize the amounts")

    model_input = provider.messages_seen[0][0]["content"]
    payload = json.loads(model_input.split("\n\n", 1)[1])
    assert payload["source_file_name"] == "superstore_format_noise.csv"
    assert payload["profile"]["row_count"] == 1
    amount = next(column for column in payload["profile"]["columns"] if column["name"] == "amount")
    assert amount["min_value"] == 99
    assert "messy.person@example.com" not in model_input
    assert "messy.person@example.com" not in json.dumps(payload["profile"])


def test_cleaning_precedes_profile_and_summary_reaches_analyst(tmp_path):
    dataset_file = tmp_path / "synthetic.csv"
    dataset_file.write_text(
        ' Region ,Amount\n NORTH ,"$1,234.50"\n north ,"$2,000.00"\n',
        encoding="utf-8",
    )
    provider = ScriptedFakeProvider([
        '{"type":"refusal","message":"Cannot answer this question."}',
    ])

    make_agent(tmp_path, provider).run(dataset_file, "Summarize sales")

    payload = json.loads(provider.messages_seen[0][0]["content"].split("\n\n", 1)[1])
    profile_payload = payload["profile"]
    amount = next(column for column in profile_payload["columns"] if column["name"] == "Amount")
    region = next(column for column in profile_payload["columns"] if column["name"] == "Region")
    assert amount["inferred_type"] == "float"
    assert amount["min_value"] == 1234.5
    assert region["samples"] == ["NORTH"]
    assert any("strip_whitespace" in line for line in profile_payload["cleaning_summary"])
    assert any("currency_to_float" in line for line in profile_payload["cleaning_summary"])
    assert any("normalize_case" in line for line in profile_payload["cleaning_summary"])


def test_last_of_forty_columns_reaches_analyst_and_verifier_payloads(tmp_path):
    column_names = [f"column_{index:02d}" for index in range(39)] + ["last_column_name"]
    dataset_file = tmp_path / "forty_columns.csv"
    dataset_file.write_text(
        ",".join(column_names) + "\n" + ",".join(str(index) for index in range(40)) + "\n",
        encoding="utf-8",
    )
    analyst_provider = ScriptedFakeProvider([
        '{"type":"refusal","message":"Cannot answer this question."}',
    ])
    make_agent(tmp_path, analyst_provider).run(dataset_file, "Count rows")
    analyst_payload = json.loads(
        analyst_provider.messages_seen[0][0]["content"].split("\n\n", 1)[1]
    )
    verifier_profile = profile(load_table(dataset_file)).model_dump(mode="json")
    cleaning_summary = verifier_profile.pop("cleaning_summary")
    prompt_file = tmp_path / "verifier_system.txt"
    prompt_file.write_text("test-only prompt", encoding="utf-8")
    verifier = VerifierAgent(
        provider=FakeProvider(),
        verifier_model="fake-small",
        prompt_file=prompt_file,
        cache_dir=tmp_path / "verifier-cache",
        spend_file=tmp_path / "verifier-spend.json",
    )
    verifier_content = verifier.messages(
        "Count rows",
        verifier_profile,
        cleaning_summary,
    )[0]["content"]

    assert analyst_payload["profile"]["columns"][-1]["name"] == "last_column_name"
    assert '"last_column_name"' in verifier_content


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
        '{"type":"code","code":"print(1)","assumptions":["retry"]}',
        '{"type":"code","code":"print(2)","assumptions":["all rows included"]}',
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
            stdout='{"figures":[{"label":"Rows","value":2,"unit":"rows"}]}',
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
    assert result.assumptions == ["all rows included"]
    assert result.figures[0].model_dump() == {
        "label": "Rows",
        "value": 2,
        "unit": "rows",
    }
    assert provider.calls == 2
    assert "exit code 1" in provider.messages_seen[1][-1]["content"]
    assert "private dataset value" not in provider.messages_seen[1][-1]["content"]
    assert all(names == ["table.parquet"] for _, names in sandbox_calls)
    assert all("df = pd.read_parquet('/data/table.parquet')" in code for code, _ in sandbox_calls)


def test_text_figure_and_free_form_unit_are_accepted():
    figures = _parse_figures(
        '{"figures":[{"label":"top_region","value":"West","unit":"region name"}]}'
    )

    assert figures.figures[0].value == "West"
    assert figures.figures[0].unit == "region name"


def test_code_reply_assumptions_are_optional_strings():
    response = _parse_model_response('{"type":"code","code":"print(1)"}')
    assert response.assumptions == []

    with pytest.raises(AnalystOutputError, match="required schema"):
        _parse_model_response(
            '{"type":"code","code":"print(1)","assumptions":"not a list"}'
        )


@pytest.mark.parametrize("non_finite", ["NaN", "Infinity", "-Infinity"])
def test_figure_rejects_non_finite_numeric_values(non_finite):
    with pytest.raises(AnalystOutputError, match="required figure schema"):
        _parse_figures(
            '{"figures":[{"label":"invalid","value":'
            + non_finite
            + ',"unit":"count"}]}'
        )


def test_figure_rejects_empty_label_and_stdout_requires_object_shape():
    with pytest.raises(AnalystOutputError, match="required figure schema"):
        _parse_figures('{"figures":[{"label":"","value":1,"unit":"count"}]}')
    with pytest.raises(AnalystOutputError, match="required figure schema"):
        _parse_figures('[{"label":"rows","value":1,"unit":"count"}]')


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
        "print(json.dumps({'figures': [{'label': 'Total', "
        "'value': int(df['amount'].sum()), 'unit': 'amount'}]}))"
    )
    provider = ScriptedFakeProvider([
        json.dumps({"type": "code", "code": code}),
    ])

    result = make_agent(tmp_path, provider).run(dataset_file, "Sum amount")

    assert isinstance(result, AnalystResult)
    assert result.figures[0].value == 7
