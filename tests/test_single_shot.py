import json
from io import StringIO

import pandas as pd
import pytest

from core.agents import RefusalResponse
from core.baselines import SingleShotAgent
from core.baselines.single_shot import MAX_INPUT_BYTES
from core.llm import Completion, FakeProvider


class ScriptedFakeProvider(FakeProvider):
    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)
        self.messages_seen = []

    def complete(self, messages, model):
        self.call_count += 1
        self.messages_seen.append(messages)
        return Completion(
            text=self.responses.pop(0),
            input_tokens=10,
            output_tokens=5,
        )


def _agent(tmp_path, provider, prompt_file=None):
    prompt = prompt_file or tmp_path / "single_shot_system.txt"
    if prompt_file is None:
        prompt.write_text("test-only prompt", encoding="utf-8")
    return SingleShotAgent(
        provider=provider,
        prompt_file=prompt,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )


def test_sample_cap_drops_trailing_rows_and_reports_sample_bounds(tmp_path):
    source = tmp_path / "large.csv"
    pd.DataFrame({
        "row_id": range(250),
        "description": [f"row-{index}-" + "x" * 800 for index in range(250)],
    }).to_csv(source, index=False)
    provider = ScriptedFakeProvider([
        '{"type":"refusal","message":"Cannot answer this question."}',
    ])
    agent = _agent(tmp_path, provider)

    result = agent.run(source, "Count rows")

    content = provider.messages_seen[0][0]["content"]
    payload = json.loads(content.split("\n\n", 1)[1])
    sample = pd.read_csv(StringIO(payload["sample_csv"]))
    assert 20 <= result.rows_included < 200
    assert result.total_rows == 250
    assert result.sample_truncated is True
    assert payload["rows_included"] == result.rows_included
    assert payload["total_rows"] == 250
    assert payload["sample_truncated"] is True
    assert len(sample) == result.rows_included
    assert sample["row_id"].tolist() == list(range(result.rows_included))
    assert len(content.encode("utf-8")) <= MAX_INPUT_BYTES
    assert isinstance(result.response, RefusalResponse)


def test_sample_cap_fails_when_fewer_than_twenty_rows_fit(tmp_path):
    source = tmp_path / "oversized_rows.csv"
    pd.DataFrame({
        "row_id": range(25),
        "description": [f"row-{index}-" + "x" * 4000 for index in range(25)],
    }).to_csv(source, index=False)
    provider = ScriptedFakeProvider([])

    with pytest.raises(ValueError, match="Fewer than 20 rows fit"):
        _agent(tmp_path, provider).run(source, "Count rows")

    assert provider.calls == 0


def test_pii_is_masked_in_sample_csv(tmp_path):
    source = tmp_path / "contacts.csv"
    source.write_text(
        "email,amount\nperson@example.com,10\n",
        encoding="utf-8",
    )
    provider = ScriptedFakeProvider([
        '{"type":"refusal","message":"Cannot answer this question."}',
    ])

    _agent(tmp_path, provider).run(source, "Sum amounts")

    content = provider.messages_seen[0][0]["content"]
    assert "person@example.com" not in content
    assert "pe****@example.com" in content


def test_missing_prompt_fails_before_provider_call(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    provider = ScriptedFakeProvider([])
    missing_prompt = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError, match="Single-shot system prompt is missing"):
        _agent(tmp_path, provider, missing_prompt).run(source, "Count rows")

    assert provider.calls == 0


def test_fenced_json_is_accepted_and_invalid_response_gets_one_parse_retry(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    provider = ScriptedFakeProvider([
        "not-json",
        '```json\n{"type":"refusal","message":"Cannot answer."}\n```',
    ])

    result = _agent(tmp_path, provider).run(source, "Count rows")

    assert isinstance(result.response, RefusalResponse)
    assert provider.calls == 2
    retry = provider.messages_seen[1][-1]["content"]
    assert "not valid JSON" in retry
    assert "not-json" not in retry
