import json

import pytest

from core.llm import Completion, FakeProvider
from core.service import analyze


class ScriptedFakeProvider(FakeProvider):
    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)

    def complete(self, messages, model):
        self.call_count += 1
        return Completion(text=self.responses.pop(0), input_tokens=10, output_tokens=5)


@pytest.mark.docker
def test_real_sandbox_and_verifier_verify_the_same_cleaned_input_independently(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    dataset_path.write_text("amount\n1\n2\n", encoding="utf-8")
    analyst_prompt = tmp_path / "analyst_prompt.txt"
    verifier_prompt = tmp_path / "verifier_prompt.txt"
    analyst_prompt.write_text("test analyst prompt", encoding="utf-8")
    verifier_prompt.write_text("test verifier prompt", encoding="utf-8")
    provider = ScriptedFakeProvider([
        json.dumps({
            "type": "code",
            "code": (
                "import json\n"
                "print(json.dumps({'figures': [{'label': 'Rows', "
                "'value': len(df), 'unit': 'rows'}]}))"
            ),
            "assumptions": [],
        }),
        '{"kind":"sql","sql":"SELECT COUNT(*) AS row_count FROM data"}',
    ])

    result = analyze(
        dataset_path,
        "How many rows?",
        provider=provider,
        analyst_prompt_file=analyst_prompt,
        verifier_prompt_file=verifier_prompt,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
        work_dir=tmp_path / "work",
    )

    assert result.reply_type == "answer"
    assert result.figures[0].value == 2
    assert result.ledger_entries[0].status == "VERIFIED"
