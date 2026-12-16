from pathlib import Path

import pytest
import yaml

REQUIRED = {"id", "dataset", "question", "type", "expected", "tolerance"}


def test_questions_are_well_formed():
    questions = yaml.safe_load(Path("eval/questions.yaml").read_text(encoding="utf-8"))
    if not questions:
        pytest.skip("no benchmark questions written yet")
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert REQUIRED <= q.keys()
