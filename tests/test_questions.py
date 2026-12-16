import re
from pathlib import Path

import pytest
import yaml

from eval.ground_truth import GROUND_TRUTH, load_superstore

QUESTIONS_FILE = Path("eval/questions.yaml")
MATCH_TYPES = {"float_rel", "exact_int", "refusal"}
REQUIRED = {"id", "category", "question", "answerable", "match_type"}


def load() -> dict:
    return yaml.safe_load(QUESTIONS_FILE.read_text(encoding="utf-8"))


def test_file_has_expected_shape():
    data = load()
    assert isinstance(data, dict)
    assert {"dataset", "raw_file", "default_tolerance_rel", "questions"} <= data.keys()
    assert data["questions"]


def test_each_question_is_well_formed():
    questions = load()["questions"]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for q in questions:
        assert REQUIRED <= q.keys(), q.get("id")
        assert re.fullmatch(r"q\d{3}", q["id"])
        assert q["match_type"] in MATCH_TYPES
        if q["answerable"]:
            assert q["match_type"] != "refusal"
        else:
            assert q["match_type"] == "refusal"
            assert "expected_behavior" in q


def test_ground_truth_matches_questions():
    for q in load()["questions"]:
        if q["answerable"]:
            assert q["id"] in GROUND_TRUTH, f"{q['id']} has no ground truth function"
        else:
            assert q["id"] not in GROUND_TRUTH


def test_ground_truth_runs_on_real_data():
    if not Path("data/raw/superstore.csv").exists():
        pytest.skip("dataset not downloaded")
    df = load_superstore()
    for qid, fn in GROUND_TRUTH.items():
        assert isinstance(fn(df), (int, float)), qid
