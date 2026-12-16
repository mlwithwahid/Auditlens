import re
from pathlib import Path

import pytest
import yaml

from eval.ground_truth import GROUND_TRUTH, GROUND_TRUTH_HR, load_hr, load_superstore

FILES = {
    "eval/questions.yaml": (GROUND_TRUTH, load_superstore, r"q\d{3}"),
    "eval/questions_hr.yaml": (GROUND_TRUTH_HR, load_hr, r"h\d{3}"),
}
MATCH_TYPES = {"float_rel", "exact_int", "exact_str", "refusal"}
REQUIRED = {"id", "category", "question", "answerable", "match_type"}
TOP_LEVEL = {"dataset", "raw_file", "default_tolerance_rel", "questions"}


def load(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", FILES)
def test_file_has_expected_shape(path):
    data = load(path)
    assert isinstance(data, dict)
    assert TOP_LEVEL <= data.keys()
    assert data["questions"]


@pytest.mark.parametrize("path", FILES)
def test_each_question_is_well_formed(path):
    id_pattern = FILES[path][2]
    questions = load(path)["questions"]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for q in questions:
        assert REQUIRED <= q.keys(), q.get("id")
        assert re.fullmatch(id_pattern, q["id"]), q["id"]
        assert q["match_type"] in MATCH_TYPES, q["id"]
        if q["answerable"]:
            assert q["match_type"] != "refusal", q["id"]
        else:
            assert q["match_type"] == "refusal", q["id"]
            assert "expected_behavior" in q, q["id"]


@pytest.mark.parametrize("path", FILES)
def test_ground_truth_matches_questions(path):
    truth = FILES[path][0]
    answerable = {q["id"] for q in load(path)["questions"] if q["answerable"]}
    assert answerable == set(truth), "questions and ground truth functions differ"


def test_question_ids_are_unique_across_files():
    ids = [q["id"] for path in FILES for q in load(path)["questions"]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("path", FILES)
def test_ground_truth_runs_on_real_data(path):
    truth, loader, _ = FILES[path]
    if not Path(load(path)["raw_file"]).exists():
        pytest.skip("dataset not downloaded")
    df = loader()
    for qid, fn in truth.items():
        assert isinstance(fn(df), (int, float, str)), qid
