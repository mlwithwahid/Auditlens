import sys

import pandas as pd
import pytest

from scripts import crosscheck
from scripts.crosscheck import load_questions, run_checks


def test_run_checks_with_synthetic_data():
    superstore = pd.DataFrame(
        {
            "Sales": [100.0, 50.0, 25.0],
            "Profit": [20.0, -5.0, 10.0],
            "Category": ["Technology", "Furniture", "Technology"],
            "Order ID": ["A", "B", "A"],
            "Region": ["West", "West", "East"],
            "Order Date": ["01/02/2017", "12/31/2017", "01/01/2018"],
        }
    )
    hr = pd.DataFrame(
        {
            "Attrition": ["Yes", "No", "Yes"],
            "MonthlyIncome": [3000, 4000, 5000],
            "Department": ["Sales", "Sales", "Research & Development"],
        }
    )
    questions = {
        "q001": "total sales",
        "q002": "technology profit",
        "q003": "profit margin",
        "q004": "West orders in 2017",
        "q009": "negative profit rows",
        "h001": "employee rows",
        "h003": "attrition percentage",
        "h004": "Sales average income",
    }

    results = run_checks(superstore, hr, questions, "%m/%d/%Y")

    assert [row[0] for row in results] == list(questions)
    values = {question_id: result for question_id, _, _, result in results}
    assert values == {
        "q001": 175.0,
        "q002": 30.0,
        "q003": pytest.approx(25 / 175 * 100),
        "q004": 2,
        "q009": 1,
        "h001": 3,
        "h003": pytest.approx(200 / 3),
        "h004": 3500.0,
    }
    q004 = next(row for row in results if row[0] == "q004")
    assert "strptime" in q004[2]
    assert "West orders in 2017" == q004[1]


def test_added_checks_and_top_three_rankings_with_synthetic_data(
    monkeypatch, capsys
):
    superstore = pd.DataFrame(
        {
            "Sales": [100.0, 120.0, 160.0, 20.0, 55.0, 50.0, 40.0],
            "Profit": [30.0, 40.0, 50.0, 10.0, 11.0, 11.0, 8.0],
            "Sub-Category": [
                "Phones",
                "Phones",
                "Phones",
                "Binders",
                "Chairs",
                "Chairs",
                "Tables",
            ],
            "Customer ID": ["C1", "C1", "C2", "C3", "C4", "C5", "C6"],
            "Order Date": [
                "01/02/2016",
                "01/02/2017",
                "02/02/2017",
                "03/02/2017",
                "01/02/2018",
                "02/02/2018",
                "03/02/2018",
            ],
        }
    )
    hr = pd.DataFrame(
        {
            "Age": [20, 30, 40, 50, 60],
            "JobRole": [
                "Sales Executive",
                "Sales Executive",
                "Research Scientist",
                "Laboratory Technician",
                "Manager",
            ],
            "MonthlyIncome": [5000, 6000, 7000, 4000, 9000],
            "OverTime": ["Yes", "No", "Yes", "Yes", "No"],
            "Attrition": ["Yes", "No", "Yes", "No", "Yes"],
            "Department": ["Sales", "Sales", "Research & Development",
                           "Research & Development", "Research & Development"],
            "YearsAtCompany": [2, 5, 4, 6, 8],
        }
    )
    questions = {
        question_id: question_id
        for question_id in (
            "q006",
            "q007",
            "q008",
            "q010",
            "h002",
            "h005",
            "h006",
            "h007",
            "h008",
        )
    }
    top_rows = {}

    results = run_checks(superstore, hr, questions, "%m/%d/%Y", top_rows)

    values = {question_id: result for question_id, _, _, result in results}
    assert values == {
        "q006": 2017,
        "q007": pytest.approx(200.0),
        "q008": "Phones",
        "q010": 6,
        "h002": 40.0,
        "h005": "Manager",
        "h006": 2,
        "h007": pytest.approx(14 / 3),
        "h008": pytest.approx(200 / 3),
    }
    assert top_rows["q006"] == [(2017, 300.0), (2018, 145.0), (2016, 100.0)]
    assert top_rows["q008"] == [
        ("Phones", 120.0),
        ("Chairs", 22.0),
        ("Binders", 10.0),
    ]
    assert top_rows["h005"] == [
        ("Manager", 9000.0),
        ("Research Scientist", 7000.0),
        ("Sales Executive", 5500.0),
    ]
    for question_id in ("q006", "q007"):
        row = next(result for result in results if result[0] == question_id)
        assert "strptime" in row[2]

    frames = iter((superstore, hr))
    monkeypatch.setattr(crosscheck, "load_questions", lambda _files: questions)
    monkeypatch.setattr(
        crosscheck.pd,
        "read_csv",
        lambda *_args, **_kwargs: next(frames),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["crosscheck", "--date-format", "%m/%d/%Y"],
    )
    crosscheck.main()
    output = capsys.readouterr().out

    assert "q006: q006" in output
    assert "Result: 2017" in output
    assert "  2017: 300.0" in output
    assert "  2018: 145.0" in output
    assert "q008: q008" in output
    assert "  Phones: 120.0" in output
    assert "h005: h005" in output
    assert "  Manager: 9000.0" in output


def test_load_questions_returns_selected_text(tmp_path):
    question_file = tmp_path / "questions.yaml"
    question_file.write_text(
        "questions:\n"
        "  - id: q001\n"
        "    question: 'What is the total Sales?'\n",
        encoding="utf-8",
    )

    assert load_questions({"q001": question_file}) == {
        "q001": "What is the total Sales?"
    }


def test_load_questions_reports_missing_id(tmp_path):
    question_file = tmp_path / "questions.yaml"
    question_file.write_text("questions: []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Question q001 not found"):
        load_questions({"q001": question_file})
