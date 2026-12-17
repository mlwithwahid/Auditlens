import pandas as pd
import pytest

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
