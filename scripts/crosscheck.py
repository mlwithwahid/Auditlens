"""Independently check selected benchmark answers using DuckDB SQL."""

import argparse
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
QUESTION_FILES = {
    "q001": ROOT / "eval" / "questions.yaml",
    "q002": ROOT / "eval" / "questions.yaml",
    "q003": ROOT / "eval" / "questions.yaml",
    "q004": ROOT / "eval" / "questions.yaml",
    "q009": ROOT / "eval" / "questions.yaml",
    "h001": ROOT / "eval" / "questions_hr.yaml",
    "h003": ROOT / "eval" / "questions_hr.yaml",
    "h004": ROOT / "eval" / "questions_hr.yaml",
}

QUERIES = {
    "q001": 'SELECT SUM("Sales") FROM superstore',
    "q002": (
        'SELECT SUM("Profit") FROM superstore WHERE "Category" = \'Technology\''
    ),
    "q003": (
        'SELECT 100.0 * SUM("Profit") / SUM("Sales") FROM superstore'
    ),
    "q004": (
        'SELECT COUNT(DISTINCT "Order ID") FROM superstore '
        'WHERE "Region" = \'West\' '
        'AND EXTRACT(YEAR FROM strptime("Order Date", ?)) = 2017'
    ),
    "q009": 'SELECT COUNT(*) FROM superstore WHERE "Profit" < 0',
    "h001": "SELECT COUNT(*) FROM hr",
    "h003": (
        'SELECT 100.0 * COUNT(*) FILTER (WHERE "Attrition" = \'Yes\') '
        "/ NULLIF(COUNT(*), 0) FROM hr"
    ),
    "h004": (
        'SELECT AVG("MonthlyIncome") FROM hr WHERE "Department" = \'Sales\''
    ),
}


def load_questions(question_files: dict[str, Path]) -> dict[str, str]:
    """Load selected question text from the benchmark question YAML files."""
    questions: dict[str, str] = {}
    for question_id, path in question_files.items():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        match = next(
            (item for item in data["questions"] if item["id"] == question_id),
            None,
        )
        if match is None:
            raise ValueError(f"Question {question_id} not found in {path}")
        questions[question_id] = match["question"]
    return questions


def run_checks(
    superstore: pd.DataFrame,
    hr: pd.DataFrame,
    questions: dict[str, str],
    date_format: str,
) -> list[tuple[str, str, str, Any]]:
    """Run selected independent SQL checks against the supplied dataframes."""
    results = []
    with duckdb.connect() as connection:
        connection.register("superstore", superstore)
        connection.register("hr", hr)
        for question_id, question in questions.items():
            sql = QUERIES[question_id]
            parameters = [date_format] if question_id == "q004" else []
            result = connection.execute(sql, parameters).fetchone()[0]
            results.append((question_id, question, sql, result))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date-format",
        required=True,
        help="DuckDB strptime format for the Superstore Order Date column",
    )
    args = parser.parse_args()

    questions = load_questions(QUESTION_FILES)
    superstore = pd.read_csv(ROOT / "data" / "raw" / "superstore.csv", encoding="latin-1")
    hr = pd.read_csv(ROOT / "data" / "raw" / "hr_attrition.csv", encoding="utf-8-sig")

    for question_id, question, sql, result in run_checks(
        superstore, hr, questions, args.date_format
    ):
        print(f"{question_id}: {question}")
        print(f"SQL: {sql}")
        if question_id == "q004":
            print(f"Parameters: {[args.date_format]!r}")
        print(f"Result: {result}")
        print()


if __name__ == "__main__":
    main()
