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
    "q006": ROOT / "eval" / "questions.yaml",
    "q007": ROOT / "eval" / "questions.yaml",
    "q008": ROOT / "eval" / "questions.yaml",
    "q009": ROOT / "eval" / "questions.yaml",
    "q010": ROOT / "eval" / "questions.yaml",
    "h001": ROOT / "eval" / "questions_hr.yaml",
    "h002": ROOT / "eval" / "questions_hr.yaml",
    "h003": ROOT / "eval" / "questions_hr.yaml",
    "h004": ROOT / "eval" / "questions_hr.yaml",
    "h005": ROOT / "eval" / "questions_hr.yaml",
    "h006": ROOT / "eval" / "questions_hr.yaml",
    "h007": ROOT / "eval" / "questions_hr.yaml",
    "h008": ROOT / "eval" / "questions_hr.yaml",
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
    "q006": (
        'SELECT EXTRACT(YEAR FROM strptime("Order Date", ?))::INTEGER AS order_year, '
        'SUM("Sales") AS total_sales FROM superstore GROUP BY order_year '
        'ORDER BY total_sales DESC, order_year ASC LIMIT 3'
    ),
    "q007": (
        'WITH yearly_sales AS ('
        'SELECT EXTRACT(YEAR FROM strptime("Order Date", ?))::INTEGER AS order_year, '
        'SUM("Sales") AS total_sales FROM superstore GROUP BY order_year) '
        'SELECT 100.0 * ('
        'MAX(total_sales) FILTER (WHERE order_year = 2017) - '
        'MAX(total_sales) FILTER (WHERE order_year = 2016)) / '
        'NULLIF(MAX(total_sales) FILTER (WHERE order_year = 2016), 0) '
        'FROM yearly_sales'
    ),
    "q008": (
        'SELECT "Sub-Category", SUM("Profit") AS total_profit FROM superstore '
        'GROUP BY "Sub-Category" ORDER BY total_profit DESC, "Sub-Category" ASC LIMIT 3'
    ),
    "q009": 'SELECT COUNT(*) FROM superstore WHERE "Profit" < 0',
    "q010": 'SELECT COUNT(DISTINCT "Customer ID") FROM superstore',
    "h001": "SELECT COUNT(*) FROM hr",
    "h002": 'SELECT MEDIAN("Age") FROM hr',
    "h003": (
        'SELECT 100.0 * COUNT(*) FILTER (WHERE "Attrition" = \'Yes\') '
        "/ NULLIF(COUNT(*), 0) FROM hr"
    ),
    "h004": (
        'SELECT AVG("MonthlyIncome") FROM hr WHERE "Department" = \'Sales\''
    ),
    "h005": (
        'SELECT "JobRole", AVG("MonthlyIncome") AS average_income FROM hr '
        'GROUP BY "JobRole" ORDER BY average_income DESC, "JobRole" ASC LIMIT 3'
    ),
    "h006": (
        'SELECT COUNT(*) FROM hr WHERE "OverTime" = \'Yes\' AND "Attrition" = \'Yes\''
    ),
    "h007": (
        'SELECT AVG("YearsAtCompany") FROM hr WHERE "Attrition" = \'Yes\''
    ),
    "h008": (
        'SELECT 100.0 * COUNT(*) FILTER ('
        'WHERE "Department" = \'Research & Development\' AND "Attrition" = \'Yes\') / '
        'NULLIF(COUNT(*) FILTER ('
        'WHERE "Department" = \'Research & Development\'), 0) FROM hr'
    ),
}
TOP_THREE_IDS = {"q006", "q008", "h005"}
DATE_QUERY_IDS = {"q004", "q006", "q007"}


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
    top_rows: dict[str, list[tuple[Any, ...]]] | None = None,
) -> list[tuple[str, str, str, Any]]:
    """Run selected independent SQL checks against the supplied dataframes."""
    results = []
    with duckdb.connect() as connection:
        connection.register("superstore", superstore)
        connection.register("hr", hr)
        for question_id, question in questions.items():
            sql = QUERIES[question_id]
            parameters = [date_format] if question_id in DATE_QUERY_IDS else []
            cursor = connection.execute(sql, parameters)
            if question_id in TOP_THREE_IDS:
                rows = cursor.fetchall()
                if top_rows is not None:
                    top_rows[question_id] = rows
                result = rows[0][0] if rows else None
            else:
                result = cursor.fetchone()[0]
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

    top_rows: dict[str, list[tuple[Any, ...]]] = {}
    for question_id, question, sql, result in run_checks(
        superstore, hr, questions, args.date_format, top_rows
    ):
        print(f"{question_id}: {question}")
        print(f"SQL: {sql}")
        if question_id in DATE_QUERY_IDS:
            print(f"Parameters: {[args.date_format]!r}")
        print(f"Result: {result}")
        if question_id in TOP_THREE_IDS:
            print("Top 3:")
            for candidate, value in top_rows[question_id]:
                print(f"  {candidate}: {value}")
        print()


if __name__ == "__main__":
    main()
