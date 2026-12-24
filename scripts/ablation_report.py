"""Print an ablation comparison from saved full benchmark and verifier runs."""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts import run_benchmark

RESULTS_DIRECTORY = run_benchmark.RESULTS_DIRECTORY
LOUD_STATUSES = {"sandbox_error", "invalid_output", "provider_error"}
WRONG_STATUSES = {"wrong_answer", "wrong_number"}


def _timestamp(payload: Mapping[str, object], path: Path) -> float:
    try:
        return datetime.fromisoformat(str(payload.get("created_at"))).timestamp()
    except (TypeError, ValueError, OverflowError):
        return path.stat().st_mtime


def _read_result(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read benchmark results {path}.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Benchmark results have no results list: {path}")
    return payload


def _full_real_run(payload: Mapping[str, object]) -> bool:
    return (
        payload.get("run_kind") == "full"
        and payload.get("dry_run") is False
        and payload.get("complete") is True
    )


def _record_ids(payload: Mapping[str, object], path: Path) -> set[str]:
    records = payload.get("results")
    if not isinstance(records, list):
        raise ValueError(f"Benchmark results have no results list: {path}")
    ids = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Invalid question record in benchmark results: {path}")
        ids.append(record["id"])
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate question ids in benchmark results: {path}")
    return set(ids)


def _find_verification(source_path: Path) -> tuple[Path, dict[str, Any]] | None:
    matches: list[tuple[float, Path, dict[str, Any]]] = []
    for path in source_path.parent.glob("*.verification.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(payload, dict)
            and payload.get("source_results_file") == source_path.name
            and payload.get("dry_run") is False
            and isinstance(payload.get("results"), list)
        ):
            matches.append((_timestamp(payload, path), path, payload))
    if not matches:
        return None
    _, path, payload = max(matches, key=lambda match: (match[0], match[1].name))
    return path, payload


def _verification_by_id(
    source_path: Path,
    source_payload: Mapping[str, object],
    source_ids: set[str],
) -> dict[str, Mapping[str, object]]:
    found = _find_verification(source_path)
    if found is None:
        raise ValueError(
            f"No real verification file is available for {source_path.name}. "
            f"Create one with: python -m scripts.run_benchmark --verify {source_path.name}"
        )
    _, payload = found
    results = payload["results"]
    by_id = {
        str(record["id"]): record
        for record in results
        if isinstance(record, dict) and isinstance(record.get("id"), str)
    }
    if len(by_id) != len(results):
        raise ValueError(f"Invalid or duplicate verification questions for {source_path.name}.")
    source_records = source_payload.get("results")
    if not isinstance(source_records, list):
        raise ValueError(f"Invalid source results in {source_path.name}.")
    expected_ids = {
        str(record["id"])
        for record in source_records
        if isinstance(record, dict)
        and isinstance(record.get("figures"), list)
        and bool(record["figures"])
    }
    missing = expected_ids - by_id.keys()
    if missing:
        raise ValueError(
            f"Verification for {source_path.name} is missing figure questions: "
            + ", ".join(sorted(missing))
        )
    if payload.get("mode", source_payload.get("mode", "analyst")) != source_payload.get(
        "mode", "analyst"
    ):
        raise ValueError(f"Verification mode does not match {source_path.name}.")
    if not source_ids.issuperset(by_id):
        raise ValueError(f"Verification contains unknown questions for {source_path.name}.")
    return by_id


def _candidate_runs(
    results_directory: Path,
    *,
    variant: str,
) -> dict[tuple[str, bool, str], list[tuple[float, Path, dict[str, Any]]]]:
    grouped: dict[tuple[str, bool, str], list[tuple[float, Path, dict[str, Any]]]] = {}
    for path in results_directory.glob("*.json"):
        if path.name.endswith((".verification.json", ".mutation.json")):
            continue
        payload = _read_result(path)
        if not _full_real_run(payload):
            continue
        run_variant = payload.get("variant", "clean")
        if run_variant != variant:
            continue
        mode = payload.get("mode", "analyst")
        clean_on = payload.get("clean_on")
        dataset = payload.get("dataset")
        if (
            not isinstance(mode, str)
            or mode not in {"analyst", "single_shot"}
            or not isinstance(clean_on, bool)
        ):
            continue
        if not isinstance(dataset, str) or dataset not in {"all", "superstore", "hr"}:
            continue
        grouped.setdefault((str(mode), clean_on, str(dataset)), []).append(
            (_timestamp(payload, path), path, payload)
        )
    for runs in grouped.values():
        runs.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    return grouped


def _select_scope(
    candidates: Mapping[tuple[str, bool, str], Sequence[tuple[float, Path, dict[str, Any]]]],
    runs: int,
) -> str:
    scopes = {
        scope
        for mode, clean_on, scope in candidates
        if (
            (mode == "single_shot" and clean_on)
            or (mode == "analyst" and not clean_on)
            or (mode == "analyst" and clean_on)
        )
    }
    available = [
        scope
        for scope in scopes
        if len(candidates.get(("single_shot", True, scope), ())) >= runs
        and len(candidates.get(("analyst", False, scope), ())) >= runs
        and len(candidates.get(("analyst", True, scope), ())) >= runs
    ]
    if not available:
        raise ValueError(
            f"Could not find {runs} full real run(s) for all four ablation setups "
            "with a matching dataset scope."
        )
    if "all" in available:
        return "all"
    return max(
        available,
        key=lambda scope: max(
            item[0]
            for key, items in candidates.items()
            if key[2] == scope
            for item in items
        ),
    )


def _format_rate(successes: int, trials: int) -> str:
    interval = run_benchmark._wilson_interval(successes, trials)
    if not trials or interval is None:
        return f"{successes}/{trials} (n/a; Wilson 95% n/a)"
    return (
        f"{successes}/{trials} ({successes / trials:.1%}; "
        f"Wilson 95% {interval[0]:.1%}-{interval[1]:.1%})"
    )


def _answer_key(record: Mapping[str, object]) -> str:
    if isinstance(record.get("figures"), list) and record["figures"]:
        answer: object = record["figures"]
    elif isinstance(record.get("refusal_message"), str):
        answer = {"refusal": record["refusal_message"]}
    elif isinstance(record.get("clarifying_question"), str):
        answer = {"clarification": record["clarifying_question"]}
    else:
        answer = {"status": record.get("status"), "got": record.get("got")}
    return json.dumps(answer, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _summarize_setup(
    runs: Sequence[tuple[float, Path, dict[str, Any]]],
    *,
    expected_behavior_ids: set[str],
    with_verifier: bool,
) -> dict[str, object]:
    records: list[Mapping[str, object]] = []
    verifier_rows: dict[tuple[str, str], Mapping[str, object]] = {}
    for _, path, payload in runs:
        run_records = payload["results"]
        if not isinstance(run_records, list):
            raise ValueError(f"Invalid results list in {path}.")
        run_ids = _record_ids(payload, path)
        if with_verifier:
            verification = _verification_by_id(path, payload, run_ids)
            for question_id, row in verification.items():
                verifier_rows[(path.name, question_id)] = row
        records.extend(record for record in run_records if isinstance(record, dict))

    question_ids = {str(record["id"]) for record in records}
    correct = sum(record.get("status") == "correct" for record in records)
    refusal_correct = sum(
        record.get("status") == "correct"
        for record in records
        if str(record["id"]) in expected_behavior_ids
    )
    refusal_trials = sum(
        str(record["id"]) in expected_behavior_ids for record in records
    )
    wrong = sum(record.get("status") in WRONG_STATUSES for record in records)
    answered_records = [
        record
        for record in records
        if isinstance(record.get("figures"), list)
        and bool(record["figures"])
        and record.get("status") not in LOUD_STATUSES
    ]
    silent_wrong = 0
    for record in records:
        if (
            record.get("status") not in WRONG_STATUSES
            or not isinstance(record.get("figures"), list)
            or not record["figures"]
        ):
            continue
        if not with_verifier:
            silent_wrong += 1
            continue
        source_file = record.get("_source_results_file")
        verified = verifier_rows.get((str(source_file), str(record["id"])))
        if verified is None:
            raise ValueError(
                f"Missing verification status for wrong answer {record['id']} "
                f"in {source_file}."
            )
        if verified.get("question_verification_status") == "VERIFIED":
            silent_wrong += 1

    loud_failures = sum(record.get("status") in LOUD_STATUSES for record in records)
    wrongly_refused = sum(record.get("status") == "wrongly_refused" for record in records)
    total_cost = 0.0
    total_latency = 0.0
    for record in records:
        total_cost += float(record.get("cost", 0.0))
        total_latency += run_benchmark._latency_seconds(record)
        if with_verifier:
            source_file = record.get("_source_results_file")
            verified = verifier_rows.get((str(source_file), str(record["id"])))
            if verified is not None:
                total_cost += float(verified.get("added_cost_usd", 0.0))
                total_latency += float(verified.get("added_latency_s", 0.0))
    distinct_pairs = {
        (str(record["id"]), _answer_key(record))
        for record in records
    }
    total = len(records)
    return {
        "accuracy_correct": correct,
        "accuracy_total": total,
        "refusal_correct": refusal_correct,
        "refusal_total": refusal_trials,
        "wrong": wrong,
        "silent_wrong": silent_wrong,
        "answered": len(answered_records),
        "loud_failures": loud_failures,
        "wrongly_refused": wrongly_refused,
        "distinct_questions": len(question_ids),
        "distinct_pairs": len(distinct_pairs),
        "cost_per_question": total_cost / total if total else 0.0,
        "latency_per_question": total_latency / total if total else 0.0,
    }


def _pool_runs(
    runs: Sequence[tuple[float, Path, dict[str, Any]]],
) -> list[tuple[float, Path, dict[str, Any]]]:
    selected = []
    for timestamp, path, payload in runs:
        if not _full_real_run(payload):
            raise ValueError(f"Not a full real run: {path}")
        source_records = payload.get("results")
        if not isinstance(source_records, list):
            raise ValueError(f"Invalid results list in {path}.")
        records = []
        for record in source_records:
            if isinstance(record, dict):
                copied_record = dict(record)
                copied_record["_source_results_file"] = path.name
                records.append(copied_record)
        copied_payload = dict(payload)
        copied_payload["results"] = records
        selected.append((timestamp, path, copied_payload))
    return selected


def _print_table(rows: Sequence[tuple[str, Mapping[str, object]]], runs: int) -> None:
    headings = (
        "Setup",
        "Accuracy (count; Wilson 95%)",
        "Refusal/clarification correct (count; Wilson 95%)",
        "Answered wrong",
        "Silent wrong / answered (Wilson 95%)",
        "LOUD failures",
        "Wrongly refused",
        "Distinct questions",
        "Distinct (question, answer)",
        "Cost / question",
        "Latency / question",
    )
    formatted = []
    for label, metrics in rows:
        formatted.append((
            label,
            _format_rate(int(metrics["accuracy_correct"]), int(metrics["accuracy_total"])),
            _format_rate(int(metrics["refusal_correct"]), int(metrics["refusal_total"])),
            str(metrics["wrong"]),
            _format_rate(int(metrics["silent_wrong"]), int(metrics["answered"])),
            str(metrics["loud_failures"]),
            str(metrics["wrongly_refused"]),
            str(metrics["distinct_questions"]),
            str(metrics["distinct_pairs"]),
            f"${float(metrics['cost_per_question']):.8f}",
            f"{float(metrics['latency_per_question']):.3f}s",
        ))
    widths = [
        max(len(headings[index]), *(len(row[index]) for row in formatted))
        for index in range(len(headings))
    ]
    print(" | ".join(title.ljust(widths[i]) for i, title in enumerate(headings)))
    print("-+-".join("-" * width for width in widths))
    for row in formatted:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)))
    print(
        f"Runs pooled per setup: {runs}; repetitions are not independent. "
        "Rates use question-run observations; distinct questions/pairs are shown separately."
    )


def generate_report(
    *,
    variant: str = "clean",
    runs: int = 1,
    results_directory: Path = RESULTS_DIRECTORY,
) -> None:
    if not isinstance(runs, int) or isinstance(runs, bool) or runs <= 0:
        raise ValueError("--runs must be a positive integer.")
    candidates = _candidate_runs(results_directory, variant=variant)
    scope = _select_scope(candidates, runs)
    single_runs = candidates[("single_shot", True, scope)][:runs]
    no_clean_runs = candidates[("analyst", False, scope)][:runs]
    clean_runs = candidates[("analyst", True, scope)][:runs]

    expected_cases = run_benchmark._question_cases(
        scope,
        variant=None if variant == "clean" else variant,
    )
    expected_ids = {case.question_id for case in expected_cases}
    setup_runs = [
        ("Single-shot LLM", single_runs, False),
        ("Code agent, no cleaning", no_clean_runs, False),
        ("Code agent + cleaning", clean_runs, False),
        ("Code agent + cleaning + verifier", clean_runs, True),
    ]

    id_sets: dict[str, set[str]] = {}
    differences: list[str] = []
    for label, selected_runs, _ in setup_runs:
        pooled = _pool_runs(selected_runs)
        collected: set[str] = set()
        for _, path, payload in pooled:
            ids = _record_ids(payload, path)
            if ids != expected_ids:
                missing = sorted(expected_ids - ids)
                extra = sorted(ids - expected_ids)
                differences.append(
                    f"{label} run {path.name} has different question ids: "
                    f"missing={missing}; extra={extra}."
                )
            collected.update(ids)
        id_sets[label] = collected
    if differences:
        raise ValueError("Ablation runs have different question ids: " + "; ".join(differences))
    reference_ids = id_sets[setup_runs[0][0]]
    setup_differences = [
        f"{label}: missing={sorted(reference_ids - ids)}, "
        f"extra={sorted(ids - reference_ids)}"
        for label, ids in id_sets.items()
        if ids != reference_ids
    ]
    if setup_differences:
        raise ValueError(
            "Ablation setups have different question ids: "
            + "; ".join(setup_differences)
        )

    rows = []
    for label, selected_runs, with_verifier in setup_runs:
        metrics = _summarize_setup(
            _pool_runs(selected_runs),
            expected_behavior_ids={
                case.question_id
                for case in expected_cases
                if case.question.get("expected_behavior") is not None
            },
            with_verifier=with_verifier,
        )
        rows.append((label, metrics))
    print(f"Ablation report: variant={variant}, dataset scope={scope}")
    _print_table(rows, runs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="clean")
    parser.add_argument("--runs", type=_parse_runs, default=1)
    return parser


def _parse_runs(value: str) -> int:
    try:
        runs = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--runs must be a positive integer.") from error
    if runs <= 0:
        raise argparse.ArgumentTypeError("--runs must be a positive integer.")
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        generate_report(variant=args.variant, runs=args.runs)
    except (ValueError, FileNotFoundError) as error:
        print(f"Ablation report failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
