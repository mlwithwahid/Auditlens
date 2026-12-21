"""Persistence, caching, mutation, and metrics for verifier benchmark runs."""

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core.agents import Figure
from core.ingest import mask_text
from core.verify import LedgerEntry, ledger_from_cached_outcome

CACHE_SCHEMA_VERSION = 1
VERIFICATION_CACHE_DIRECTORY = Path("data/cache/verifier")
VERIFICATION_STATUSES = ("VERIFIED", "MISMATCH", "UNVERIFIABLE")
CLAIM_STATUSES = (*VERIFICATION_STATUSES, "NOT_RUN")


def _mask_json_text(value: Any) -> Any:
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, list):
        return [_mask_json_text(item) for item in value]
    if isinstance(value, dict):
        return {
            _mask_json_text(key): _mask_json_text(item)
            for key, item in value.items()
        }
    return value


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(
            _mask_json_text(dict(payload)),
            temporary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        temporary.write("\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def write_json_unique(
    directory: Path,
    stem: str,
    suffix: str,
    payload: Mapping[str, object],
    *,
    mask_text: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    values = _mask_json_text(dict(payload)) if mask_text else dict(payload)
    serialized = json.dumps(
        values,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ) + "\n"
    counter = 1
    while True:
        path = directory / f"{stem}-{counter:06d}{suffix}"
        try:
            with path.open("x", encoding="utf-8") as destination:
                destination.write(serialized)
                destination.flush()
                os.fsync(destination.fileno())
        except FileExistsError:
            counter += 1
            continue
        return path


def cache_key_metadata(
    *,
    dataset: str,
    variant: str,
    question_id: str,
    cleaning_version: int | str,
    clean_on: bool,
    verifier_model: str,
    cleaned_data_sha256: str,
) -> dict[str, object]:
    return {
        "dataset": dataset,
        "variant": variant,
        "question_id": question_id,
        "cleaning_version": cleaning_version,
        "clean_on": clean_on,
        "verifier_model": verifier_model,
        "cleaned_data_sha256": cleaned_data_sha256,
    }


def cache_key(metadata: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(metadata),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_path(cache_directory: Path, metadata: Mapping[str, object]) -> Path:
    return cache_directory / f"{cache_key(metadata)}.json"


def _is_infrastructure_failure(reason: object) -> bool:
    return isinstance(reason, str) and reason.casefold().startswith((
        "verifier network error",
        "verifier infrastructure error",
    ))


def write_verifier_cache(
    cache_directory: Path,
    metadata: Mapping[str, object],
    *,
    source_sha256: str,
    verifier_sql: str | None,
    columns: list[str] | None,
    rows: list[list[object]] | None,
    row_count: int | None,
    failure_reason: str | None,
    cleaning_log: list[dict[str, object]],
    verifier_cleaning_version: str,
    verifier_cost_usd: float,
    input_tokens: int,
    output_tokens: int,
    verifier_latency_s: float,
    verifier_attempts: int = 0,
) -> Path:
    if _is_infrastructure_failure(failure_reason):
        raise ValueError("Verifier infrastructure failures must not be cached.")
    key = cache_key(metadata)
    path = cache_directory / f"{key}.json"
    multirow = row_count is not None and row_count > 1
    payload: dict[str, object] = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cacheable": True,
        "cache_key": key,
        "key": dict(metadata),
        "verifier_model": metadata["verifier_model"],
        "source_sha256": source_sha256,
        "verifier_sql": verifier_sql,
        "columns": columns,
        "rows": None if multirow else rows,
        "row_count": row_count,
        "multirow": multirow,
        "failure_reason": (
            "list answers not supported yet"
            if multirow
            else failure_reason
        ),
        "cleaning_log": cleaning_log,
        "verifier_cleaning_version": verifier_cleaning_version,
        "verifier_cost_usd": verifier_cost_usd,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "verifier_latency_s": verifier_latency_s,
        "verifier_attempts": verifier_attempts,
    }
    write_json_atomic(path, payload)
    return path


def read_verifier_cache(
    path: Path,
    expected_metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read verifier cache {path}.") from error
    if not isinstance(payload, dict) or payload.get("cache_schema_version") != (
        CACHE_SCHEMA_VERSION
    ):
        raise ValueError(f"Invalid verifier cache record: {path}.")
    if _is_infrastructure_failure(payload.get("failure_reason")):
        raise ValueError(f"Verifier infrastructure failure found in cache: {path}.")
    metadata = payload.get("key")
    if not isinstance(metadata, dict) or payload.get("cache_key") != cache_key(metadata):
        raise ValueError(f"Verifier cache key does not match its contents: {path}.")
    if expected_metadata is not None and metadata != dict(expected_metadata):
        raise ValueError(f"Verifier cache key does not match requested record: {path}.")
    return payload


def find_verifier_cache(
    cache_directory: Path,
    *,
    dataset: str,
    variant: str,
    question_id: str,
    cleaning_version: int | str,
    clean_on: bool,
    source_sha256: str,
    verifier_model: str | None = None,
) -> tuple[Path, dict[str, object]] | None:
    matches: list[tuple[Path, dict[str, object]]] = []
    if not cache_directory.is_dir():
        return None
    expected = {
        "dataset": dataset,
        "variant": variant,
        "question_id": question_id,
        "cleaning_version": cleaning_version,
        "clean_on": clean_on,
    }
    for path in sorted(cache_directory.glob("*.json")):
        payload = read_verifier_cache(path)
        metadata = payload["key"]
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid verifier cache key in {path}.")
        if any(metadata.get(key) != value for key, value in expected.items()):
            continue
        if verifier_model is not None and metadata.get("verifier_model") != verifier_model:
            continue
        if payload.get("source_sha256") != source_sha256:
            continue
        if payload.get("cacheable") is not True:
            continue
        matches.append((path, payload))
    if len(matches) > 1:
        raise ValueError(
            f"Multiple verifier cache records match {question_id}; specify "
            "--verifier-model to select one."
        )
    return matches[0] if matches else None


def ledger_from_cache(
    payload: Mapping[str, object],
    record: Mapping[str, object],
    *,
    figures: Sequence[Figure] | None = None,
) -> list[LedgerEntry]:
    question_id = record.get("id")
    code = record.get("generated_code")
    if not isinstance(question_id, str) or not isinstance(code, str):
        raise ValueError("A result record needs an id and generated_code for its ledger.")
    if figures is None:
        raw_figures = record.get("figures")
        if not isinstance(raw_figures, list):
            raise ValueError(f"Result {question_id} does not contain structured figures.")
        figures = [Figure.model_validate(item) for item in raw_figures]
    metadata = payload["key"]
    if not isinstance(metadata, dict):
        raise ValueError("Verifier cache is missing its key metadata.")
    columns = payload.get("columns")
    rows = payload.get("rows")
    if columns is not None and (
        not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
    ):
        raise ValueError("Verifier cache columns are invalid.")
    if rows is not None and (
        not isinstance(rows, list)
        or not all(isinstance(row, list) for row in rows)
    ):
        raise ValueError("Verifier cache rows are invalid.")
    verifier_model = metadata.get("verifier_model")
    cleaning_version = payload.get("verifier_cleaning_version")
    if not isinstance(cleaning_version, str):
        cleaning_version = metadata.get("cleaning_version")
    cost = payload.get("verifier_cost_usd")
    latency = payload.get("verifier_latency_s")
    attempts = payload.get("verifier_attempts", 0)
    if (
        not isinstance(verifier_model, str)
        or not isinstance(cleaning_version, (str, int))
        or not isinstance(cost, (int, float))
        or isinstance(cost, bool)
        or not isinstance(latency, (int, float))
        or isinstance(latency, bool)
        or not isinstance(attempts, int)
        or isinstance(attempts, bool)
        or attempts < 0
    ):
        raise ValueError("Verifier cache metadata is incomplete.")
    return ledger_from_cached_outcome(
        question_id,
        figures,
        code,
        columns=columns,
        rows=rows,
        verifier_sql=payload.get("verifier_sql")
        if isinstance(payload.get("verifier_sql"), str)
        else None,
        failure_reason=payload.get("failure_reason")
        if isinstance(payload.get("failure_reason"), str)
        else None,
        cleaning_version=str(cleaning_version),
        verifier_model=verifier_model,
        verifier_cost_usd=float(cost),
        verifier_latency_s=float(latency),
        verifier_attempts=attempts,
    )


def question_status(ledger: Sequence[Mapping[str, object]]) -> str:
    statuses = [entry.get("status") for entry in ledger]
    if "NOT_RUN" in statuses:
        return "NOT_RUN"
    if not statuses or any(status not in VERIFICATION_STATUSES for status in statuses):
        return "UNVERIFIABLE"
    if "MISMATCH" in statuses:
        return "MISMATCH"
    if "UNVERIFIABLE" in statuses:
        return "UNVERIFIABLE"
    return "VERIFIED"


def _is_text_figure(figure: Mapping[str, object]) -> bool:
    value = figure.get("value")
    unit = figure.get("unit")
    return isinstance(value, str) or (
        isinstance(unit, str) and unit.strip().casefold() == "text"
    )


def _is_multirow_unverifiable(
    ledger: Sequence[Mapping[str, object]],
    cached_outcome: Mapping[str, object] | None,
) -> bool:
    if cached_outcome and cached_outcome.get("multirow") is True:
        return True
    rows = cached_outcome.get("rows") if cached_outcome else None
    if isinstance(rows, list) and len(rows) > 1:
        return True
    return any(
        entry.get("status") == "UNVERIFIABLE"
        and "list answers not supported yet" in str(entry.get("reason", "")).casefold()
        for entry in ledger
    )


def _known_limitation_caused_unverifiable(
    ledger: Sequence[Mapping[str, object]],
) -> bool:
    known_reasons = (
        "list answers not supported yet",
        "result column count does not match",
        "positional alignment is unavailable",
        "text answers are not supported",
    )
    return any(
        entry.get("status") == "UNVERIFIABLE"
        and any(
            phrase in str(entry.get("reason", "")).casefold()
            for phrase in known_reasons
        )
        for entry in ledger
    )


def verification_metrics(
    questions: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    matrix = {
        correctness: {status: 0 for status in VERIFICATION_STATUSES}
        for correctness in ("correct", "wrong")
    }
    figure_statuses: list[dict[str, object]] = []
    dangerous_verified: list[str] = []
    dangerous_mismatch: list[str] = []
    text_total = text_unverifiable = 0
    multirow_total = multirow_unverifiable = 0
    added_cost = 0.0
    added_latency = 0.0
    claim_status_counts = {status: 0 for status in CLAIM_STATUSES}
    not_run_claim_ids: list[str] = []
    cached_claim_count = 0
    model_call_claim_count = 0
    for question in questions:
        question_id = question.get("id")
        if not isinstance(question_id, str):
            continue
        ledger = question.get("ledger")
        if not isinstance(ledger, list):
            continue
        entries = [entry for entry in ledger if isinstance(entry, dict)]
        if not entries:
            continue
        cached_claim_ids = question.get("cached_claim_ids")
        if isinstance(cached_claim_ids, list):
            cached_ids = {
                claim_id
                for claim_id in cached_claim_ids
                if isinstance(claim_id, str)
            }
        elif question.get("cache_hit") is True:
            cached_ids = {
                claim_id
                for entry in entries
                if isinstance((claim_id := entry.get("claim_id")), str)
            }
        else:
            cached_ids = set()
        cached_claim_count += sum(
            isinstance(entry.get("claim_id"), str)
            and entry.get("claim_id") in cached_ids
            for entry in entries
        )
        for entry in entries:
            status_value = entry.get("status")
            if isinstance(status_value, str) and status_value in claim_status_counts:
                claim_status_counts[status_value] += 1
            if status_value == "NOT_RUN":
                claim_id = entry.get("claim_id")
                if isinstance(claim_id, str):
                    not_run_claim_ids.append(claim_id)
            claim_id = entry.get("claim_id")
            attempts = entry.get("verifier_attempts")
            if (
                isinstance(claim_id, str)
                and claim_id not in cached_ids
                and isinstance(attempts, int)
                and not isinstance(attempts, bool)
                and attempts > 0
            ):
                model_call_claim_count += 1
        status = question_status(entries)
        correctness = "correct" if question.get("analyst_status") == "correct" else "wrong"
        if status != "NOT_RUN":
            matrix[correctness][status] += 1
        if correctness == "wrong" and status == "VERIFIED":
            dangerous_verified.append(question_id)
        if correctness == "correct" and status == "MISMATCH":
            dangerous_mismatch.append(question_id)
        figures = question.get("figures")
        figure_list = figures if isinstance(figures, list) else []
        known_limitation = _known_limitation_caused_unverifiable(entries)
        if any(
            isinstance(figure, dict) and _is_text_figure(figure)
            for figure in figure_list
        ):
            text_total += 1
            text_unverifiable += status == "UNVERIFIABLE" and known_limitation
        cache = question.get("cache")
        cached = cache if isinstance(cache, dict) else None
        if _is_multirow_unverifiable(entries, cached):
            multirow_total += 1
            multirow_unverifiable += status == "UNVERIFIABLE" and known_limitation
        for index, entry in enumerate(entries):
            figure_statuses.append({
                "question_id": question_id,
                "claim_index": index,
                "label": entry.get("label"),
                "status": entry.get("status"),
            })
        added_cost += float(question.get("added_cost_usd", 0.0))
        added_latency += float(question.get("added_latency_s", 0.0))
    correct_total = sum(matrix["correct"].values())
    wrong_total = sum(matrix["wrong"].values())
    question_total = correct_total + wrong_total
    caught_wrong = matrix["wrong"]["MISMATCH"]
    false_alarm_correct = matrix["correct"]["MISMATCH"]
    total_unverifiable = matrix["correct"]["UNVERIFIABLE"] + matrix["wrong"]["UNVERIFIABLE"]
    return {
        "confusion_matrix": matrix,
        "claim_count": sum(claim_status_counts.values()),
        "claim_status_counts": claim_status_counts,
        "not_run_claim_ids": not_run_claim_ids,
        "cached_claim_count": cached_claim_count,
        "model_call_claim_count": model_call_claim_count,
        "catch_rate_on_wrong": caught_wrong / wrong_total if wrong_total else None,
        "false_alarm_rate_on_correct": (
            false_alarm_correct / correct_total if correct_total else None
        ),
        "unverifiable_rate": total_unverifiable / question_total if question_total else None,
        "added_cost_usd": round(added_cost, 10),
        "added_latency_s_per_question": (
            added_latency / question_total if question_total else 0.0
        ),
        "added_latency_s_total": added_latency,
        "dangerous_cells": {
            "wrong_marked_verified": dangerous_verified,
            "correct_marked_mismatch": dangerous_mismatch,
        },
        "text_unverifiable": {
            "unverifiable": text_unverifiable,
            "total": text_total,
            "share": text_unverifiable / text_total if text_total else None,
        },
        "multirow_unverifiable": {
            "unverifiable": multirow_unverifiable,
            "total": multirow_total,
            "share": multirow_unverifiable / multirow_total if multirow_total else None,
        },
        "per_figure_statuses": figure_statuses,
    }


def _normalized_text(value: str) -> str:
    return value.strip().casefold()


def mutate_figure(
    figure: Mapping[str, object],
    text_pool: Sequence[str],
) -> tuple[object | None, str | None]:
    value = figure.get("value")
    unit = figure.get("unit")
    unit_text = unit.strip().casefold() if isinstance(unit, str) else ""
    if isinstance(value, str):
        original = _normalized_text(value)
        alternative = next(
            (
                candidate
                for candidate in text_pool
                if _normalized_text(candidate) != original
            ),
            None,
        )
        return (alternative, "text_swap") if alternative is not None else (None, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, None
    if not math.isfinite(float(value)):
        return None, None
    if "%" in unit_text or "percent" in unit_text or "percentage" in unit_text:
        return value + 1, "percent_plus_1_point"
    if any(token in unit_text for token in ("usd", "dollar", "currency", "money", "$")):
        if value == 0:
            return None, None
        return value * 1.02, "money_plus_2_percent"
    if float(value).is_integer():
        return value + 1, "whole_number_plus_1"
    return None, None


def mutation_report(
    mutations: Sequence[Mapping[str, object]],
    cache_missing_ids: Sequence[str],
    not_mutable: Mapping[str, int],
) -> dict[str, object]:
    by_type: dict[str, dict[str, object]] = {}
    leaked: list[dict[str, object]] = []
    for mutation in mutations:
        kind = str(mutation["corruption_type"])
        counts = by_type.setdefault(
            kind,
            {
                "attempted": 0,
                "caught": 0,
                "let_through": 0,
                "unverifiable": 0,
            },
        )
        counts["attempted"] = int(counts["attempted"]) + 1
        status = mutation.get("status")
        if status == "MISMATCH":
            counts["caught"] = int(counts["caught"]) + 1
        elif status == "VERIFIED":
            counts["let_through"] = int(counts["let_through"]) + 1
            leaked.append({
                "question_id": mutation.get("question_id"),
                "claim_index": mutation.get("claim_index"),
                "corruption_type": kind,
                "corrupted_value": mutation.get("corrupted_value"),
            })
        else:
            counts["unverifiable"] = int(counts["unverifiable"]) + 1
    for counts in by_type.values():
        caught = int(counts["caught"])
        let_through = int(counts["let_through"])
        compared = caught + let_through
        counts["catch_rate"] = caught / compared if compared else None
    return {
        "corruption_types": by_type,
        "not_mutable": dict(not_mutable),
        "cache_missing_question_ids": list(cache_missing_ids),
        "comparator_leaks": leaked,
        "mutations": list(mutations),
    }
