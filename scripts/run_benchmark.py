"""Run the analyst against the versioned benchmark questions."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from google.genai.errors import APIError

from core.agents import (
    AnalystAgent,
    AnalystExecutionError,
    AnalystResult,
    ClarifyingQuestionResponse,
    RefusalResponse,
)
from core.agents.analyst import DEFAULT_PROMPT_FILE
from core.eval_scoring import ScoreOutcome, ScoreStatus, score_response
from core.llm.client import (
    DEFAULT_MODELS_FILE,
    DEFAULT_SPEND_FILE,
    SpendLimitError,
    calculate_cost,
    load_api_key,
)
from core.llm.fake import FakeProvider
from core.llm.gemini import MissingAPIKeyError
from core.llm.types import Completion, Provider
from eval.ground_truth import (
    GROUND_TRUTH,
    GROUND_TRUTH_HR,
    load_hr,
    load_superstore,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIRECTORY = REPOSITORY_ROOT / "data" / "results"
SUMMARY_FILE = REPOSITORY_ROOT / "docs" / "results.md"
MESSY_DIRECTORY = REPOSITORY_ROOT / "data" / "messy"
MESSY_MANIFEST_FILE = MESSY_DIRECTORY / "manifest.json"
QUESTION_FILES = {
    "superstore": REPOSITORY_ROOT / "eval" / "questions.yaml",
    "hr": REPOSITORY_ROOT / "eval" / "questions_hr.yaml",
}
COST_ESTIMATE_LIMITS = {
    "input_tokens_per_call": 15_000,
    "output_tokens_per_call": 4_000,
    "attempts_per_question": 3,
}
CLEANING_VERSION = 2
SCORED_RESUME_STATUSES = {
    "correct",
    "wrong_answer",
    "wrong_number",
    "wrongly_refused",
    "invalid_output",
    "sandbox_error",
}
SUMMARY_STATUSES = (
    "correct",
    "wrong_number",
    "wrong_answer",
    "wrongly_refused",
    "invalid_output",
    "sandbox_error",
    "provider_error",
    "budget_stopped",
)
SUMMARY_STATUS_LABELS = {
    "correct": "Correct",
    "wrong_number": "Wrong-number",
    "wrong_answer": "Wrong-answer",
    "wrongly_refused": "Wrongly-refused",
    "invalid_output": "Invalid-output",
    "sandbox_error": "Sandbox-error",
    "provider_error": "Provider-error",
    "budget_stopped": "Budget-stopped",
}


class BenchmarkPreflightError(RuntimeError):
    """Raised when a run cannot safely start."""


class ProviderCallError(RuntimeError):
    def __init__(self, error_label: str, final_error: str | None = None) -> None:
        super().__init__(error_label)
        self.error_label = error_label
        self.final_error = final_error or error_label


class ProviderAuthenticationError(RuntimeError):
    """Raised when a provider call reports an authentication problem."""


class BenchmarkRunAbort(RuntimeError):
    def __init__(self, message: str, result_path: Path) -> None:
        super().__init__(message)
        self.result_path = result_path


@dataclass(frozen=True)
class DatasetRuntime:
    config_file: Path
    load_ground_truth: Callable[[], pd.DataFrame]
    ground_truth: Mapping[str, Callable[[pd.DataFrame], object]]


DATASET_RUNTIMES = {
    "superstore": DatasetRuntime(
        config_file=QUESTION_FILES["superstore"],
        load_ground_truth=load_superstore,
        ground_truth=GROUND_TRUTH,
    ),
    "hr": DatasetRuntime(
        config_file=QUESTION_FILES["hr"],
        load_ground_truth=load_hr,
        ground_truth=GROUND_TRUTH_HR,
    ),
}


def _is_auth_api_error(error: APIError) -> bool:
    if getattr(error, "code", None) in {401, 403}:
        return True
    details = str(error).lower()
    return (
        getattr(error, "code", None) == 400
        and ("api_key_invalid" in details or "api key" in details)
        and any(word in details for word in ("invalid", "not valid", "unauthorized"))
    )


@dataclass(frozen=True)
class QuestionCase:
    dataset: str
    variant: str
    question: dict[str, object]
    raw_file: Path
    tolerance: float
    runtime: DatasetRuntime

    @property
    def question_id(self) -> str:
        return str(self.question["id"])


class DryRunProvider(FakeProvider):
    """Return one deterministic refusal without accessing a remote provider."""

    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        completion = super().complete(messages, model)
        return Completion(
            text='{"type":"refusal","message":"Deterministic dry-run response."}',
            input_tokens=completion.input_tokens,
            output_tokens=8,
        )


class CallRecorder:
    """Track adapter calls and add the benchmark's inter-call delay."""

    def __init__(
        self,
        delegate: Provider,
        model: str,
        *,
        models_file: Path,
        delay_s: float,
        sleep: Callable[[float], None],
        free_mode: bool,
    ) -> None:
        self.delegate = delegate
        self.model = model
        self.models_file = models_file
        self.delay_s = delay_s
        self.sleep = sleep
        self.free_mode = free_mode
        self.has_called = False
        self.reset_question()

    def reset_question(self) -> None:
        self.attempts = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.generated_code: str | None = None
        self.assumptions: list[str] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        if self.has_called and self.delay_s:
            self.sleep(self.delay_s)
        self.has_called = True
        self.attempts += 1
        try:
            completion = self.delegate.complete(messages, model)
        except MissingAPIKeyError as error:
            raise ProviderAuthenticationError(
                "Gemini authentication failed. Check GEMINI_API_KEY."
            ) from error
        except APIError as error:
            if _is_auth_api_error(error):
                raise ProviderAuthenticationError(
                    "Gemini authentication failed. Check GEMINI_API_KEY."
                ) from error
            status_code = getattr(error, "code", None)
            label = f"HTTP {status_code}" if status_code is not None else "APIError"
            lines = str(error).splitlines()
            message = lines[0] if lines and lines[0] else label
            raise ProviderCallError(label, message) from error
        except Exception as error:
            label = type(error).__name__
            lines = str(error).splitlines()
            message = lines[0] if lines and lines[0] else label
            raise ProviderCallError(label, message) from error
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        if not self.free_mode:
            self.cost += calculate_cost(
                model,
                completion.input_tokens,
                completion.output_tokens,
                self.models_file,
            )
        self._capture_code(completion.text)
        return completion

    def _capture_code(self, text: str) -> None:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict) or payload.get("type") != "code":
            return
        code = payload.get("code")
        if isinstance(code, str):
            self.generated_code = code
        assumptions = payload.get("assumptions")
        if isinstance(assumptions, list) and all(
            isinstance(value, str) for value in assumptions
        ):
            self.assumptions = assumptions


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        payload = yaml.safe_load(source)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return payload


def _read_messy_manifest() -> dict[str, Any]:
    if not MESSY_MANIFEST_FILE.is_file():
        raise FileNotFoundError(f"Messy variant manifest not found: {MESSY_MANIFEST_FILE}")
    with MESSY_MANIFEST_FILE.open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("variants"), dict):
        raise ValueError(f"Invalid messy variant manifest: {MESSY_MANIFEST_FILE}")
    return manifest


def _variant_definition(variant: str) -> dict[str, Any]:
    variants = _read_messy_manifest()["variants"]
    definition = variants.get(variant)
    if not isinstance(definition, dict):
        available = ", ".join(sorted(variants))
        raise ValueError(
            f"Unknown variant {variant!r}. Available variants: {available or 'none'}."
        )
    return definition


def _variant_columns(variant: str) -> list[str]:
    definition = _variant_definition(variant)
    transformations = definition.get("transformations")
    if not isinstance(transformations, list):
        raise ValueError(f"Invalid transformations for messy variant {variant!r}.")

    columns: dict[str, None] = {}
    for transformation in transformations:
        if not isinstance(transformation, dict):
            raise ValueError(f"Invalid transformation for messy variant {variant!r}.")
        by_column = transformation.get("by_column")
        if isinstance(by_column, dict):
            for column in by_column:
                if isinstance(column, str):
                    columns[column] = None
        column = transformation.get("column")
        if isinstance(column, str):
            columns[column] = None
        listed_columns = transformation.get("columns")
        if isinstance(listed_columns, list):
            for listed_column in listed_columns:
                if isinstance(listed_column, str):
                    columns[listed_column] = None
        if transformation.get("name") == "order_date_text_format":
            columns["Order Date"] = None
    return list(columns)


def _variant_file(variant: str, dataset: str, raw_file: str) -> Path:
    definition = _variant_definition(variant)
    source_name = definition.get("source")
    filename = definition.get("file")
    if (
        not isinstance(source_name, str)
        or Path(source_name).name != source_name
        or not isinstance(filename, str)
        or Path(filename).name != filename
    ):
        raise ValueError(f"Invalid file mapping for messy variant {variant!r}.")
    dataset_source = Path(raw_file).name
    if source_name != dataset_source:
        raise ValueError(
            f"Variant {variant!r} was made from {source_name!r}, which does not match "
            f"--dataset {dataset!r} ({dataset_source!r})."
        )
    return MESSY_DIRECTORY / filename


def _print_variant_header(variant: str) -> None:
    if variant == "clean":
        print("Benchmark run (variant: clean; columns touched: none)")
        return
    columns = _variant_columns(variant)
    column_text = ", ".join(columns) if columns else "none recorded"
    print(f"Benchmark run (variant: {variant}; columns touched: {column_text})")


def _question_cases(dataset: str, variant: str | None = None) -> list[QuestionCase]:
    if variant is not None and dataset == "all":
        raise ValueError(
            "A variant applies to one dataset; choose --dataset superstore or --dataset hr."
        )
    dataset_names = ["superstore", "hr"] if dataset == "all" else [dataset]
    cases: list[QuestionCase] = []
    seen_ids: set[str] = set()

    for dataset_name in dataset_names:
        runtime = DATASET_RUNTIMES[dataset_name]
        payload = _read_yaml(runtime.config_file)
        tolerance = payload.get("default_tolerance_rel")
        questions = payload.get("questions")
        raw_file = payload.get("raw_file")
        if (
            not isinstance(tolerance, (int, float))
            or isinstance(tolerance, bool)
            or not isfinite(tolerance)
            or tolerance < 0
            or not isinstance(questions, list)
            or not isinstance(raw_file, str)
        ):
            raise ValueError(f"Invalid benchmark configuration in {runtime.config_file}.")

        selected_file = (
            _variant_file(variant, dataset_name, raw_file)
            if variant is not None
            else REPOSITORY_ROOT / raw_file
        )
        for question in questions:
            if not isinstance(question, dict) or not isinstance(question.get("id"), str):
                raise ValueError(f"Invalid question in {runtime.config_file}.")
            question_id = question["id"]
            if question_id in seen_ids:
                raise ValueError(f"Duplicate benchmark question id: {question_id}")
            seen_ids.add(question_id)
            if question.get("answerable") is True and question_id not in runtime.ground_truth:
                raise ValueError(
                    f"Answerable question {question_id} has no ground-truth function."
                )
            cases.append(QuestionCase(
                dataset=dataset_name,
                variant=variant or "clean",
                question=question,
                raw_file=selected_file,
                tolerance=float(tolerance),
                runtime=runtime,
            ))

    return cases


def _select_cases(
    cases: Sequence[QuestionCase],
    requested_ids: Sequence[str] | None,
    limit: int | None,
) -> list[QuestionCase]:
    if requested_ids is None:
        selected = list(cases)
    else:
        by_id = {case.question_id: case for case in cases}
        unknown = [question_id for question_id in requested_ids if question_id not in by_id]
        if unknown:
            raise ValueError(f"Unknown question id(s) for the selected dataset: {unknown}")
        selected = [by_id[question_id] for question_id in requested_ids]
    return selected[:limit] if limit is not None else selected


def _load_models(models_file: Path) -> dict[str, dict[str, object]]:
    payload = _read_yaml(models_file)
    models = payload.get("models")
    if not isinstance(models, dict) or not all(
        isinstance(name, str) and isinstance(config, dict)
        for name, config in models.items()
    ):
        raise ValueError(f"Invalid model configuration in {models_file}.")
    return models


def _default_model(models: Mapping[str, Mapping[str, object]]) -> str:
    defaults = [
        name
        for name, config in models.items()
        if config.get("provider") == "gemini" and config.get("default") is True
    ]
    if len(defaults) != 1:
        raise ValueError(f"Expected exactly one default Gemini model; found {len(defaults)}.")
    return defaults[0]


def _preflight_model(
    model: str,
    models: Mapping[str, Mapping[str, object]],
    *,
    dry_run: bool,
) -> None:
    model_config = models.get(model)
    if model_config is None:
        raise BenchmarkPreflightError(
            f"Preflight failed: model {model!r} is not defined in models.yaml."
        )
    provider = model_config.get("provider")
    if provider not in {"gemini", "fake"}:
        raise BenchmarkPreflightError(
            f"Preflight failed: no supported provider is configured for model {model!r}."
        )
    if not dry_run and provider == "gemini" and not load_api_key("gemini"):
        raise BenchmarkPreflightError(
            "Preflight failed: GEMINI_API_KEY was not found in the process environment "
            "or dotenv configuration."
        )


def _worst_case_cost(question_count: int, model_config: Mapping[str, object]) -> float:
    input_price = model_config.get("input_per_million")
    output_price = model_config.get("output_per_million")
    if (
        not isinstance(input_price, (int, float))
        or isinstance(input_price, bool)
        or not isfinite(input_price)
        or input_price < 0
        or not isinstance(output_price, (int, float))
        or isinstance(output_price, bool)
        or not isfinite(output_price)
        or output_price < 0
    ):
        raise BenchmarkPreflightError("Preflight failed: model pricing is invalid.")
    attempts = COST_ESTIMATE_LIMITS["attempts_per_question"]
    input_tokens = COST_ESTIMATE_LIMITS["input_tokens_per_call"]
    output_tokens = COST_ESTIMATE_LIMITS["output_tokens_per_call"]
    return question_count * attempts * (
        input_tokens * float(input_price) + output_tokens * float(output_price)
    ) / 1_000_000


def _prepare_agent(
    model: str,
    *,
    dry_run: bool,
    cache_dir: Path,
    spend_file: Path,
    models: Mapping[str, Mapping[str, object]],
    models_file: Path,
    sleep: Callable[[float], None],
) -> tuple[AnalystAgent, CallRecorder]:
    provider_name = models[model].get("provider")
    provider: Provider | None = DryRunProvider() if dry_run else None
    agent = AnalystAgent(
        provider=provider,
        prompt_file=DEFAULT_PROMPT_FILE,
        models_file=models_file,
        cache_dir=cache_dir,
        spend_file=spend_file,
    )
    agent.model = model

    if dry_run:
        selected_provider = provider
    else:
        selected_provider = agent.client.provider_registry.get(str(provider_name))
    if selected_provider is None:
        raise ValueError(f"No provider registered for model {model!r}.")

    recorder = CallRecorder(
        selected_provider,
        model,
        models_file=models_file,
        delay_s=0 if dry_run else 4,
        sleep=sleep,
        free_mode=dry_run,
    )
    if dry_run:
        agent.provider = recorder

        def fake_chat(
            messages: list[dict[str, str]],
            selected_model: str,
            provider: Provider | None = None,
        ) -> Completion:
            if provider is not recorder:
                raise RuntimeError("Dry-run provider was not selected.")
            return recorder.complete(messages, selected_model)

        agent.client.chat = fake_chat
    else:
        agent.client.provider_registry[str(provider_name)] = recorder
    return agent, recorder


def _expected_value(
    case: QuestionCase,
    dataframes: dict[str, pd.DataFrame],
) -> object:
    question = case.question
    behavior = question.get("expected_behavior")
    if isinstance(behavior, str):
        return behavior
    if question.get("answerable") is not True:
        raise ValueError(f"Unanswerable question {case.question_id} has no expected_behavior.")

    dataframe = dataframes.get(case.dataset)
    if dataframe is None:
        dataframe = case.runtime.load_ground_truth()
        dataframes[case.dataset] = dataframe
    ground_truth = case.runtime.ground_truth.get(case.question_id)
    if ground_truth is None:
        raise ValueError(f"No ground-truth function for {case.question_id}.")
    return ground_truth(dataframe)


def _is_sandbox_failure(error: BaseException) -> bool:
    message = str(error)
    return (
        "Sandbox execution failed" in message
        or "Sandbox execution timed out" in message
        or "Sandbox output was truncated" in message
        or message.startswith("Failed to build Docker image")
        or message == "Docker process output streams could not be opened"
    )


def _make_record(
    case: QuestionCase,
    *,
    status: ScoreStatus,
    expected: object,
    got: int | float | str | None,
    attempts: int,
    latency_s: float,
    input_tokens: int,
    output_tokens: int,
    cost: float,
    generated_code: str | None,
    assumptions: Sequence[str],
    extra_figures: bool = False,
    provider_error: str | None = None,
    final_error: str | None = None,
    refusal_message: str | None = None,
    clarifying_question: str | None = None,
) -> dict[str, object]:
    return {
        "id": case.question_id,
        "dataset": case.dataset,
        "variant": case.variant,
        "category": case.question["category"],
        "status": status,
        "got": got,
        "expected": expected,
        "attempts": attempts,
        "latency": round(latency_s, 3),
        "latency_unit": "seconds",
        "tokens": {"input": input_tokens, "output": output_tokens},
        "cost": round(cost, 10),
        "generated_code": generated_code,
        "assumptions": list(assumptions),
        "extra_figures": extra_figures,
        "provider_error": provider_error,
        "final_error": final_error[:200] if final_error is not None else None,
        "refusal_message": refusal_message,
        "clarifying_question": clarifying_question,
    }


def _last_attempt_error(error: AnalystExecutionError) -> str:
    message = str(error)
    marker = "Last error: "
    if marker in message:
        message = message.rsplit(marker, 1)[-1]
    return message.splitlines()[0][:200]


def _run_case(
    case: QuestionCase,
    agent: AnalystAgent,
    recorder: CallRecorder,
    expected: object,
    clean: bool = True,
) -> dict[str, object]:
    if not case.raw_file.is_file():
        raise FileNotFoundError(f"Benchmark dataset file not found: {case.raw_file}")
    recorder.reset_question()
    started = time.perf_counter()
    response: AnalystResult | RefusalResponse | ClarifyingQuestionResponse | None = None
    forced_status: ScoreStatus | None = None
    provider_error: str | None = None
    final_error: str | None = None
    refusal_message: str | None = None
    clarifying_question: str | None = None
    try:
        response = agent.run(
            case.raw_file,
            str(case.question["question"]),
            clean=clean,
        )
    except SpendLimitError:
        forced_status = "budget_stopped"
        final_error = "Spend limit reached."
    except ProviderAuthenticationError:
        forced_status = "provider_error"
        provider_error = "authentication"
        final_error = "Provider authentication failed."
    except ProviderCallError as error:
        forced_status = "provider_error"
        provider_error = error.error_label
        final_error = error.final_error
    except AnalystExecutionError as error:
        forced_status = "sandbox_error" if _is_sandbox_failure(error) else "invalid_output"
        final_error = _last_attempt_error(error)
    except FileNotFoundError as error:
        if error.filename == "docker":
            forced_status = "sandbox_error"
            final_error = "Docker executable was not found."
        else:
            raise
    except TimeoutError:
        forced_status = "sandbox_error"
        final_error = "Sandbox execution timed out."
    except subprocess.SubprocessError:
        forced_status = "sandbox_error"
        final_error = "Sandbox process failed."
    except OSError as error:
        if _is_sandbox_failure(error):
            forced_status = "sandbox_error"
            final_error = "Sandbox execution failed."
        else:
            raise
    except RuntimeError as error:
        if _is_sandbox_failure(error):
            forced_status = "sandbox_error"
            final_error = "Sandbox execution failed."
        else:
            raise
    latency_s = time.perf_counter() - started

    if forced_status == "budget_stopped":
        outcome = ScoreOutcome("budget_stopped", None, False)
    elif forced_status == "provider_error":
        outcome = ScoreOutcome("provider_error", None, False)
    elif forced_status is not None:
        outcome = ScoreOutcome(forced_status, None, False)
    elif response is not None:
        outcome = score_response(
            case.question,
            response,
            expected=expected,
            tolerance=case.tolerance,
        )
        if isinstance(response, RefusalResponse):
            refusal_message = response.message
        elif isinstance(response, ClarifyingQuestionResponse):
            clarifying_question = response.question
    else:
        raise RuntimeError("Analyst run returned no response and no classified error.")

    if isinstance(response, AnalystResult):
        generated_code = response.code
        assumptions = response.assumptions
    else:
        generated_code = recorder.generated_code
        assumptions = recorder.assumptions

    return _make_record(
        case,
        status=outcome.status,
        expected=expected,
        got=outcome.got,
        attempts=recorder.attempts,
        latency_s=latency_s,
        input_tokens=recorder.input_tokens,
        output_tokens=recorder.output_tokens,
        cost=recorder.cost,
        generated_code=generated_code,
        assumptions=assumptions,
        extra_figures=outcome.extra_figures,
        provider_error=provider_error,
        final_error=final_error,
        refusal_message=refusal_message,
        clarifying_question=clarifying_question,
    )


def _read_resume(
    path: Path,
    model: str,
    dry_run: bool,
    *,
    dataset: str,
    variant: str,
    clean: bool,
) -> dict[str, dict[str, object]]:
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Resume file has no results list: {path}")
    if payload.get("model") != model:
        raise ValueError("Resume file model does not match the selected model.")
    if payload.get("dry_run") is not dry_run:
        raise ValueError("Resume file dry-run mode does not match the selected mode.")
    if payload.get("variant", "clean") != variant:
        raise ValueError("Resume file variant does not match the selected variant.")
    if payload.get("clean_on", False) is not clean:
        raise ValueError("Resume file cleaning mode does not match the selected mode.")

    records: dict[str, dict[str, object]] = {}
    for record in payload["results"]:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("id"), str)
            or record.get("status") not in (
                SCORED_RESUME_STATUSES | {"provider_error", "budget_stopped"}
            )
        ):
            raise ValueError(f"Invalid question record in resume file: {path}")
        attempts = record.get("attempts", 0)
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0:
            raise ValueError(f"Invalid attempt count in resume file: {path}")
        if record.get("variant", payload.get("variant", "clean")) != variant:
            raise ValueError("Resume file contains a record for a different variant.")
        if (
            dataset != "all"
            and record.get("dataset", dataset) != dataset
        ):
            raise ValueError("Resume file contains a record for a different dataset.")
        if record["id"] in records:
            raise ValueError(f"Duplicate question record in resume file: {path}")
        records[record["id"]] = record
    return records


def _read_spend(path: Path) -> float:
    if not path.exists():
        return 0.0
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload.get("total_usd", 0.0))


def _latency_seconds(record: Mapping[str, object]) -> float:
    latency = float(record["latency"])
    unit = record.get("latency_unit")
    if unit == "milliseconds" or (unit is None and latency > 1000):
        return latency / 1000
    return latency


def _summarize(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    evaluated = [
        record
        for record in records
        if record["status"] not in {"budget_stopped", "provider_error"}
    ]
    attempted = [record for record in records if record["status"] != "budget_stopped"]
    total = len(evaluated)
    correct = sum(record["status"] == "correct" for record in evaluated)
    provider_error_count = sum(record["status"] == "provider_error" for record in records)
    attempted_count = sum(int(record.get("attempts", 0)) > 0 for record in records)
    retried_count = sum(int(record.get("attempts", 0)) > 1 for record in records)
    category_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in evaluated:
        category = str(record["category"])
        category_counts[category][0] += 1
        category_counts[category][1] += record["status"] == "correct"

    status_counts = {
        status: sum(record["status"] == status for record in records)
        for status in SUMMARY_STATUSES
    }
    status_ids = {
        status: [
            str(record["id"]) for record in records if record["status"] == status
        ]
        for status in SUMMARY_STATUSES
    }
    status_rates = {
        status: count / len(records) if records else None
        for status, count in status_counts.items()
    }
    latency_values = [_latency_seconds(record) for record in attempted]
    summary: dict[str, object] = {
        "accuracy": correct / len(records) if records else None,
        "accuracy_excluding_provider_errors": (
            correct / (len(records) - provider_error_count)
            if len(records) > provider_error_count
            else None
        ),
        "provider_error_count": provider_error_count,
        "accuracy_by_category": {
            category: {"correct": values[1], "total": values[0],
                       "accuracy": values[1] / values[0]}
            for category, values in sorted(category_counts.items())
        },
        "wrongly_refused_rate": status_rates["wrongly_refused"],
        "invalid_output_rate": status_rates["invalid_output"],
        "sandbox_error_rate": status_rates["sandbox_error"],
        "provider_error_rate": status_rates["provider_error"],
        "status_counts": status_counts,
        "status_rates": status_rates,
        "status_ids": status_ids,
        "total_questions": len(records),
        "total_cost": round(sum(float(record["cost"]) for record in records), 10),
        "average_latency": (
            sum(latency_values) / len(attempted) if attempted else None
        ),
        "failed_question_ids": [
            str(record["id"]) for record in records if record["status"] != "correct"
        ],
        "scored_questions": total,
        "correct_questions": correct,
        "attempted_questions": attempted_count,
        "attempts_over_one": retried_count,
        "attempts_over_one_rate": (
            retried_count / attempted_count if attempted_count else None
        ),
    }
    return summary


def _format_rate(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def _format_status_rate(summary: Mapping[str, object], status: str) -> str:
    counts = summary["status_counts"]
    rates = summary["status_rates"]
    if not isinstance(counts, dict) or not isinstance(rates, dict):
        raise ValueError("Summary is missing status counts or rates.")
    rate_value = rates[status]
    rate_text = "n/a" if rate_value is None else f"{float(rate_value) * 100:.1f}%"
    return f"{counts[status]}/{summary['total_questions']} ({rate_text})"


def _print_summary(summary: Mapping[str, object], variant: str) -> None:
    print(f"Benchmark summary (variant: {variant})")
    print(f"Accuracy (all questions): {_format_rate(summary['accuracy'])}")
    print(
        "Accuracy (excluding provider_error): "
        f"{_format_rate(summary['accuracy_excluding_provider_errors'])} "
        f"(provider_error count: {summary['provider_error_count']})"
    )
    print("Accuracy by category:")
    category_summary = summary["accuracy_by_category"]
    if isinstance(category_summary, dict):
        for category, values in category_summary.items():
            print(f"  {category}: {_format_rate(values['accuracy'])}")
    status_ids = summary["status_ids"]
    if not isinstance(status_ids, dict):
        raise ValueError("Summary is missing status ids.")
    for status in SUMMARY_STATUSES:
        ids = status_ids[status]
        id_text = ", ".join(ids) if ids else "none"
        print(
            f"{SUMMARY_STATUS_LABELS[status]}: "
            f"{_format_status_rate(summary, status)}; ids: {id_text}"
        )
    print(
        "Attempts > 1: "
        f"{summary['attempts_over_one']}/{summary['attempted_questions']} "
        f"({_format_rate(summary['attempts_over_one_rate'])})"
    )
    print(f"Total cost: ${float(summary['total_cost']):.8f}")
    average_latency = summary["average_latency"]
    print(
        "Average latency: "
        + ("n/a" if average_latency is None else f"{float(average_latency):.1f}s")
    )
    failed_ids = summary["failed_question_ids"]
    print(f"Failed question ids: {', '.join(failed_ids) if failed_ids else 'none'}")


def _summary_markdown(
    summary: Mapping[str, object],
    *,
    date_text: str,
    model: str,
    label: str,
    variant: str,
) -> str:
    accuracy_by_category = summary["accuracy_by_category"]
    if isinstance(accuracy_by_category, dict):
        category_text = "; ".join(
            f"{category} {_format_rate(values['accuracy'])}"
            for category, values in accuracy_by_category.items()
        ) or "none"
    else:
        category_text = "none"
    failed_ids = summary["failed_question_ids"]
    failed_text = ", ".join(failed_ids) if failed_ids else "none"
    average_latency = summary["average_latency"]
    average_text = "n/a" if average_latency is None else f"{float(average_latency):.1f}s"
    status_ids = summary["status_ids"]
    if not isinstance(status_ids, dict):
        raise ValueError("Summary is missing status ids.")
    status_text = "; ".join(
        f"{SUMMARY_STATUS_LABELS[status]} {_format_status_rate(summary, status)}; "
        f"ids: {', '.join(status_ids[status]) if status_ids[status] else 'none'}"
        for status in SUMMARY_STATUSES
    )
    return (
        f"## {date_text} - Benchmark summary (variant: {variant})\n"
        f"- Model: {model}; variant: {variant}; label: {label}\n"
        f"- Accuracy (all questions): {_format_rate(summary['accuracy'])}; "
        f"excluding provider_error: "
        f"{_format_rate(summary['accuracy_excluding_provider_errors'])} "
        f"(provider_error count: {summary['provider_error_count']}); "
        f"({summary['correct_questions']}/{summary['total_questions']} questions); "
        f"by category: {category_text}\n"
        f"- Statuses (count/all questions, ids): {status_text}\n"
        f"- Total cost: ${float(summary['total_cost']):.8f}; "
        f"average latency: {average_text}; failed ids: {failed_text}\n"
        f"- Attempts > 1: {summary['attempts_over_one']}/"
        f"{summary['attempted_questions']} "
        f"({_format_rate(summary['attempts_over_one_rate'])})\n"
    )


def _error_category(error: str) -> str:
    lowered = error.lower()
    if "invalid json" in lowered or "not valid json" in lowered:
        return "invalid_json"
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if "keyerror" in lowered or "key error" in lowered:
        return "key_error"
    if "typeerror" in lowered or "type error" in lowered:
        return "type_error"
    if "parse" in lowered or "syntaxerror" in lowered or "syntax error" in lowered:
        return "parse_error"
    return "other"


def _failure_value(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, (str, int, float, bool)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = f"<{type(value).__name__}>"
    return text.replace("\r", " ").replace("\n", " ")[:80]


def _failure_results_path(
    results_file: str,
    results_directory: Path | None = None,
) -> Path:
    if results_directory is None:
        results_directory = RESULTS_DIRECTORY
    if results_file.casefold() == "latest":
        paths = list(results_directory.glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"No saved benchmark results found in {results_directory}.")
        return max(paths, key=lambda path: path.stat().st_mtime)
    path = Path(results_file)
    if not path.is_file() and not path.is_absolute():
        path = results_directory / path
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark results file not found: {path}")
    return path


def _print_failures(
    results_file: str,
    results_directory: Path | None = None,
) -> None:
    path = _failure_results_path(results_file, results_directory)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in benchmark result {path}.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Benchmark result has no results list: {path}")

    failures: list[dict[str, object]] = []
    for record in payload["results"]:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("id"), str)
            or not isinstance(record.get("status"), str)
        ):
            raise ValueError(f"Invalid question record in benchmark result {path}.")
        if record["status"] != "correct":
            failures.append(record)
    if not failures:
        print("No failed questions.")
        return
    for record in failures:
        question_id = record.get("id", "unknown")
        status = record.get("status", "unknown")
        attempts = record.get("attempts", 0)
        error = record.get("final_error") or record.get("provider_error") or "not recorded"
        error_line = str(error).splitlines()[0][:200]
        reply_lines = []
        for field in ("refusal_message", "clarifying_question"):
            reply = record.get(field)
            if isinstance(reply, str):
                reply_lines.append(f"{field}={json.dumps(reply, ensure_ascii=False)}")
        reply_text = f" | {' | '.join(reply_lines)}" if reply_lines else ""
        print(
            f"{question_id} | {status} | got={_failure_value(record.get('got'))} "
            f"vs expected={_failure_value(record.get('expected'))} | "
            f"attempts={attempts} | error={error_line} | "
            f"error_category={_error_category(error_line)}{reply_text}"
        )


def _should_record_summary(
    *,
    explicitly_requested: bool,
    dry_run: bool,
    limit: int | None,
    ids: Sequence[str] | None,
    complete: bool,
) -> bool:
    return not dry_run and limit is None and ids is None and complete


def _compare_results(results_directory: Path | None = None) -> None:
    if results_directory is None:
        results_directory = RESULTS_DIRECTORY
    files = sorted(results_directory.glob("*.json"))
    if not files:
        print(f"No saved benchmark results found in {results_directory}.")
        return

    latest_by_group: dict[
        tuple[str, str, bool, int],
        tuple[float, str, dict[str, object]],
    ] = {}
    unknown_files: list[str] = []
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in benchmark result {path}.") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError(f"Benchmark result has no results list: {path}")
        if (
            payload.get("run_kind") not in {"dry_run", "partial", "full"}
            or not isinstance(payload.get("provider_error_count"), int)
            or isinstance(payload.get("provider_error_count"), bool)
            or payload.get("provider_error_count") < 0
        ):
            unknown_files.append(path.name)
            continue
        cleaning_version = payload.get("cleaning_version")
        if (
            not isinstance(cleaning_version, int)
            or isinstance(cleaning_version, bool)
            or cleaning_version <= 0
        ):
            unknown_files.append(path.name)
            continue
        if (
            payload.get("run_kind") != "full"
            or payload.get("dry_run") is not False
            or payload.get("complete") is not True
        ):
            continue
        default_dataset = payload.get("dataset")
        default_variant = payload.get("variant", "clean")
        if not isinstance(default_dataset, str) or not isinstance(default_variant, str):
            raise ValueError(f"Invalid dataset or variant in benchmark result {path}.")
        clean_on = payload.get("clean_on", False)
        if not isinstance(clean_on, bool):
            unknown_files.append(path.name)
            continue

        grouped_records: dict[
            tuple[str, str, bool, int],
            list[dict[str, object]],
        ] = defaultdict(list)
        for record in payload["results"]:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid question record in benchmark result {path}.")
            dataset = record.get("dataset", default_dataset)
            variant = record.get("variant", default_variant)
            status = record.get("status")
            attempts = record.get("attempts", 0)
            if (
                not isinstance(dataset, str)
                or not isinstance(variant, str)
                or not isinstance(status, str)
                or not isinstance(attempts, int)
                or isinstance(attempts, bool)
                or attempts < 0
            ):
                raise ValueError(f"Invalid question record in benchmark result {path}.")
            grouped_records[(dataset, variant, clean_on, cleaning_version)].append(record)

        created_at = payload.get("created_at")
        try:
            timestamp = datetime.fromisoformat(str(created_at)).timestamp()
        except (TypeError, ValueError, OverflowError):
            timestamp = path.stat().st_mtime
        for key, records in grouped_records.items():
            provider_error_count = sum(
                record["status"] == "provider_error" for record in records
            )
            questions = len(records)
            correct = sum(record["status"] == "correct" for record in records)
            attempted = sum(int(record.get("attempts", 0)) > 0 for record in records)
            retried = sum(int(record.get("attempts", 0)) > 1 for record in records)
            stats = {
                "questions": questions,
                "correct": correct,
                "provider_error_count": provider_error_count,
                "attempted": attempted,
                "retried": retried,
            }
            candidate = (timestamp, path.name, stats)
            if key not in latest_by_group or candidate[:2] > latest_by_group[key][:2]:
                latest_by_group[key] = candidate

    if unknown_files:
        print(
            "Note: excluded results with unknown run metadata "
            "(missing or invalid run_kind/provider_error_count/clean_on/cleaning_version): "
            + ", ".join(unknown_files)
        )
    headings = (
        "Dataset",
        "Variant",
        "Cleaning",
        "Cleaning version",
        "Accuracy all",
        "Accuracy excluding provider_error",
        "Provider errors",
        "Attempts > 1",
        "Latest run",
    )
    rows = []
    for (dataset, variant, clean_on, cleaning_version), (_, filename, stats) in sorted(
        latest_by_group.items()
    ):
        questions = int(stats["questions"])
        provider_error_count = int(stats["provider_error_count"])
        attempted = int(stats["attempted"])
        retried = int(stats["retried"])
        correct = int(stats["correct"])
        accuracy_all = (
            f"{correct / questions * 100:.2f}%" if questions else "n/a"
        )
        accuracy_without_provider_errors = (
            f"{correct / (questions - provider_error_count) * 100:.2f}%"
            if questions > provider_error_count
            else "n/a"
        )
        retry_rate = f"{retried / attempted * 100:.2f}%" if attempted else "n/a"
        rows.append((
            dataset,
            variant,
            "on" if clean_on else "off",
            str(cleaning_version),
            accuracy_all,
            accuracy_without_provider_errors,
            str(provider_error_count),
            f"{retried}/{attempted} ({retry_rate})",
            filename,
        ))
    if not rows:
        print("No full real benchmark runs found.")
        return
    widths = [
        max([len(headings[index]), *(len(row[index]) for row in rows)])
        for index in range(len(headings))
    ]
    print(" | ".join(heading.ljust(widths[index]) for index, heading in enumerate(headings)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _retry_provider_errors(
    results_file: str,
    *,
    results_directory: Path | None = None,
) -> Path:
    if results_directory is None:
        results_directory = RESULTS_DIRECTORY
    source_path = _failure_results_path(results_file, results_directory)
    try:
        source_payload = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in benchmark result {source_path}.") from error
    if not isinstance(source_payload, dict) or not isinstance(
        source_payload.get("results"), list
    ):
        raise ValueError(f"Benchmark result has no results list: {source_path}")

    source_records = source_payload["results"]
    source_ids: set[str] = set()
    record_datasets: set[str] = set()
    for record in source_records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("id"), str)
            or not isinstance(record.get("status"), str)
        ):
            raise ValueError(f"Invalid question record in benchmark result {source_path}.")
        if record["id"] in source_ids:
            raise ValueError(f"Duplicate question id in benchmark result {source_path}.")
        source_ids.add(record["id"])
        record_dataset = record.get("dataset", source_payload.get("dataset"))
        if isinstance(record_dataset, str) and record_dataset in {"superstore", "hr"}:
            record_datasets.add(record_dataset)
        elif record_dataset != "all":
            raise ValueError(f"Invalid dataset in benchmark result {source_path}.")
    provider_errors = [
        record for record in source_records if record.get("status") == "provider_error"
    ]
    if not provider_errors:
        raise ValueError(f"No provider_error questions found in {source_path}.")

    model = source_payload.get("model")
    if not isinstance(model, str):
        raise ValueError(f"Benchmark result has no valid model: {source_path}")
    dataset = source_payload.get("dataset")
    if not isinstance(dataset, str) or dataset not in {"superstore", "hr", "all"}:
        if len(record_datasets) == 1:
            dataset = next(iter(record_datasets))
        elif record_datasets == {"superstore", "hr"}:
            dataset = "all"
        else:
            raise ValueError(f"Benchmark result has no valid dataset: {source_path}")
    variant = source_payload.get("variant", "clean")
    if not isinstance(variant, str):
        raise ValueError(f"Benchmark result has no valid variant: {source_path}")
    clean_on = source_payload.get("clean_on", False)
    if not isinstance(clean_on, bool):
        raise ValueError(f"Benchmark result has an invalid cleaning mode: {source_path}")
    if any(record.get("variant", variant) != variant for record in source_records):
        raise ValueError(f"Benchmark result contains multiple variants: {source_path}")
    retry_ids = [record.get("id") for record in provider_errors]
    if any(not isinstance(question_id, str) for question_id in retry_ids):
        raise ValueError(f"Invalid provider_error question id in {source_path}.")
    if len(retry_ids) != len(set(retry_ids)):
        raise ValueError(f"Duplicate provider_error question id in {source_path}.")

    with tempfile.TemporaryDirectory(prefix="auditlens-benchmark-retry-") as temp_name:
        temp_directory = Path(temp_name)
        try:
            retry_path = run_benchmark(
                dataset=dataset,
                variant=None if variant == "clean" else variant,
                ids=retry_ids,
                dry_run=False,
                model=model,
                clean=clean_on,
                label=f"retry of {source_path.name}",
                results_directory=temp_directory / "results",
                summary_file=temp_directory / "summary.md",
            )
        except BenchmarkRunAbort as error:
            retry_path = error.result_path
        try:
            retry_payload = json.loads(retry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read retried results from {retry_path}.") from error
        if not isinstance(retry_payload, dict) or not isinstance(
            retry_payload.get("results"), list
        ):
            raise ValueError(f"Retried benchmark result has no results list: {retry_path}")

    merged_by_id = {
        str(record["id"]): dict(record)
        for record in source_records
    }
    retried_ids: set[str] = set()
    for record in retry_payload["results"]:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Invalid retried question record in {retry_path}.")
        if record["id"] not in retry_ids or record["id"] in retried_ids:
            raise ValueError(f"Unexpected or duplicate question in retried results: {retry_path}")
        retried_ids.add(record["id"])
        merged_by_id[record["id"]] = record
    merged_records = [
        merged_by_id[str(record["id"])]
        for record in source_records
    ]
    merged_payload = dict(source_payload)
    merged_complete = (
        source_payload.get("complete") is True
        and len(merged_records) == len(source_records)
        and all(record.get("status") != "budget_stopped" for record in merged_records)
    )
    merged_payload.update({
        "created_at": datetime.now().astimezone().isoformat(),
        "cleaning_version": CLEANING_VERSION,
        "dry_run": False,
        "clean_on": clean_on,
        "complete": merged_complete,
        "run_kind": (
            "full"
            if source_payload.get("run_kind") == "full" and merged_complete
            else "partial"
        ),
        "provider_error_count": sum(
            record.get("status") == "provider_error" for record in merged_records
        ),
        "retry_of": str(source_path),
        "results": merged_records,
        "summary": _summarize(merged_records),
    })
    results_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    result_path = results_directory / f"{timestamp}.json"
    result_path.write_text(
        json.dumps(merged_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Merged retry saved to {result_path} (source: {source_path})")
    return result_path


def _run_benchmark_once(
    *,
    dataset: str = "all",
    variant: str | None = None,
    limit: int | None = None,
    ids: Sequence[str] | None = None,
    dry_run: bool = False,
    clean: bool = True,
    model: str | None = None,
    resume: Path | None = None,
    label: str | None = None,
    record: bool = False,
    results_directory: Path = RESULTS_DIRECTORY,
    summary_file: Path = SUMMARY_FILE,
    sleep: Callable[[float], None] = time.sleep,
    budget_multiplier: int = 1,
) -> Path:
    if dataset not in {"superstore", "hr", "all"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be greater than zero.")
    if ids is not None and (not ids or len(ids) != len(set(ids))):
        raise ValueError("--ids must contain unique question ids.")

    selected_variant = variant or "clean"
    selected_cases = _select_cases(_question_cases(dataset, variant), ids, limit)
    if not selected_cases:
        raise ValueError("No benchmark questions selected.")
    _print_variant_header(selected_variant)

    models = _load_models(DEFAULT_MODELS_FILE)
    selected_model = model or ("fake-small" if dry_run else _default_model(models))
    _preflight_model(selected_model, models, dry_run=dry_run)

    previous_records: dict[str, dict[str, object]] = {}
    if resume is not None:
        previous_records = _read_resume(
            resume,
            selected_model,
            dry_run,
            dataset=dataset,
            variant=selected_variant,
            clean=clean,
        )

    record_by_id: dict[str, dict[str, object]] = {}
    for case in selected_cases:
        previous = previous_records.get(case.question_id)
        if previous is None or previous["status"] not in SCORED_RESUME_STATUSES:
            continue
        resumed_record = dict(previous)
        resumed_record.setdefault("dataset", case.dataset)
        resumed_record.setdefault("variant", case.variant)
        record_by_id[case.question_id] = resumed_record
    if dry_run:
        max_spend = float("inf")
    else:
        try:
            max_spend = float(os.getenv("MAX_SPEND_USD", "5"))
        except ValueError as error:
            raise BenchmarkPreflightError(
                "Preflight failed: MAX_SPEND_USD must be a finite non-negative number."
            ) from error
        if not isfinite(max_spend) or max_spend < 0:
            raise BenchmarkPreflightError(
                "Preflight failed: MAX_SPEND_USD must be a finite non-negative number."
            )
        remaining_count = sum(
            case.question_id not in record_by_id for case in selected_cases
        )
        estimate = (
            _worst_case_cost(remaining_count, models[selected_model])
            * budget_multiplier
        )
        print(
            f"Real-run preflight: model={selected_model}, questions={remaining_count}, "
            f"repeats={budget_multiplier}, "
            f"worst-case estimate=${estimate:.8f}, MAX_SPEND_USD=${max_spend:.8f}. "
            "Estimate only; actual usage may differ."
        )
        if estimate > max_spend:
            raise BenchmarkPreflightError(
                f"Preflight refused to start: the worst-case estimate "
                f"(${estimate:.8f}) exceeds MAX_SPEND_USD (${max_spend:.8f}). "
                "Increase MAX_SPEND_USD to proceed."
            )
    budget_stopped = False
    authentication_aborted = False
    dataframes: dict[str, pd.DataFrame] = {}
    question_expected: dict[str, object] = {}

    with tempfile.TemporaryDirectory(prefix="auditlens-benchmark-") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        cache_dir = temp_dir / "cache"
        spend_file = temp_dir / "dry-run-spend.json" if dry_run else DEFAULT_SPEND_FILE

        agent: AnalystAgent | None = None
        recorder: CallRecorder | None = None

        for case in selected_cases:
            if case.question_id in record_by_id:
                continue
            expected = question_expected.get(case.question_id)
            if expected is None:
                expected = _expected_value(case, dataframes)
                question_expected[case.question_id] = expected

            if not dry_run and (budget_stopped or _read_spend(spend_file) >= max_spend):
                budget_stopped = True
                record_by_id[case.question_id] = _make_record(
                    case,
                    status="budget_stopped",
                    expected=expected,
                    got=None,
                    attempts=0,
                    latency_s=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    cost=0.0,
                    generated_code=None,
                    assumptions=[],
                )
                continue

            if agent is None or recorder is None:
                agent, recorder = _prepare_agent(
                    selected_model,
                    dry_run=dry_run,
                    cache_dir=cache_dir,
                    spend_file=spend_file,
                    models=models,
                    models_file=DEFAULT_MODELS_FILE,
                    sleep=sleep,
                )

            question_record = _run_case(case, agent, recorder, expected, clean)
            record_by_id[case.question_id] = question_record
            if question_record["status"] == "budget_stopped":
                budget_stopped = True
            if (
                question_record["status"] == "provider_error"
                and question_record["provider_error"] == "authentication"
            ):
                authentication_aborted = True
                break

        records = [
            record_by_id[case.question_id]
            for case in selected_cases
            if case.question_id in record_by_id
        ]
        summary = _summarize(records)
        run_kind = (
            "dry_run"
            if dry_run
            else (
                "partial"
                if limit is not None
                or ids is not None
                or len(records) != len(selected_cases)
                or budget_stopped
                or authentication_aborted
                else "full"
            )
        )
        result_payload = {
            "created_at": datetime.now().astimezone().isoformat(),
            "cleaning_version": CLEANING_VERSION,
            "dataset": dataset,
            "variant": selected_variant,
            "model": selected_model,
            "label": (
                (label or ("dry-run" if dry_run else "unlabeled"))
                .replace("\r", " ")
                .replace("\n", " ")
                .strip()
                or ("dry-run" if dry_run else "unlabeled")
            ),
            "dry_run": dry_run,
            "clean_on": clean,
            "run_kind": run_kind,
            "provider_error_count": sum(
                record["status"] == "provider_error" for record in records
            ),
            "complete": (
                len(records) == len(selected_cases)
                and not budget_stopped
                and not authentication_aborted
            ),
            "results": records,
            "summary": summary,
        }
        results_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
        result_path = results_directory / f"{timestamp}.json"
        result_path.write_text(
            json.dumps(result_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    _print_summary(summary, selected_variant)
    should_record = _should_record_summary(
        explicitly_requested=record,
        dry_run=dry_run,
        limit=limit,
        ids=ids,
        complete=result_payload["complete"] is True,
    )
    if should_record:
        date_text = datetime.now().strftime("%d-%m-%Y")
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        with summary_file.open("a", encoding="utf-8") as destination:
            destination.write(_summary_markdown(
                summary,
                date_text=date_text,
                model=selected_model,
                label=str(result_payload["label"]),
                variant=selected_variant,
            ))
            destination.write("\n")
    if authentication_aborted:
        raise BenchmarkRunAbort(
            f"Benchmark aborted: provider authentication failed. Partial results saved to "
            f"{result_path}. Check GEMINI_API_KEY.",
            result_path,
        )
    return result_path


def _print_repeat_summary(result_paths: Sequence[Path]) -> None:
    passes_by_question: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    accuracies: list[float] = []
    for path in result_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read repeated benchmark result {path}.") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError(f"Repeated benchmark result has no results list: {path}")
        summary = payload.get("summary")
        accuracy = summary.get("accuracy") if isinstance(summary, dict) else None
        if isinstance(accuracy, (int, float)) and not isinstance(accuracy, bool):
            accuracies.append(float(accuracy))
        for record in payload["results"]:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise ValueError(f"Invalid question record in repeated result {path}.")
            counts = passes_by_question[record["id"]]
            counts[1] += 1
            counts[0] += record.get("status") == "correct"

    print(f"Repeat summary ({len(result_paths)} runs):")
    for question_id, (passed, _) in sorted(passes_by_question.items()):
        print(f"  {question_id}: {passed}/{len(result_paths)} passes")
    if accuracies:
        print(
            "Overall accuracy across runs: "
            f"mean={sum(accuracies) / len(accuracies):.2%}, "
            f"min={min(accuracies):.2%}, max={max(accuracies):.2%}"
        )
    else:
        print("Overall accuracy across runs: n/a")


def run_benchmark(
    *,
    dataset: str = "all",
    variant: str | None = None,
    limit: int | None = None,
    ids: Sequence[str] | None = None,
    dry_run: bool = False,
    clean: bool = True,
    model: str | None = None,
    resume: Path | None = None,
    label: str | None = None,
    record: bool = False,
    results_directory: Path = RESULTS_DIRECTORY,
    summary_file: Path = SUMMARY_FILE,
    sleep: Callable[[float], None] = time.sleep,
    repeat: int = 1,
) -> Path:
    if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat <= 0:
        raise ValueError("--repeat must be a positive integer.")
    if repeat > 1 and resume is not None:
        raise ValueError("--repeat cannot be combined with --resume.")

    result_paths = [
        _run_benchmark_once(
            dataset=dataset,
            variant=variant,
            limit=limit,
            ids=ids,
            dry_run=dry_run,
            clean=clean,
            model=model,
            resume=resume,
            label=label,
            record=record,
            results_directory=results_directory,
            summary_file=summary_file,
            sleep=sleep,
            budget_multiplier=repeat,
        )
        for _ in range(repeat)
    ]
    if repeat > 1:
        _print_repeat_summary(result_paths)
    return result_paths[-1]


def _parse_limit(value: str) -> int:
    try:
        limit = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--limit must be a positive integer.") from error
    if limit <= 0:
        raise argparse.ArgumentTypeError("--limit must be a positive integer.")
    return limit


def _parse_ids(value: str) -> list[str]:
    ids = [question_id.strip() for question_id in value.split(",")]
    if not ids or any(not question_id for question_id in ids):
        raise argparse.ArgumentTypeError("--ids must be comma-separated question ids.")
    if len(ids) != len(set(ids)):
        raise argparse.ArgumentTypeError("--ids must not contain duplicates.")
    return ids


def _parse_repeat(value: str) -> int:
    try:
        repeat = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--repeat must be a positive integer.") from error
    if repeat <= 0:
        raise argparse.ArgumentTypeError("--repeat must be a positive integer.")
    return repeat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("superstore", "hr", "all"),
        default="all",
    )
    parser.add_argument("--variant")
    report_options = parser.add_mutually_exclusive_group()
    report_options.add_argument("--compare", action="store_true")
    report_options.add_argument("--failures", metavar="RESULTS_FILE_OR_LATEST")
    report_options.add_argument(
        "--retry-provider-errors",
        metavar="RESULTS_FILE",
    )
    parser.add_argument("--limit", type=_parse_limit)
    parser.add_argument(
        "--repeat",
        type=_parse_repeat,
        default=1,
        help="Run the selected questions N times, saving one results file per run.",
    )
    parser.add_argument("--ids", type=_parse_ids)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable deterministic cleaning before profiling and analysis.",
    )
    parser.add_argument("--model")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--record", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.retry_provider_errors:
        try:
            _retry_provider_errors(args.retry_provider_errors)
        except (ValueError, FileNotFoundError, OSError, SpendLimitError) as error:
            print(f"Provider-error retry failed: {error}", file=sys.stderr)
            return 1
        except BenchmarkPreflightError as error:
            print(str(error), file=sys.stderr)
            return 2
        except BenchmarkRunAbort as error:
            print(str(error), file=sys.stderr)
            return 3
        return 0
    if args.failures:
        try:
            _print_failures(args.failures)
        except (ValueError, FileNotFoundError, OSError) as error:
            print(f"Failure report failed: {error}", file=sys.stderr)
            return 1
        return 0
    if args.compare:
        try:
            _compare_results()
        except (ValueError, FileNotFoundError) as error:
            print(f"Benchmark comparison failed: {error}", file=sys.stderr)
            return 1
        return 0
    try:
        run_benchmark(
            dataset=args.dataset,
            variant=args.variant,
            limit=args.limit,
            ids=args.ids,
            dry_run=args.dry_run,
            clean=not args.no_clean,
            model=args.model,
            resume=args.resume,
            label=args.label,
            record=args.record,
            repeat=args.repeat,
        )
    except BenchmarkPreflightError as error:
        print(str(error), file=sys.stderr)
        return 2
    except BenchmarkRunAbort as error:
        print(str(error), file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError, SpendLimitError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
