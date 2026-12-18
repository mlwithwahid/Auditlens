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
QUESTION_FILES = {
    "superstore": REPOSITORY_ROOT / "eval" / "questions.yaml",
    "hr": REPOSITORY_ROOT / "eval" / "questions_hr.yaml",
}
COST_ESTIMATE_LIMITS = {
    "input_tokens_per_call": 15_000,
    "output_tokens_per_call": 4_000,
    "attempts_per_question": 3,
}
SCORED_RESUME_STATUSES = {
    "correct",
    "wrong_answer",
    "wrong_number",
    "wrongly_refused",
    "invalid_output",
    "sandbox_error",
}


class BenchmarkPreflightError(RuntimeError):
    """Raised when a run cannot safely start."""


class ProviderCallError(RuntimeError):
    def __init__(self, error_label: str) -> None:
        super().__init__(error_label)
        self.error_label = error_label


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
            raise ProviderCallError(label) from error
        except Exception as error:
            raise ProviderCallError(type(error).__name__) from error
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


def _question_cases(dataset: str) -> list[QuestionCase]:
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
                question=question,
                raw_file=REPOSITORY_ROOT / raw_file,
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
) -> dict[str, object]:
    return {
        "id": case.question_id,
        "category": case.question["category"],
        "status": status,
        "got": got,
        "expected": expected,
        "attempts": attempts,
        "latency": round(latency_s, 3),
        "tokens": {"input": input_tokens, "output": output_tokens},
        "cost": round(cost, 10),
        "generated_code": generated_code,
        "assumptions": list(assumptions),
        "extra_figures": extra_figures,
        "provider_error": provider_error,
    }


def _run_case(
    case: QuestionCase,
    agent: AnalystAgent,
    recorder: CallRecorder,
    expected: object,
) -> dict[str, object]:
    if not case.raw_file.is_file():
        raise FileNotFoundError(f"Benchmark dataset file not found: {case.raw_file}")
    recorder.reset_question()
    started = time.perf_counter()
    response: AnalystResult | RefusalResponse | ClarifyingQuestionResponse | None = None
    forced_status: ScoreStatus | None = None
    provider_error: str | None = None
    try:
        response = agent.run(case.raw_file, str(case.question["question"]))
    except SpendLimitError:
        forced_status = "budget_stopped"
    except ProviderAuthenticationError:
        forced_status = "provider_error"
        provider_error = "authentication"
    except ProviderCallError as error:
        forced_status = "provider_error"
        provider_error = error.error_label
    except AnalystExecutionError as error:
        forced_status = "sandbox_error" if _is_sandbox_failure(error) else "invalid_output"
    except FileNotFoundError as error:
        if error.filename == "docker":
            forced_status = "sandbox_error"
        else:
            raise
    except (subprocess.SubprocessError, TimeoutError):
        forced_status = "sandbox_error"
    except OSError as error:
        if _is_sandbox_failure(error):
            forced_status = "sandbox_error"
        else:
            raise
    except RuntimeError as error:
        if _is_sandbox_failure(error):
            forced_status = "sandbox_error"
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
    )


def _read_resume(path: Path, model: str, dry_run: bool) -> dict[str, dict[str, object]]:
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Resume file has no results list: {path}")
    if payload.get("model") != model:
        raise ValueError("Resume file model does not match the selected model.")
    if payload.get("dry_run") is not dry_run:
        raise ValueError("Resume file dry-run mode does not match the selected mode.")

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
        if record["id"] in records:
            raise ValueError(f"Duplicate question record in resume file: {path}")
        records[record["id"]] = record
    return records


def _read_spend(path: Path) -> float:
    if not path.exists():
        return 0.0
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload.get("total_usd", 0.0))


def _summarize(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    evaluated = [
        record
        for record in records
        if record["status"] not in {"budget_stopped", "provider_error"}
    ]
    attempted = [record for record in records if record["status"] != "budget_stopped"]
    total = len(evaluated)
    correct = sum(record["status"] == "correct" for record in evaluated)
    category_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in evaluated:
        category = str(record["category"])
        category_counts[category][0] += 1
        category_counts[category][1] += record["status"] == "correct"

    def rate(status: str) -> float | None:
        if not total:
            return None
        return sum(record["status"] == status for record in evaluated) / total

    latency_values = [float(record["latency"]) for record in attempted]
    summary: dict[str, object] = {
        "accuracy": correct / total if total else None,
        "accuracy_by_category": {
            category: {"correct": values[1], "total": values[0],
                       "accuracy": values[1] / values[0]}
            for category, values in sorted(category_counts.items())
        },
        "wrongly_refused_rate": rate("wrongly_refused"),
        "invalid_output_rate": rate("invalid_output"),
        "sandbox_error_rate": rate("sandbox_error"),
        "provider_error_rate": (
            sum(record["status"] == "provider_error" for record in records) / len(records)
            if records else None
        ),
        "total_cost": round(sum(float(record["cost"]) for record in records), 10),
        "average_latency": (
            sum(latency_values) / len(attempted) if attempted else None
        ),
        "failed_question_ids": [
            str(record["id"]) for record in records if record["status"] != "correct"
        ],
        "scored_questions": total,
        "correct_questions": correct,
    }
    return summary


def _format_rate(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def _print_summary(summary: Mapping[str, object]) -> None:
    print("Benchmark summary")
    print(f"Accuracy overall: {_format_rate(summary['accuracy'])}")
    print("Accuracy by category:")
    category_summary = summary["accuracy_by_category"]
    if isinstance(category_summary, dict):
        for category, values in category_summary.items():
            print(f"  {category}: {_format_rate(values['accuracy'])}")
    print(f"Wrongly refused rate: {_format_rate(summary['wrongly_refused_rate'])}")
    print(f"Invalid-output rate: {_format_rate(summary['invalid_output_rate'])}")
    print(f"Sandbox-error rate: {_format_rate(summary['sandbox_error_rate'])}")
    print(f"Provider-error rate: {_format_rate(summary['provider_error_rate'])}")
    print(f"Total cost: ${float(summary['total_cost']):.8f}")
    average_latency = summary["average_latency"]
    print(
        "Average latency: "
        + ("n/a" if average_latency is None else f"{float(average_latency):.3f}s")
    )
    failed_ids = summary["failed_question_ids"]
    print(f"Failed question ids: {', '.join(failed_ids) if failed_ids else 'none'}")


def _summary_markdown(
    summary: Mapping[str, object],
    *,
    date_text: str,
    model: str,
    label: str,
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
    average_text = "n/a" if average_latency is None else f"{float(average_latency):.3f}s"
    return (
        f"## {date_text} - Benchmark summary\n"
        f"- Model: {model}; label: {label}\n"
        f"- Accuracy: {_format_rate(summary['accuracy'])} "
        f"({summary['correct_questions']}/{summary['scored_questions']}); "
        f"by category: {category_text}\n"
        f"- Wrongly refused: {_format_rate(summary['wrongly_refused_rate'])}; "
        f"invalid output: {_format_rate(summary['invalid_output_rate'])}; "
        f"sandbox error: {_format_rate(summary['sandbox_error_rate'])}; "
        f"provider error: {_format_rate(summary['provider_error_rate'])}\n"
        f"- Total cost: ${float(summary['total_cost']):.8f}; "
        f"average latency: {average_text}; failed ids: {failed_text}\n"
    )


def _should_record_summary(
    *,
    explicitly_requested: bool,
    dry_run: bool,
    limit: int | None,
    ids: Sequence[str] | None,
    complete: bool,
) -> bool:
    return explicitly_requested or (
        not dry_run and limit is None and ids is None and complete
    )


def run_benchmark(
    *,
    dataset: str = "all",
    limit: int | None = None,
    ids: Sequence[str] | None = None,
    dry_run: bool = False,
    model: str | None = None,
    resume: Path | None = None,
    label: str | None = None,
    record: bool = False,
    results_directory: Path = RESULTS_DIRECTORY,
    summary_file: Path = SUMMARY_FILE,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    if dataset not in {"superstore", "hr", "all"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be greater than zero.")
    if ids is not None and (not ids or len(ids) != len(set(ids))):
        raise ValueError("--ids must contain unique question ids.")

    models = _load_models(DEFAULT_MODELS_FILE)
    selected_model = model or ("fake-small" if dry_run else _default_model(models))
    _preflight_model(selected_model, models, dry_run=dry_run)

    selected_cases = _select_cases(_question_cases(dataset), ids, limit)
    if not selected_cases:
        raise ValueError("No benchmark questions selected.")

    previous_records: dict[str, dict[str, object]] = {}
    if resume is not None:
        previous_records = _read_resume(resume, selected_model, dry_run)

    record_by_id = {
        case.question_id: previous_records[case.question_id]
        for case in selected_cases
        if case.question_id in previous_records
        and previous_records[case.question_id]["status"] in SCORED_RESUME_STATUSES
    }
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
        estimate = _worst_case_cost(remaining_count, models[selected_model])
        print(
            f"Real-run preflight: model={selected_model}, questions={remaining_count}, "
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

            question_record = _run_case(case, agent, recorder, expected)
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
        result_payload = {
            "created_at": datetime.now().astimezone().isoformat(),
            "dataset": dataset,
            "model": selected_model,
            "label": (
                (label or ("dry-run" if dry_run else "unlabeled"))
                .replace("\r", " ")
                .replace("\n", " ")
                .strip()
                or ("dry-run" if dry_run else "unlabeled")
            ),
            "dry_run": dry_run,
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

    _print_summary(summary)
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
            ))
            destination.write("\n")
    if authentication_aborted:
        raise BenchmarkRunAbort(
            f"Benchmark aborted: provider authentication failed. Partial results saved to "
            f"{result_path}. Check GEMINI_API_KEY.",
            result_path,
        )
    return result_path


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("superstore", "hr", "all"),
        default="all",
    )
    parser.add_argument("--limit", type=_parse_limit)
    parser.add_argument("--ids", type=_parse_ids)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--record", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_benchmark(
            dataset=args.dataset,
            limit=args.limit,
            ids=args.ids,
            dry_run=args.dry_run,
            model=args.model,
            resume=args.resume,
            label=args.label,
            record=args.record,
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
