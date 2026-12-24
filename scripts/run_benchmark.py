"""Run the analyst against the versioned benchmark questions."""

import argparse
import hashlib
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
from math import isfinite, sqrt
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import yaml
from google.genai.errors import APIError

from core.agents import (
    AnalystAgent,
    AnalystExecutionError,
    AnalystResult,
    ClarifyingQuestionResponse,
    Figure,
    RefusalResponse,
)
from core.agents.analyst import DEFAULT_PROMPT_FILE as DEFAULT_ANALYST_PROMPT_FILE
from core.baselines import (
    MAX_INPUT_TOKEN_ESTIMATE,
    MAX_SAMPLE_ROWS,
    BaselineOutputError,
    SingleShotAgent,
    SingleShotRun,
)
from core.baselines.single_shot import DEFAULT_PROMPT_FILE as DEFAULT_SINGLE_SHOT_PROMPT_FILE
from core.cleaning import CLEANING_VERSION as VERIFIER_CLEANING_VERSION
from core.eval_scoring import ScoreOutcome, ScoreStatus, score_response
from core.ingest import mask_structured_text, mask_text
from core.llm.client import (
    DEFAULT_MODELS_FILE,
    DEFAULT_SPEND_FILE,
    SpendLimitError,
    calculate_cost,
    load_api_key,
)
from core.llm.fake import FakeProvider
from core.llm.gemini import (
    GeminiProvider,
    MissingAPIKeyError,
)
from core.llm.types import Completion, Provider
from core.verify import DEFAULT_PROMPT_FILE as DEFAULT_VERIFIER_PROMPT_FILE
from core.verify import (
    VerificationRun,
    is_transient_verifier_error,
    ledger_from_cached_outcome,
    verifier_fingerprints,
    verify_detailed,
)
from eval.ground_truth import (
    GROUND_TRUTH,
    GROUND_TRUTH_HR,
    load_hr,
    load_superstore,
)
from scripts.benchmark_verification import (
    VERIFICATION_CACHE_DIRECTORY,
    _mask_json_text,
    cache_key_metadata,
    cache_path,
    find_verifier_cache,
    ledger_from_cache,
    mutate_figure,
    mutation_report,
    question_status,
    read_verifier_cache,
    verification_metrics,
    write_json_unique,
    write_verifier_cache,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIRECTORY = REPOSITORY_ROOT / "data" / "results"
SUMMARY_FILE = REPOSITORY_ROOT / "docs" / "results.md"
VERIFICATION_RESULTS_SCHEMA_VERSION = 2
VERIFICATION_COST_LIMITS = {
    "input_tokens_per_call": 15_000,
    "output_tokens_per_call": 4_000,
    "attempts_per_question": 3,
}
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
CLEANING_VERSION = 3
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
    provider_needed: bool = True,
) -> Mapping[str, object]:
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
    if (
        provider_needed
        and not dry_run
        and provider == "gemini"
        and not load_api_key("gemini")
    ):
        raise BenchmarkPreflightError(
            "Preflight failed: GEMINI_API_KEY was not found in the process environment "
            "or dotenv configuration."
        )
    return model_config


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
        prompt_file=DEFAULT_ANALYST_PROMPT_FILE,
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


def _prepare_single_shot_agent(
    model: str,
    *,
    dry_run: bool,
    cache_dir: Path,
    spend_file: Path,
    models: Mapping[str, Mapping[str, object]],
    models_file: Path,
    sleep: Callable[[float], None],
) -> tuple[SingleShotAgent, CallRecorder]:
    provider_name = models[model].get("provider")
    provider: Provider | None = DryRunProvider() if dry_run else None
    agent = SingleShotAgent(
        provider=provider,
        prompt_file=DEFAULT_SINGLE_SHOT_PROMPT_FILE,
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


def _relative_dataset_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(REPOSITORY_ROOT.resolve())
    except ValueError:
        return f"test-fixtures/{path.name}"
    return relative.as_posix()


def _safe_repository_reference(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mask_record_text(value: Any) -> Any:
    return mask_structured_text(value)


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
    figures: Sequence[Figure] = (),
    mode: str = "analyst",
    rows_included: int | None = None,
    total_rows: int | None = None,
    sample_truncated: bool | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "results_schema_version": VERIFICATION_RESULTS_SCHEMA_VERSION,
        "id": case.question_id,
        "dataset": case.dataset,
        "variant": case.variant,
        "mode": mode,
        "dataset_path": _relative_dataset_path(case.raw_file),
        "dataset_sha256": _sha256_file(case.raw_file),
        "question_text": str(case.question["question"]),
        "figures": [
            {"label": figure.label, "value": figure.value, "unit": figure.unit}
            for figure in figures
        ],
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
        "rows_included": rows_included,
        "total_rows": total_rows,
        "sample_truncated": sample_truncated,
    }
    return _mask_record_text(record)


def _last_attempt_error(error: AnalystExecutionError) -> str:
    message = str(error)
    marker = "Last error: "
    if marker in message:
        message = message.rsplit(marker, 1)[-1]
    return message.splitlines()[0][:200]


def _run_case(
    case: QuestionCase,
    agent: AnalystAgent | SingleShotAgent,
    recorder: CallRecorder,
    expected: object,
    clean: bool = True,
    mode: str = "analyst",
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
    rows_included: int | None = None
    total_rows: int | None = None
    sample_truncated: bool | None = None
    try:
        if mode == "single_shot":
            execution: SingleShotRun = agent.run(
                case.raw_file,
                str(case.question["question"]),
            )
            response = execution.response
            rows_included = execution.rows_included
            total_rows = execution.total_rows
            sample_truncated = execution.sample_truncated
        else:
            response = agent.run(
                case.raw_file,
                str(case.question["question"]),
                clean=clean,
            )
    except BaselineOutputError as error:
        forced_status = "invalid_output"
        final_error = str(error).splitlines()[0][:200]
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
    if mode == "single_shot":
        sample = getattr(agent, "last_sample", None)
        if isinstance(sample, tuple) and len(sample) == 3:
            rows_included, total_rows, sample_truncated = sample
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
        generated_code = response.code if mode == "analyst" else ""
        assumptions = response.assumptions
    else:
        generated_code = "" if mode == "single_shot" else recorder.generated_code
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
        figures=response.figures if isinstance(response, AnalystResult) else (),
        mode=mode,
        rows_included=rows_included,
        total_rows=total_rows,
        sample_truncated=sample_truncated,
    )


def _read_resume(
    path: Path,
    model: str,
    dry_run: bool,
    *,
    dataset: str,
    variant: str,
    clean: bool,
    mode: str = "analyst",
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
    if payload.get("mode", "analyst") != mode:
        raise ValueError("Resume file analysis mode does not match the selected mode.")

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
    mode: str = "analyst",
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
        f"## {date_text} - Benchmark summary (variant: {variant}, mode: {mode})\n"
        f"- Model: {model}; variant: {variant}; label: {label}; mode: {mode}\n"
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
        paths = [
            path
            for path in results_directory.glob("*.json")
            if not path.name.endswith((".verification.json", ".mutation.json"))
        ]
        if not paths:
            raise FileNotFoundError(f"No saved benchmark results found in {results_directory}.")
        return max(paths, key=lambda path: (path.stat().st_mtime_ns, path.name))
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
    files = sorted(
        path
        for path in results_directory.glob("*.json")
        if not path.name.endswith((".verification.json", ".mutation.json"))
    )
    if not files:
        print(f"No saved benchmark results found in {results_directory}.")
        return

    latest_by_group: dict[
        tuple[str, str, str, bool, int],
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
        default_mode = payload.get("mode", "analyst")
        if (
            not isinstance(default_dataset, str)
            or not isinstance(default_variant, str)
            or not isinstance(default_mode, str)
            or default_mode not in {"analyst", "single_shot"}
        ):
            raise ValueError(
                f"Invalid dataset, variant, or mode in benchmark result {path}."
            )
        clean_on = payload.get("clean_on", False)
        if not isinstance(clean_on, bool):
            unknown_files.append(path.name)
            continue

        grouped_records: dict[
            tuple[str, str, str, bool, int],
            list[dict[str, object]],
        ] = defaultdict(list)
        for record in payload["results"]:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid question record in benchmark result {path}.")
            dataset = record.get("dataset", default_dataset)
            variant = record.get("variant", default_variant)
            mode = record.get("mode", default_mode)
            status = record.get("status")
            attempts = record.get("attempts", 0)
            if (
                not isinstance(dataset, str)
                or not isinstance(variant, str)
                or not isinstance(mode, str)
                or mode not in {"analyst", "single_shot"}
                or not isinstance(status, str)
                or not isinstance(attempts, int)
                or isinstance(attempts, bool)
                or attempts < 0
            ):
                raise ValueError(f"Invalid question record in benchmark result {path}.")
            grouped_records[(mode, dataset, variant, clean_on, cleaning_version)].append(
                record
            )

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
        "Mode",
    )
    rows = []
    for (mode, dataset, variant, clean_on, cleaning_version), (_, filename, stats) in sorted(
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
            mode,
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
    mode = source_payload.get("mode", "analyst")
    if not isinstance(mode, str) or mode not in {"analyst", "single_shot"}:
        raise ValueError(f"Benchmark result has an invalid analysis mode: {source_path}")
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
                mode=mode,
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
        "results_schema_version": VERIFICATION_RESULTS_SCHEMA_VERSION,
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
        "retry_of": _safe_repository_reference(source_path),
        "results": merged_records,
        "summary": _summarize(merged_records),
    })
    results_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    result_path = write_json_unique(
        results_directory,
        timestamp,
        ".json",
        merged_payload,
        mask_text=False,
    )
    print(f"Merged retry saved to {result_path} (source: {source_path})")
    return result_path


def _verification_claim_id(question_id: str, index: int, label: str) -> str:
    seed = f"{question_id}\0{index}\0{label}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _retry_not_run(
    verification_file: str,
    *,
    results_directory: Path | None = None,
    debug_payload: bool = False,
) -> Path:
    directory = results_directory or RESULTS_DIRECTORY
    source_path = Path(verification_file)
    if not source_path.is_file() and not source_path.is_absolute():
        source_path = directory / source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"Verification file not found: {source_path}")
    try:
        source_payload = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in verification file {source_path}.") from error
    if not isinstance(source_payload, dict) or not isinstance(
        source_payload.get("results"), list
    ):
        raise ValueError(f"Verification file has no results list: {source_path}")

    source_results_file = source_payload.get("source_results_file")
    if not isinstance(source_results_file, str):
        raise ValueError(f"Verification file has no source results reference: {source_path}")
    benchmark_path, benchmark_payload, benchmark_records = _read_benchmark_results(
        source_results_file,
        source_path.parent,
    )
    benchmark_by_id = {str(record["id"]): record for record in benchmark_records}

    retry_indices: dict[str, list[int]] = {}
    retry_claim_ids: list[str] = []
    for verification in source_payload["results"]:
        if not isinstance(verification, dict) or not isinstance(
            verification.get("id"), str
        ):
            raise ValueError(f"Invalid verification result in {source_path}.")
        question_id = verification["id"]
        ledger = verification.get("ledger")
        benchmark = benchmark_by_id.get(question_id)
        if not isinstance(ledger, list) or not isinstance(benchmark, dict):
            raise ValueError(f"Missing ledger or source result for {question_id}.")
        figures = benchmark.get("figures")
        if not isinstance(figures, list) or len(figures) != len(ledger):
            raise ValueError(f"Claim ledger does not align with source figures for {question_id}.")
        for index, entry in enumerate(ledger):
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid claim ledger entry for {question_id}.")
            if entry.get("status") != "NOT_RUN":
                continue
            label = figures[index].get("label") if isinstance(figures[index], dict) else None
            claim_id = entry.get("claim_id")
            if (
                not isinstance(label, str)
                or not isinstance(claim_id, str)
                or claim_id != _verification_claim_id(question_id, index, label)
            ):
                raise ValueError(f"Claim id does not match source figures for {question_id}.")
            retry_indices.setdefault(question_id, []).append(index)
            retry_claim_ids.append(claim_id)
    if not retry_claim_ids:
        raise ValueError(f"No NOT_RUN claims found in {source_path}.")

    temporary_records = []
    for question_id, indices in retry_indices.items():
        record = dict(benchmark_by_id[question_id])
        figures = record["figures"]
        record["figures"] = [figures[index] for index in indices]
        temporary_records.append(record)
    temporary_payload = dict(benchmark_payload)
    temporary_payload["results"] = temporary_records

    with tempfile.TemporaryDirectory(prefix="auditlens-not-run-retry-") as temp_name:
        temp_directory = Path(temp_name)
        temp_results = temp_directory / "results"
        temp_results.mkdir()
        temporary_source = temp_results / benchmark_path.name
        temporary_source.write_text(
            json.dumps(temporary_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        retry_path = _verify_results(
            str(temporary_source),
            results_directory=temp_results,
            cache_directory=temp_directory / "cache",
            summary_file=temp_directory / "summary.md",
            debug_payload=debug_payload,
        )
        try:
            retry_payload = json.loads(retry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read retried verification from {retry_path}.") from error
        if not isinstance(retry_payload, dict) or not isinstance(
            retry_payload.get("results"), list
        ):
            raise ValueError(f"Retried verification has no results list: {retry_path}")
        retry_by_id = {
            str(result["id"]): result
            for result in retry_payload["results"]
            if isinstance(result, dict) and isinstance(result.get("id"), str)
        }

    merged_results = []
    for verification in source_payload["results"]:
        if not isinstance(verification, dict):
            raise ValueError(f"Invalid verification result in {source_path}.")
        question_id = verification.get("id")
        if not isinstance(question_id, str):
            raise ValueError(f"Invalid question id in {source_path}.")
        merged = dict(verification)
        if question_id in retry_indices:
            retried = retry_by_id.get(question_id)
            original_ledger = verification.get("ledger")
            retried_ledger = retried.get("ledger") if isinstance(retried, dict) else None
            indices = retry_indices[question_id]
            if (
                not isinstance(original_ledger, list)
                or not isinstance(retried_ledger, list)
                or len(retried_ledger) != len(indices)
            ):
                raise ValueError(f"Retried claim ledger is incomplete for {question_id}.")
            merged_ledger = list(original_ledger)
            for index, new_entry in zip(indices, retried_ledger, strict=True):
                if not isinstance(new_entry, dict):
                    raise ValueError(f"Invalid retried claim for {question_id}.")
                merged_ledger[index] = {
                    **new_entry,
                    "claim_id": original_ledger[index]["claim_id"],
                }
            merged["ledger"] = merged_ledger
            merged["question_verification_status"] = question_status(merged_ledger)
            old_cached = verification.get("cached_claim_ids")
            old_cached_ids = (
                {value for value in old_cached if isinstance(value, str)}
                if isinstance(old_cached, list)
                else (
                    {
                        entry["claim_id"]
                        for entry in original_ledger
                        if isinstance(entry, dict)
                        and isinstance(entry.get("claim_id"), str)
                    }
                    if verification.get("cache_hit") is True
                    else set()
                )
            )
            retry_ids = {
                original_ledger[index]["claim_id"]
                for index in indices
                if isinstance(original_ledger[index], dict)
            }
            cached_ids = sorted(old_cached_ids - retry_ids)
            merged["cached_claim_ids"] = cached_ids
            merged["cache_hit"] = len(cached_ids) == len(merged_ledger)
            merged["added_cost_usd"] = float(
                verification.get("added_cost_usd", 0.0)
            ) + float(retried.get("added_cost_usd", 0.0))
            merged["added_latency_s"] = float(
                verification.get("added_latency_s", 0.0)
            ) + float(retried.get("added_latency_s", 0.0))
            merged["multirow"] = bool(
                verification.get("multirow") or retried.get("multirow")
            )
        merged_results.append(merged)

    merged_payload = dict(source_payload)
    merged_payload.update({
        "created_at": datetime.now().astimezone().isoformat(),
        "retry_of": _safe_repository_reference(source_path),
        "retry_claim_ids": retry_claim_ids,
        "results": merged_results,
        "metrics": verification_metrics(merged_results),
    })
    result_path = write_json_unique(
        source_path.parent,
        f"{source_path.stem}.retry-not-run",
        ".json",
        merged_payload,
    )
    print(f"Merged NOT_RUN retry saved to {result_path} (source: {source_path})")
    return result_path


def _run_benchmark_once(
    *,
    dataset: str = "all",
    variant: str | None = None,
    mode: str = "analyst",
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
    if not isinstance(mode, str) or mode not in {"analyst", "single_shot"}:
        raise ValueError(f"Unsupported analysis mode: {mode}")
    if mode == "single_shot" and not clean:
        raise ValueError("single_shot mode always uses cleaning; remove --no-clean.")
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
            mode=mode,
        )

    record_by_id: dict[str, dict[str, object]] = {}
    for case in selected_cases:
        previous = previous_records.get(case.question_id)
        if previous is None or previous["status"] not in SCORED_RESUME_STATUSES:
            continue
        resumed_record = dict(previous)
        resumed_record.setdefault("dataset", case.dataset)
        resumed_record.setdefault("variant", case.variant)
        resumed_record.setdefault("mode", mode)
        resumed_record.setdefault("rows_included", None)
        resumed_record.setdefault("total_rows", None)
        resumed_record.setdefault("sample_truncated", None)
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

        agent: AnalystAgent | SingleShotAgent | None = None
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
                    mode=mode,
                )
                continue

            if agent is None or recorder is None:
                prepare = (
                    _prepare_single_shot_agent
                    if mode == "single_shot"
                    else _prepare_agent
                )
                agent, recorder = prepare(
                    selected_model,
                    dry_run=dry_run,
                    cache_dir=cache_dir,
                    spend_file=spend_file,
                    models=models,
                    models_file=DEFAULT_MODELS_FILE,
                    sleep=sleep,
                )

            question_record = _run_case(
                case,
                agent,
                recorder,
                expected,
                clean,
                mode=mode,
            )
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
            "results_schema_version": VERIFICATION_RESULTS_SCHEMA_VERSION,
            "cleaning_version": CLEANING_VERSION,
            "dataset": dataset,
            "variant": selected_variant,
            "mode": mode,
            "model": selected_model,
            "label": mask_text(
                (label or ("dry-run" if dry_run else "unlabeled"))
                .replace("\r", " ")
                .replace("\n", " ")
                .strip()
                or ("dry-run" if dry_run else "unlabeled")
            ),
            "dry_run": dry_run,
            "clean_on": clean,
            "sample_max_rows": MAX_SAMPLE_ROWS if mode == "single_shot" else None,
            "sample_token_budget_estimate": (
                MAX_INPUT_TOKEN_ESTIMATE if mode == "single_shot" else None
            ),
            "rows_included": (
                {str(record["id"]): record.get("rows_included") for record in records}
                if mode == "single_shot"
                else None
            ),
            "total_rows": (
                {str(record["id"]): record.get("total_rows") for record in records}
                if mode == "single_shot"
                else None
            ),
            "sample_truncated": (
                {str(record["id"]): record.get("sample_truncated") for record in records}
                if mode == "single_shot"
                else None
            ),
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
        result_path = write_json_unique(
            results_directory,
            timestamp,
            ".json",
            result_payload,
            mask_text=False,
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
                mode=mode,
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
    mode: str = "analyst",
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
            mode=mode,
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


def _benchmark_results_path(
    results_file: str,
    results_directory: Path | None = None,
) -> Path:
    directory = results_directory or RESULTS_DIRECTORY
    if results_file.casefold() == "latest":
        paths = [
            path
            for path in directory.glob("*.json")
            if not path.name.endswith((".verification.json", ".mutation.json"))
        ]
        if not paths:
            raise FileNotFoundError(f"No saved benchmark results found in {directory}.")
        return max(paths, key=lambda path: (path.stat().st_mtime_ns, path.name))
    path = Path(results_file)
    if not path.is_file() and not path.is_absolute():
        path = directory / path
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark results file not found: {path}")
    return path


def _read_benchmark_results(
    results_file: str,
    results_directory: Path | None = None,
) -> tuple[Path, dict[str, Any], list[dict[str, object]]]:
    path = _benchmark_results_path(results_file, results_directory)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in benchmark result {path}.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Benchmark result has no results list: {path}")
    records = payload["results"]
    if any(
        not isinstance(record, dict)
        or not isinstance(record.get("id"), str)
        or not isinstance(record.get("status"), str)
        for record in records
    ):
        raise ValueError(f"Invalid question record in benchmark result {path}.")
    return path, payload, records


def _record_dataset_file(record: Mapping[str, object]) -> Path:
    value = record.get("dataset_path")
    if (
        not isinstance(value, str)
        or "\\" in value
        or ":" in value
    ):
        raise ValueError(f"Result {record.get('id')} has no safe relative dataset_path.")
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Result {record.get('id')} has an unsafe dataset_path.")
    path = REPOSITORY_ROOT.joinpath(*relative.parts).resolve(strict=True)
    try:
        path.relative_to(REPOSITORY_ROOT.resolve())
    except ValueError as error:
        raise ValueError(
            f"Result {record.get('id')} dataset_path escapes the repository."
        ) from error
    if not path.is_file():
        raise ValueError(f"Result {record.get('id')} dataset_path is not a file.")
    return path


def _load_debug_prompts() -> dict[str, tuple[str, str]]:
    prompts = {}
    for name, path in (
        ("verifier", DEFAULT_VERIFIER_PROMPT_FILE),
        ("analyst", DEFAULT_ANALYST_PROMPT_FILE),
    ):
        prompt = path.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"Debug prompt is empty: {path}.")
        prompts[name] = (prompt, hashlib.sha256(prompt.encode("utf-8")).hexdigest())
    return prompts


def _contains_prompt_hash(content: str, prompt_data: tuple[str, str]) -> bool:
    prompt, expected_hash = prompt_data
    start = content.find(prompt)
    if start < 0:
        return False
    embedded_prompt = content[start : start + len(prompt)]
    return hashlib.sha256(embedded_prompt.encode("utf-8")).hexdigest() == expected_hash


def _debug_message_preview(
    content: str,
    debug_prompts: Mapping[str, tuple[str, str]],
) -> str:
    preview = content[:80]
    for name, (prompt, _) in debug_prompts.items():
        if prompt and prompt in preview:
            preview = preview.replace(prompt, f"[{name} prompt redacted]")
    return preview


class _SpacedVerifierProvider:
    """Apply a minimum delay between verifier API calls and track provider usage."""

    def __init__(
        self,
        delegate: Provider,
        model: str,
        *,
        delay_s: float,
        sleep: Callable[[float], None],
        free_mode: bool,
        debug_prompts: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        self.delegate = delegate
        self.model = model
        self.delay_s = delay_s
        self.sleep = sleep
        self.free_mode = free_mode
        self.debug_prompts = debug_prompts
        self.last_call_finished: float | None = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.call_count = 0

    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        if self.debug_prompts is not None:
            print("[verify debug] " + json.dumps({
                "messages": [
                    {
                        "role": message.get("role"),
                        "character_count": len(message.get("content", "")),
                        "sha256": hashlib.sha256(
                            message.get("content", "").encode("utf-8")
                        ).hexdigest(),
                        "first_80": _debug_message_preview(
                            message.get("content", ""),
                            self.debug_prompts,
                        ),
                    }
                    for message in messages
                ],
                "contains_verifier_prompt_hash": any(
                    _contains_prompt_hash(
                        message.get("content", ""),
                        self.debug_prompts["verifier"],
                    )
                    for message in messages
                ),
                "contains_analyst_prompt_hash": any(
                    _contains_prompt_hash(
                        message.get("content", ""),
                        self.debug_prompts["analyst"],
                    )
                    for message in messages
                ),
            }, ensure_ascii=False))
        if self.last_call_finished is not None and self.delay_s:
            elapsed = time.perf_counter() - self.last_call_finished
            if elapsed < self.delay_s:
                self.sleep(self.delay_s - elapsed)
        self.call_count += 1
        try:
            completion = self.delegate.complete(messages, model)
        finally:
            self.last_call_finished = time.perf_counter()
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        if not self.free_mode:
            self.cost_usd += calculate_cost(
                self.model,
                completion.input_tokens,
                completion.output_tokens,
                DEFAULT_MODELS_FILE,
            )
        return completion


def _estimate_verifier_cost(
    question_count: int,
    model_config: Mapping[str, object],
) -> float:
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
        raise BenchmarkPreflightError("Preflight failed: verifier model pricing is invalid.")
    return question_count * VERIFICATION_COST_LIMITS["attempts_per_question"] * (
        VERIFICATION_COST_LIMITS["input_tokens_per_call"] * float(input_price)
        + VERIFICATION_COST_LIMITS["output_tokens_per_call"] * float(output_price)
    ) / 1_000_000


def _verification_summary_markdown(
    metrics: Mapping[str, object],
    *,
    date_text: str,
    results_file: str,
    verifier_model: str,
) -> str:
    matrix = metrics["confusion_matrix"]
    dangerous = metrics["dangerous_cells"]
    if not isinstance(matrix, dict) or not isinstance(dangerous, dict):
        raise ValueError("Verification metrics are incomplete.")
    results_file = mask_text(results_file)
    verifier_model = mask_text(verifier_model)
    return (
        f"\n## {date_text} - Verifier benchmark summary ({results_file})\n"
        f"- Verifier model: {verifier_model}; confusion matrix: {matrix}\n"
        f"- Claims: {metrics['claim_count']}; statuses: {metrics['claim_status_counts']}; "
        f"cached claims: {metrics['cached_claim_count']}\n"
        f"- Catch rate on wrong answers: {metrics['catch_rate_on_wrong']}; "
        f"false-alarm rate on correct answers: {metrics['false_alarm_rate_on_correct']}; "
        f"unverifiable rate: {metrics['unverifiable_rate']}\n"
        f"- Added verifier cost: ${float(metrics['added_cost_usd']):.8f}; "
        f"added latency/question: {float(metrics['added_latency_s_per_question']):.3f}s\n"
        f"- Dangerous cells: wrong/VERIFIED={dangerous['wrong_marked_verified']}; "
        f"correct/MISMATCH={dangerous['correct_marked_mismatch']}\n"
        f"- Text UNVERIFIABLE share: {metrics['text_unverifiable']}; "
        f"multi-row UNVERIFIABLE share: {metrics['multirow_unverifiable']}\n"
    )


def _invoke_verifier(
    *,
    dataset_file: Path,
    question: str,
    figures: Sequence[Figure],
    analyst_code: str,
    question_id: str,
    verifier_model: str,
    provider: Provider,
    client_directory: Path,
) -> VerificationRun:
    return verify_detailed(
        dataset_file,
        question,
        figures,
        analyst_code=analyst_code,
        question_id=question_id,
        verifier_model=verifier_model,
        provider=provider,
        prompt_file=DEFAULT_VERIFIER_PROMPT_FILE,
        models_file=DEFAULT_MODELS_FILE,
        cache_dir=client_directory / "responses",
        spend_file=client_directory / "spend.json",
    )


def _verify_results(
    results_file: str,
    *,
    dry_run: bool = False,
    verifier_model: str | None = None,
    results_directory: Path | None = None,
    cache_directory: Path | None = None,
    summary_file: Path | None = None,
    ids: Sequence[str] | None = None,
    debug_payload: bool = False,
    record_summary: bool = False,
    quiet: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    source_path, payload, records = _read_benchmark_results(results_file, results_directory)
    mode = payload.get("mode", "analyst")
    if not isinstance(mode, str) or mode not in {"analyst", "single_shot"}:
        raise ValueError(f"Benchmark result has an invalid analysis mode: {source_path}.")
    if ids is not None:
        requested_ids = set(ids)
        available_ids = {str(record.get("id")) for record in records}
        missing_ids = requested_ids - available_ids
        if missing_ids:
            raise ValueError(
                f"Question id(s) not found in {source_path.name}: "
                f"{', '.join(sorted(missing_ids))}."
            )
        records = [
            record for record in records if str(record.get("id")) in requested_ids
        ]
    cache_dir = cache_directory or (REPOSITORY_ROOT / VERIFICATION_CACHE_DIRECTORY)
    skipped: list[dict[str, object]] = []
    legacy_count = 0
    no_figure_count = 0
    eligible: list[dict[str, object]] = []

    for record in records:
        if record.get("results_schema_version") != VERIFICATION_RESULTS_SCHEMA_VERSION:
            legacy_count += 1
            old_figures = record.get("figures")
            first_value = record.get("got")
            if (
                isinstance(old_figures, list)
                and old_figures
                and isinstance(old_figures[0], dict)
            ):
                first_value = old_figures[0].get("value")
            skipped.append({
                "id": str(record.get("id", "unknown")),
                "reason": "legacy_limited_first_figure_unit_unknown",
                "limited_figure": {
                    "label": "legacy_first_figure",
                    "value": first_value,
                    "unit": None,
                },
            })
            continue
        figures = record.get("figures")
        if not isinstance(figures, list):
            no_figure_count += 1
            skipped.append({
                "id": str(record.get("id", "unknown")),
                "reason": "no_figures",
            })
            continue
        if not figures:
            no_figure_count += 1
            skipped.append({
                "id": str(record.get("id", "unknown")),
                "reason": "no_figures",
            })
            continue
        if not all(isinstance(figure, dict) for figure in figures):
            raise ValueError(f"Result {record.get('id')} has invalid figure records.")
        eligible.append(record)

    if not quiet:
        print(
            f"Verifier skips: {legacy_count} legacy limited record(s) "
            f"(first figure only; unit unknown), "
            f"{no_figure_count} record(s) without figures."
        )
    run_cleaning_version = payload.get("cleaning_version", "legacy")
    clean_on = payload.get("clean_on", False)
    if eligible and (
        not isinstance(run_cleaning_version, (str, int))
        or isinstance(run_cleaning_version, bool)
        or not isinstance(clean_on, bool)
    ):
        raise ValueError("Benchmark results must include cleaning_version and clean_on.")

    models = _load_models(DEFAULT_MODELS_FILE)
    selected_model = verifier_model or (
        "fake-small" if dry_run else _default_model(models)
    )

    prepared: list[dict[str, object]] = []
    missing_keys: set[str] = set()
    for record in eligible:
        dataset_file = _record_dataset_file(record)
        source_hash = record.get("dataset_sha256")
        if not isinstance(source_hash, str) or _sha256_file(dataset_file) != source_hash:
            raise ValueError(
                f"Dataset hash does not match the saved record for question {record['id']}."
            )
        data_hash, profile_hash = verifier_fingerprints(dataset_file)
        metadata = cache_key_metadata(
            dataset=str(record.get("dataset")),
            variant=str(record.get("variant")),
            question_id=str(record.get("id")),
            cleaning_version=run_cleaning_version,
            clean_on=clean_on,
            verifier_model=selected_model,
            cleaned_data_sha256=data_hash,
            profile_sha256=profile_hash,
        )
        target_cache = cache_path(cache_dir, metadata)
        cached: dict[str, object] | None = None
        if target_cache.is_file():
            candidate = read_verifier_cache(target_cache, metadata)
            if (
                candidate.get("source_sha256") == source_hash
                and candidate.get("cacheable") is True
            ):
                cached = candidate
        if cached is None:
            missing_keys.add(str(metadata["question_id"]))
        prepared.append({
            "record": record,
            "dataset_file": dataset_file,
            "source_sha256": source_hash,
            "cleaned_data_sha256": data_hash,
            "profile_sha256": profile_hash,
            "metadata": metadata,
            "cache": cached,
        })

    model_config = _preflight_model(
        selected_model,
        models,
        dry_run=dry_run,
        provider_needed=False,
    )
    provider_name = model_config["provider"]
    simulated = dry_run or provider_name == "fake"
    estimate = (
        0.0
        if simulated
        else _estimate_verifier_cost(len(missing_keys), model_config)
    )
    try:
        max_spend = float(os.getenv("MAX_SPEND_USD", "5"))
    except ValueError as error:
        if not quiet:
            print(
                f"Verifier preflight: model={selected_model}, uncached_questions="
                f"{len(missing_keys)}, estimate=${estimate:.8f}, MAX_SPEND_USD=invalid."
            )
        raise BenchmarkPreflightError(
            "Preflight failed: MAX_SPEND_USD must be a finite non-negative number."
        ) from error
    if not quiet:
        print(
            f"Verifier preflight: model={selected_model}, uncached_questions="
            f"{len(missing_keys)}, worst-case estimate=${estimate:.8f}, "
            f"MAX_SPEND_USD=${max_spend:.8f}."
        )
    if not isfinite(max_spend) or max_spend < 0:
        raise BenchmarkPreflightError(
            "Preflight failed: MAX_SPEND_USD must be a finite non-negative number."
        )
    if estimate > max_spend:
        raise BenchmarkPreflightError(
            f"Preflight refused to start: verifier estimate (${estimate:.8f}) "
            f"exceeds MAX_SPEND_USD (${max_spend:.8f})."
        )
    if missing_keys:
        _preflight_model(selected_model, models, dry_run=dry_run)

    spaced_provider: _SpacedVerifierProvider | None = None
    if missing_keys:
        delegate: Provider
        if dry_run or provider_name == "fake":
            delegate = FakeProvider()
        else:
            delegate = GeminiProvider(
                api_key_loader=lambda: load_api_key("gemini"),
                models_file=DEFAULT_MODELS_FILE,
                max_retries=0,
            )
        debug_prompts = _load_debug_prompts() if debug_payload else None
        spaced_provider = _SpacedVerifierProvider(
            delegate,
            selected_model,
            delay_s=0 if simulated else 4,
            sleep=sleep,
            free_mode=simulated,
            debug_prompts=debug_prompts,
        )

    verification_questions: list[dict[str, object]] = []
    for item in prepared:
        record = item["record"]
        if not isinstance(record, dict):
            raise ValueError("Invalid prepared result record.")
        figures = [Figure.model_validate(figure) for figure in record["figures"]]
        question_id = str(record["id"])
        generated_code = record.get("generated_code")
        if not isinstance(generated_code, str):
            raise ValueError(f"Result {question_id} has no generated analyst code.")
        question_text = record.get("question_text")
        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(f"Result {question_id} has no question_text.")
        started = time.perf_counter()
        cached = item["cache"]
        added_cost = 0.0
        cache_hit = isinstance(cached, dict)
        cached_outcome: dict[str, object] | None = None
        provider_cost_before = spaced_provider.cost_usd if spaced_provider else 0.0
        provider_calls_before = spaced_provider.call_count if spaced_provider else 0
        if cache_hit:
            cached_outcome = cached
            ledger = ledger_from_cache(cached, record, figures=figures)
        else:
            if spaced_provider is None:
                raise RuntimeError("Verifier provider was not initialized.")
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(
                    prefix="client-",
                    dir=cache_dir,
                ) as client_temp:
                    outcome = _invoke_verifier(
                        dataset_file=item["dataset_file"],
                        question=question_text,
                        figures=figures,
                        analyst_code=generated_code,
                        question_id=question_id,
                        verifier_model=selected_model,
                        provider=spaced_provider,
                        client_directory=Path(client_temp),
                    )
                if outcome.cleaned_data_sha256 != item["cleaned_data_sha256"]:
                    raise ValueError(
                        f"Dataset changed during verification for question {question_id}."
                    )
                if outcome.profile_sha256 != item["profile_sha256"]:
                    raise ValueError(
                        f"Dataset profile changed during verification for question {question_id}."
                    )
                ledger = outcome.ledger
                if not simulated:
                    added_cost = spaced_provider.cost_usd - provider_cost_before
                if not dry_run and outcome.cacheable:
                    row_count = len(outcome.rows) if outcome.rows is not None else None
                    is_multirow = row_count is not None and row_count > 1
                    write_verifier_cache(
                        cache_dir,
                        item["metadata"],
                        source_sha256=str(item["source_sha256"]),
                        verifier_sql=outcome.verifier_sql,
                        columns=outcome.columns,
                        rows=None if is_multirow else outcome.rows,
                        row_count=row_count,
                        failure_reason=(
                            "list answers not supported yet"
                            if is_multirow
                            else outcome.failure_reason
                        ),
                        cleaning_log=outcome.cleaning_log,
                        verifier_cleaning_version=VERIFIER_CLEANING_VERSION,
                        verifier_cost_usd=(
                            0.0 if simulated else outcome.verifier_cost_usd
                        ),
                        input_tokens=outcome.input_tokens,
                        output_tokens=outcome.output_tokens,
                        verifier_latency_s=outcome.verifier_latency_s,
                        verifier_attempts=outcome.verifier_attempts,
                    )
                cached_outcome = {
                    "rows": outcome.rows,
                    "multirow": bool(outcome.rows and len(outcome.rows) > 1),
                }
            except Exception as error:
                if not is_transient_verifier_error(error):
                    raise
                reason = (
                    f"Verifier infrastructure error ({type(error).__name__}): "
                    f"{mask_text(str(error))[:200]}"
                )
                ledger = ledger_from_cached_outcome(
                    question_id,
                    figures,
                    generated_code,
                    columns=None,
                    rows=None,
                    verifier_sql=None,
                    failure_reason=reason,
                    cleaning_version=VERIFIER_CLEANING_VERSION,
                    verifier_model=selected_model,
                    verifier_cost_usd=spaced_provider.cost_usd - provider_cost_before,
                    verifier_latency_s=time.perf_counter() - started,
                    verifier_attempts=spaced_provider.call_count - provider_calls_before,
                )
                ledger = [
                    entry.model_copy(update={"status": "NOT_RUN", "reason": reason})
                    for entry in ledger
                ]
                if not simulated:
                    added_cost = spaced_provider.cost_usd - provider_cost_before
        added_latency = time.perf_counter() - started
        if simulated:
            ledger = [
                entry.model_copy(update={"verifier_cost_usd": 0.0})
                for entry in ledger
            ]
        ledger_payload = [entry.model_dump(mode="json") for entry in ledger]
        verification_questions.append({
            "id": question_id,
            "dataset": record.get("dataset"),
            "variant": record.get("variant"),
            "mode": record.get("mode", mode),
            "analyst_status": record.get("status"),
            "figures": record["figures"],
            "question_text": question_text,
            "ledger": ledger_payload,
            "question_verification_status": question_status(ledger_payload),
            "cache_hit": cache_hit,
            "cached_claim_ids": (
                [entry.claim_id for entry in ledger] if cache_hit else []
            ),
            "cache_key": cache_key_metadata(
                dataset=str(record.get("dataset")),
                variant=str(record.get("variant")),
                question_id=question_id,
                cleaning_version=run_cleaning_version,
                clean_on=clean_on,
                verifier_model=selected_model,
                cleaned_data_sha256=str(item["cleaned_data_sha256"]),
                profile_sha256=str(item["profile_sha256"]),
            ),
            "added_cost_usd": added_cost,
            "added_latency_s": added_latency,
            "multirow": bool(
                cached_outcome
                and (
                    cached_outcome.get("multirow") is True
                    or (
                        isinstance(cached_outcome.get("rows"), list)
                        and len(cached_outcome["rows"]) > 1
                    )
                )
            ),
        })

    metrics = verification_metrics(verification_questions)
    verification_payload: dict[str, object] = {
        "verification_schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_results_file": source_path.name,
        "mode": mode,
        "verifier_model": selected_model,
        "dry_run": dry_run,
        "results_schema_version": payload.get("results_schema_version"),
        "processed_question_count": len(verification_questions),
        "skipped_legacy_count": legacy_count,
        "skipped_no_figure_count": no_figure_count,
        "skipped": skipped,
        "results": verification_questions,
        "metrics": metrics,
    }
    output_path = write_json_unique(
        source_path.parent,
        source_path.stem,
        ".verification.json",
        verification_payload,
    )
    if not quiet:
        print(
            f"Verification saved to {output_path}. "
            f"Question-level confusion: {metrics['confusion_matrix']}"
        )
        print(
            f"Claims: {metrics['claim_count']}; statuses: {metrics['claim_status_counts']}; "
            f"cached claims: {metrics['cached_claim_count']}; "
            f"model-call claims: {metrics['model_call_claim_count']}"
        )
        print(f"NOT_RUN claim ids: {metrics['not_run_claim_ids']}")
        print(
            f"Catch rate (wrong): {metrics['catch_rate_on_wrong']}; "
            f"false-alarm rate (correct): {metrics['false_alarm_rate_on_correct']}; "
            f"unverifiable rate: {metrics['unverifiable_rate']}"
        )
        print(
            f"Added verifier cost: ${float(metrics['added_cost_usd']):.8f}; "
            f"latency/question: {float(metrics['added_latency_s_per_question']):.3f}s"
        )
        print(
            f"Text UNVERIFIABLE share: {metrics['text_unverifiable']}; "
            f"multi-row UNVERIFIABLE share: {metrics['multirow_unverifiable']}"
        )
        print(f"Per-figure statuses: {metrics['per_figure_statuses']}")
        print(f"Dangerous cells: {metrics['dangerous_cells']}")
    is_full_real = (
        not dry_run
        and provider_name == "gemini"
        and payload.get("run_kind") == "full"
        and payload.get("complete") is True
    )
    if is_full_real and record_summary:
        summary_target = summary_file or SUMMARY_FILE
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        with summary_target.open("a", encoding="utf-8") as destination:
            destination.write(_verification_summary_markdown(
                metrics,
                date_text=datetime.now().strftime("%d-%m-%Y"),
                results_file=source_path.name,
                verifier_model=selected_model,
            ))
    return output_path


def _wilson_interval(successes: int, trials: int) -> tuple[float, float] | None:
    if trials == 0:
        return None
    if successes < 0 or successes > trials:
        raise ValueError("Wilson interval successes must be between zero and trials.")
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = (
        z
        * sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return center - margin, center + margin


def _wilson_metric(successes: int, trials: int) -> dict[str, object]:
    interval = _wilson_interval(successes, trials)
    return {
        "successes": successes,
        "trials": trials,
        "lower": interval[0] if interval else None,
        "upper": interval[1] if interval else None,
    }


def _unverifiable_reason_category(reason: object) -> str:
    text = str(reason).casefold()
    if any(token in text for token in ("refus", "cannot answer", "unable to answer")):
        return "model refusal"
    if "rejected" in text and "sql" in text:
        return "SQL rejected by the validator"
    if "flagged by cleaning" in text or "date flag" in text:
        return "date flag gate"
    if any(token in text for token in ("execution", "timed out", "timeout", "duckdb")):
        return "execution error"
    if any(
        token in text
        for token in (
            "column count",
            "result rows",
            "result columns",
            "alignment",
            "list answers",
            "shape",
            "schema",
            "inconsistent column",
        )
    ):
        return "shape mismatch"
    if any(token in text for token in ("type", "numeric values", "finite")):
        return "type mismatch"
    return "other"


def _combined_dimension_metrics(
    questions: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    matrix = {
        correctness: {status: 0 for status in ("VERIFIED", "MISMATCH", "UNVERIFIABLE")}
        for correctness in ("correct", "wrong")
    }
    no_figures = 0
    infrastructure_questions = 0
    for question in questions:
        correctness = str(question["correctness"])
        status = str(question["status"])
        if status == "NO_FIGURES":
            no_figures += 1
        elif status == "NOT_RUN":
            infrastructure_questions += 1
        else:
            matrix[correctness][status] += 1
    correct_count = sum(matrix["correct"].values())
    wrong_count = sum(matrix["wrong"].values())
    eligible_count = correct_count + wrong_count
    return {
        "confusion_matrix": matrix,
        "no_figures_question_count": no_figures,
        "infrastructure_question_count": infrastructure_questions,
        "correct_question_count": correct_count,
        "wrong_question_count": wrong_count,
        "catch_rate_on_wrong": (matrix["wrong"]["MISMATCH"] / wrong_count if wrong_count else None),
        "false_alarm_rate_on_correct": (
            matrix["correct"]["MISMATCH"] / correct_count if correct_count else None
        ),
        "unverifiable_rate": (
            (matrix["correct"]["UNVERIFIABLE"] + matrix["wrong"]["UNVERIFIABLE"]) / eligible_count
            if eligible_count
            else None
        ),
    }


def _combined_verification_metrics(
    question_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    totals = _combined_dimension_metrics(question_rows)
    claim_status_counts = {
        status: 0 for status in ("VERIFIED", "MISMATCH", "UNVERIFIABLE", "NOT_RUN")
    }
    dangerous_verified: list[dict[str, object]] = []
    dangerous_mismatch: list[dict[str, object]] = []
    reasons = {
        category: 0
        for category in (
            "model refusal",
            "SQL rejected by the validator",
            "date flag gate",
            "execution error",
            "shape mismatch",
            "type mismatch",
            "other",
        )
    }
    cached_claim_count = 0
    total_claim_count = 0
    total_cost = 0.0
    total_latency = 0.0
    wrongly_refused_question_count = 0
    all_claims: list[tuple[Mapping[str, object], Mapping[str, object]]] = []
    mismatch_examples: list[dict[str, object]] = []
    by_dataset: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    by_variant: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    by_mode: dict[str, list[Mapping[str, object]]] = defaultdict(list)

    for question in question_rows:
        by_dataset[str(question["dataset"])].append(question)
        by_variant[str(question["variant"])].append(question)
        by_mode[str(question.get("mode", "analyst"))].append(question)
        if question.get("analyst_status") == "wrongly_refused":
            wrongly_refused_question_count += 1
        status = str(question["status"])
        ledger = question["ledger"]
        if not isinstance(ledger, list):
            continue
        for entry in ledger:
            if not isinstance(entry, dict):
                continue
            claim_status = entry.get("status")
            if claim_status in claim_status_counts:
                claim_status_counts[str(claim_status)] += 1
            total_claim_count += 1
            all_claims.append((question, entry))
            if claim_status == "MISMATCH":
                mismatch_examples.append({
                    "question_id": question["id"],
                    "analyst_value": entry.get("analyst_value"),
                    "verifier_value": entry.get("verifier_value"),
                    "verifier_sql": entry.get("verifier_sql"),
                })
            if claim_status == "UNVERIFIABLE":
                category = _unverifiable_reason_category(entry.get("reason", ""))
                reasons[category] += 1
        cached_ids = question.get("cached_claim_ids")
        if isinstance(cached_ids, list):
            cached_claim_count += len(cached_ids)
        total_cost += float(question.get("added_cost_usd", 0.0))
        total_latency += float(question.get("added_latency_s", 0.0))
        dangerous = {
            "question_id": question["id"],
            "run_file": question["run_file"],
            "dataset": question["dataset"],
            "variant": question["variant"],
        }
        if question["correctness"] == "wrong" and status == "VERIFIED":
            dangerous_verified.append(dangerous)
        elif question["correctness"] == "correct" and status == "MISMATCH":
            dangerous_mismatch.append(dangerous)

    eligible_questions = int(totals["correct_question_count"]) + int(totals["wrong_question_count"])
    claim_latency = total_latency / total_claim_count if total_claim_count else 0.0
    wrong_count = int(totals["wrong_question_count"])
    correct_count = int(totals["correct_question_count"])
    distinct_claims: dict[
        tuple[str, str, str, int | float | str], dict[str, object]
    ] = {}
    status_priority = {"NOT_RUN": 0, "VERIFIED": 1, "UNVERIFIABLE": 2, "MISMATCH": 3}
    for question, entry in all_claims:
        analyst_value = entry.get("analyst_value")
        if not isinstance(analyst_value, (int, float, str)) or isinstance(
            analyst_value, bool
        ):
            raise ValueError("A verifier claim must have a scalar analyst value.")
        key = (
            str(question["dataset"]),
            str(question["variant"]),
            str(question["id"]),
            analyst_value,
        )
        claim = distinct_claims.get(key)
        if claim is None:
            distinct_claims[key] = {
                "correctness": question["correctness"],
                "status": entry.get("status"),
            }
            continue
        if question["correctness"] == "wrong":
            claim["correctness"] = "wrong"
        if status_priority.get(str(entry.get("status")), -1) > status_priority.get(
            str(claim["status"]), -1
        ):
            claim["status"] = entry.get("status")

    distinct_confusion = {
        correctness: {status: 0 for status in ("VERIFIED", "MISMATCH", "UNVERIFIABLE")}
        for correctness in ("correct", "wrong")
    }
    distinct_not_run_count = 0
    for claim in distinct_claims.values():
        claim_status = str(claim["status"])
        if claim_status == "NOT_RUN":
            distinct_not_run_count += 1
        else:
            distinct_confusion[str(claim["correctness"])][claim_status] += 1
    distinct_wrong_count = sum(distinct_confusion["wrong"].values())
    distinct_correct_count = sum(distinct_confusion["correct"].values())
    distinct_caught = distinct_confusion["wrong"]["MISMATCH"]
    distinct_false_alarms = distinct_confusion["correct"]["MISMATCH"]
    totals.update(
        {
            "claim_count": total_claim_count,
            "claim_status_counts": claim_status_counts,
            "cached_claim_count": cached_claim_count,
            "not_run_claim_count": claim_status_counts["NOT_RUN"],
            "wrongly_refused_question_count": wrongly_refused_question_count,
            "mismatch_examples": mismatch_examples,
            "distinct_claim_count": len(distinct_claims),
            "repeated_claims_collapsed": total_claim_count - len(distinct_claims),
            "distinct_not_run_claim_count": distinct_not_run_count,
            "distinct_confusion_matrix": distinct_confusion,
            "distinct_catch_rate_on_wrong": (
                distinct_caught / distinct_wrong_count if distinct_wrong_count else None
            ),
            "distinct_catch_rate_wilson_95": _wilson_metric(
                distinct_caught, distinct_wrong_count
            ),
            "distinct_false_alarm_rate_on_correct": (
                distinct_false_alarms / distinct_correct_count
                if distinct_correct_count
                else None
            ),
            "distinct_false_alarm_rate_wilson_95": _wilson_metric(
                distinct_false_alarms, distinct_correct_count
            ),
            "catch_rate_wilson_95": _wilson_metric(
                int(totals["confusion_matrix"]["wrong"]["MISMATCH"]), wrong_count
            ),
            "false_alarm_rate_wilson_95": _wilson_metric(
                int(totals["confusion_matrix"]["correct"]["MISMATCH"]), correct_count
            ),
            "unverifiable_reason_counts": reasons,
            "dangerous_cells": {
                "wrong_marked_verified": dangerous_verified,
                "correct_marked_mismatch": dangerous_mismatch,
            },
            "total_cost_usd": round(total_cost, 10),
            "total_latency_s": total_latency,
            "latency_s_per_claim": claim_latency,
            "by_dataset": {
                key: _combined_dimension_metrics(rows) for key, rows in sorted(by_dataset.items())
            },
            "by_variant": {
                key: _combined_dimension_metrics(rows) for key, rows in sorted(by_variant.items())
            },
            "by_mode": {
                key: _combined_dimension_metrics(rows) for key, rows in sorted(by_mode.items())
            },
            "no_figures_question_count": int(totals["no_figures_question_count"]),
            "rate_denominator_question_count": eligible_questions,
        }
    )
    return totals


def _resolve_verify_many_files(
    result_files: Sequence[str],
    results_directory: Path | None = None,
) -> list[Path]:
    directory = results_directory or RESULTS_DIRECTORY
    if len(result_files) == 1 and result_files[0].casefold().startswith("latest:"):
        count = _parse_limit(result_files[0].split(":", 1)[1])
        paths = sorted(
            (
                path
                for path in directory.glob("*.json")
                if not path.name.casefold().endswith((".verification.json", ".mutation.json"))
                and "combined" not in path.stem.casefold()
            ),
            key=lambda path: (path.stat().st_mtime_ns, path.name),
            reverse=True,
        )
        if len(paths) < count:
            raise FileNotFoundError(
                f"Requested latest:{count}, but found only {len(paths)} analyst results file(s)."
            )
        return paths[:count]
    paths = []
    for result_file in result_files:
        path = _benchmark_results_path(result_file, directory)
        name = path.name.casefold()
        if (
            name.endswith((".verification.json", ".mutation.json"))
            or "combined" in path.stem.casefold()
        ):
            raise ValueError(f"Not an analyst results file: {path}")
        paths.append(path)
    return paths


def _verify_many_preflight(
    paths: Sequence[Path],
    *,
    dry_run: bool,
    verifier_model: str | None,
    cache_directory: Path | None,
    ids: Sequence[str] | None = None,
) -> tuple[str, Mapping[str, object], int, float]:
    models = _load_models(DEFAULT_MODELS_FILE)
    selected_model = verifier_model or ("fake-small" if dry_run else _default_model(models))
    model_config = _preflight_model(selected_model, models, dry_run=dry_run, provider_needed=False)
    cache_dir = cache_directory or (REPOSITORY_ROOT / VERIFICATION_CACHE_DIRECTORY)
    uncached_keys: set[str] = set()
    for source_path in paths:
        _, payload, records = _read_benchmark_results(str(source_path), source_path.parent)
        if ids is not None:
            missing_ids = set(ids) - {str(record["id"]) for record in records}
            if missing_ids:
                raise ValueError(
                    f"Question id(s) not found in {source_path.name}: "
                    f"{', '.join(sorted(missing_ids))}."
                )
        clean_version = payload.get("cleaning_version", "legacy")
        clean_on = payload.get("clean_on", False)
        for record in records:
            if ids is not None and record["id"] not in ids:
                continue
            figures = record.get("figures")
            if (
                record.get("results_schema_version") != VERIFICATION_RESULTS_SCHEMA_VERSION
                or not isinstance(figures, list)
                or not figures
            ):
                continue
            if not all(isinstance(figure, dict) for figure in figures):
                raise ValueError(f"Result {record.get('id')} has invalid figure records.")
            if (
                not isinstance(clean_version, (str, int))
                or isinstance(clean_version, bool)
                or not isinstance(clean_on, bool)
            ):
                raise ValueError(
                    f"Benchmark results must include cleaning_version and clean_on: "
                    f"{source_path.name}"
                )
            dataset_file = _record_dataset_file(record)
            source_hash = record.get("dataset_sha256")
            if not isinstance(source_hash, str) or _sha256_file(dataset_file) != source_hash:
                raise ValueError(
                    f"Dataset hash does not match the saved record for question {record['id']}."
                )
            data_hash, profile_hash = verifier_fingerprints(dataset_file)
            metadata = cache_key_metadata(
                dataset=str(record.get("dataset")),
                variant=str(record.get("variant")),
                question_id=str(record.get("id")),
                cleaning_version=clean_version,
                clean_on=clean_on,
                verifier_model=selected_model,
                cleaned_data_sha256=data_hash,
                profile_sha256=profile_hash,
            )
            target_cache = cache_path(cache_dir, metadata)
            cached = None
            if target_cache.is_file():
                candidate = read_verifier_cache(target_cache, metadata)
                if (
                    candidate.get("source_sha256") == source_hash
                    and candidate.get("cacheable") is True
                ):
                    cached = candidate
            if cached is None:
                uncached_keys.add(str(target_cache))

    simulated = dry_run or model_config.get("provider") == "fake"
    estimate = 0.0 if simulated else _estimate_verifier_cost(len(uncached_keys), model_config)
    try:
        max_spend = float(os.getenv("MAX_SPEND_USD", "5"))
    except ValueError as error:
        raise BenchmarkPreflightError(
            "Preflight failed: MAX_SPEND_USD must be a finite non-negative number."
        ) from error
    print(
        f"Verifier batch preflight: model={selected_model}, "
        f"uncached_claims={len(uncached_keys)}, "
        f"worst-case estimate=${estimate:.8f}, MAX_SPEND_USD=${max_spend:.8f}."
    )
    if not isfinite(max_spend) or max_spend < 0:
        raise BenchmarkPreflightError(
            "Preflight failed: MAX_SPEND_USD must be a finite non-negative number."
        )
    if estimate > max_spend:
        raise BenchmarkPreflightError(
            f"Preflight refused to start: verifier estimate (${estimate:.8f}) "
            f"exceeds MAX_SPEND_USD (${max_spend:.8f})."
        )
    if uncached_keys:
        _preflight_model(selected_model, models, dry_run=dry_run)
    return selected_model, model_config, len(uncached_keys), estimate


def _write_combined_verification(
    results_directory: Path,
    payload: Mapping[str, object],
) -> Path:
    results_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    suffix = 0
    while True:
        collision = f"-{suffix:03d}" if suffix else ""
        path = results_directory / f"{timestamp}-combined{collision}.verification.json"
        try:
            with path.open("x", encoding="utf-8") as destination:
                json.dump(
                    _mask_json_text(dict(payload)),
                    destination,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                destination.write("\n")
                destination.flush()
                os.fsync(destination.fileno())
        except FileExistsError:
            suffix += 1
            continue
        return path


def _format_mismatch_example(example: Mapping[str, object]) -> str:
    masked_example = _mask_json_text(dict(example))
    fields = ("question_id", "analyst_value", "verifier_value", "verifier_sql")
    cells = [
        json.dumps(masked_example.get(key), ensure_ascii=False, allow_nan=False)
        for key in fields
    ]
    return " | ".join(
        cell.replace("|", "\\|").replace("\n", " ")
        for cell in cells
    )


def _verify_many(
    result_files: Sequence[str],
    *,
    dry_run: bool = False,
    verifier_model: str | None = None,
    results_directory: Path | None = None,
    cache_directory: Path | None = None,
    summary_file: Path | None = None,
    ids: Sequence[str] | None = None,
    debug_payload: bool = False,
    record: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    paths = _resolve_verify_many_files(result_files, results_directory)
    selected_model, _, uncached_count, estimate = _verify_many_preflight(
        paths,
        dry_run=dry_run,
        verifier_model=verifier_model,
        cache_directory=cache_directory,
        ids=ids,
    )
    question_rows: list[dict[str, object]] = []
    file_headers = []
    per_file_outputs = []
    for source_path in paths:
        _, source_payload, source_records = _read_benchmark_results(
            str(source_path), source_path.parent
        )
        clean_on = source_payload.get("clean_on", False)
        mode = source_payload.get("mode", "analyst")
        if not isinstance(mode, str) or mode not in {"analyst", "single_shot"}:
            raise ValueError(f"Benchmark result has an invalid analysis mode: {source_path}.")
        file_headers.append(
            {
                "file": source_path.name,
                "clean_on": clean_on,
                "mode": mode,
                "verifier_reads_cleaned_copy": True,
            }
        )
        print(
            f"{source_path.name}: analyst cleaning "
            f"{'on' if clean_on else 'off'}; verifier always reads the cleaned copy."
        )
        verification_path = _verify_results(
            source_path.name,
            dry_run=dry_run,
            verifier_model=selected_model,
            results_directory=source_path.parent,
            cache_directory=cache_directory,
            ids=ids,
            debug_payload=debug_payload,
            record_summary=False,
            quiet=True,
            sleep=sleep,
        )
        verification_payload = json.loads(verification_path.read_text(encoding="utf-8"))
        results_by_id = {
            str(result["id"]): result
            for result in verification_payload.get("results", [])
            if isinstance(result, dict) and isinstance(result.get("id"), str)
        }
        for source_record in source_records:
            if ids is not None and source_record["id"] not in ids:
                continue
            figures = source_record.get("figures")
            has_figures = isinstance(figures, list) and bool(figures)
            result = results_by_id.get(str(source_record["id"])) if has_figures else None
            if has_figures and result is None:
                raise ValueError(
                    f"Verifier result is missing for question {source_record['id']} "
                    f"in {source_path.name}."
                )
            ledger = result.get("ledger") if result else []
            if not isinstance(ledger, list) or (has_figures and not ledger):
                raise ValueError(
                    f"Verifier ledger is missing for question {source_record['id']} "
                    f"in {source_path.name}."
                )
            question_rows.append(
                {
                    "id": str(source_record["id"]),
                    "run_file": source_path.name,
                    "mode": source_record.get("mode", mode),
                    "dataset": str(
                        source_record.get("dataset", source_payload.get("dataset", "unknown"))
                    ),
                    "variant": str(
                        source_record.get("variant", source_payload.get("variant", "unknown"))
                    ),
                    "correctness": (
                        "correct" if source_record.get("status") == "correct" else "wrong"
                    ),
                    "analyst_status": source_record.get("status"),
                    "status": question_status(ledger) if has_figures else "NO_FIGURES",
                    "ledger": ledger,
                    "cached_claim_ids": result.get("cached_claim_ids", []) if result else [],
                    "added_cost_usd": result.get("added_cost_usd", 0.0) if result else 0.0,
                    "added_latency_s": result.get("added_latency_s", 0.0) if result else 0.0,
                }
            )
        per_file_outputs.append(
            {
                "source_results_file": source_path.name,
                "verification_file": verification_path.name,
                "mode": source_payload.get("mode", "analyst"),
                "metrics": verification_payload.get("metrics", {}),
            }
        )

    metrics = _combined_verification_metrics(question_rows)
    report: dict[str, object] = {
        "verification_schema_version": 1,
        "report_kind": "combined",
        "created_at": datetime.now().astimezone().isoformat(),
        "verifier_model": selected_model,
        "verifier_reads_cleaned_copy": True,
        "mode": (
            next(iter({str(row["mode"]) for row in question_rows}))
            if len({str(row["mode"]) for row in question_rows}) == 1
            else "mixed"
        ),
        "files": file_headers,
        "uncached_claim_count_at_preflight": uncached_count,
        "worst_case_estimate_usd": estimate,
        "per_file": per_file_outputs,
        "question_results": question_rows,
        "metrics": metrics,
    }
    output_path = _write_combined_verification(
        results_directory or RESULTS_DIRECTORY,
        report,
    )
    print(
        f"Combined verification: confusion={metrics['confusion_matrix']}; "
        f"no_figures questions={metrics['no_figures_question_count']}, "
        f"NOT_RUN claims={metrics['not_run_claim_count']}."
    )
    print(
        f"no_figures questions={metrics['no_figures_question_count']} "
        "(analyst produced no figure: sandbox error, invalid output, refusal, or provider error); "
        f"NOT_RUN claims={metrics['not_run_claim_count']} "
        "(claims not verified because of real verifier infrastructure failures)."
    )
    print(
        f"Claims total={metrics['claim_count']}; "
        f"distinct claims={metrics['distinct_claim_count']}; "
        f"repeats collapsed={metrics['repeated_claims_collapsed']}."
    )
    print(
        f"Distinct confusion={metrics['distinct_confusion_matrix']}; "
        f"catch rate on wrong={metrics['distinct_catch_rate_on_wrong']} "
        f"(Wilson 95% {metrics['distinct_catch_rate_wilson_95']['lower']}–"
        f"{metrics['distinct_catch_rate_wilson_95']['upper']}, "
        f"{metrics['distinct_catch_rate_wilson_95']['successes']}/"
        f"{metrics['distinct_catch_rate_wilson_95']['trials']}); "
        f"false-alarm rate on correct={metrics['distinct_false_alarm_rate_on_correct']} "
        f"(Wilson 95% {metrics['distinct_false_alarm_rate_wilson_95']['lower']}–"
        f"{metrics['distinct_false_alarm_rate_wilson_95']['upper']}, "
        f"{metrics['distinct_false_alarm_rate_wilson_95']['successes']}/"
        f"{metrics['distinct_false_alarm_rate_wilson_95']['trials']})."
    )
    print(f"Wrongly refused analyst questions: {metrics['wrongly_refused_question_count']}.")
    print("MISMATCH examples (verifier SQL only; no dataset rows):")
    print("question_id | analyst_value | verifier_value | verifier_sql")
    for example in metrics["mismatch_examples"]:
        print(_format_mismatch_example(example))
    print(
        f"Catch rate on wrong={metrics['catch_rate_on_wrong']} "
        f"(Wilson 95% {metrics['catch_rate_wilson_95']['lower']}–"
        f"{metrics['catch_rate_wilson_95']['upper']}, "
        f"{metrics['catch_rate_wilson_95']['successes']}/"
        f"{metrics['catch_rate_wilson_95']['trials']}); "
        f"false-alarm rate on correct={metrics['false_alarm_rate_on_correct']} "
        f"(Wilson 95% {metrics['false_alarm_rate_wilson_95']['lower']}–"
        f"{metrics['false_alarm_rate_wilson_95']['upper']}, "
        f"{metrics['false_alarm_rate_wilson_95']['successes']}/"
        f"{metrics['false_alarm_rate_wilson_95']['trials']}); "
        f"unverifiable rate={metrics['unverifiable_rate']}."
    )
    print(f"Counts and rates by dataset: {json.dumps(metrics['by_dataset'], ensure_ascii=False)}")
    print(f"Counts and rates by variant: {json.dumps(metrics['by_variant'], ensure_ascii=False)}")
    print(f"Counts and rates by mode: {json.dumps(metrics['by_mode'], ensure_ascii=False)}")
    print(f"Dangerous cells: {json.dumps(metrics['dangerous_cells'], ensure_ascii=False)}")
    print("UNVERIFIABLE reason category | count")
    for category, count in metrics["unverifiable_reason_counts"].items():
        print(f"{category} | {count}")
    print(
        f"Total verifier cost=${metrics['total_cost_usd']:.8f}; "
        f"cached claims={metrics['cached_claim_count']}; "
        f"latency/claim={metrics['latency_s_per_claim']:.3f}s."
    )
    print(f"Combined verification saved to {output_path}.")
    if record:
        summary_target = summary_file or SUMMARY_FILE
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        with summary_target.open("a", encoding="utf-8") as destination:
            destination.write(
                f"\n## {datetime.now().strftime('%d-%m-%Y')} - Combined verifier benchmark\n"
                f"- Files: {', '.join(path.name for path in paths)}; "
                f"confusion matrix: {metrics['confusion_matrix']}; "
                f"no_figures questions: {metrics['no_figures_question_count']}; "
                f"NOT_RUN claims: {metrics['not_run_claim_count']}; "
                f"wrongly refused questions: {metrics['wrongly_refused_question_count']}\n"
                f"- Claims total: {metrics['claim_count']}; "
                f"distinct claims: {metrics['distinct_claim_count']}; "
                f"repeats collapsed: {metrics['repeated_claims_collapsed']}; "
                f"distinct confusion matrix: {metrics['distinct_confusion_matrix']}\n"
                f"- Catch rate: {metrics['catch_rate_on_wrong']}; "
                f"false-alarm rate: {metrics['false_alarm_rate_on_correct']}; "
                f"unverifiable rate: {metrics['unverifiable_rate']}\n"
                f"- Cost: ${metrics['total_cost_usd']:.8f}; "
                f"cached claims: {metrics['cached_claim_count']}; "
                f"latency/claim: {metrics['latency_s_per_claim']:.3f}s\n"
            )
    return output_path


def _mutate_results(
    results_file: str,
    *,
    verifier_model: str | None = None,
    results_directory: Path | None = None,
    cache_directory: Path | None = None,
) -> Path:
    source_path, payload, records = _read_benchmark_results(results_file, results_directory)
    cache_dir = cache_directory or (REPOSITORY_ROOT / VERIFICATION_CACHE_DIRECTORY)
    mutations: list[dict[str, object]] = []
    missing_cache_ids: list[str] = []
    not_mutable: dict[str, int] = defaultdict(int)
    for record in records:
        if record.get("status") != "correct":
            continue
        figures_data = record.get("figures")
        if not isinstance(figures_data, list) or not figures_data:
            not_mutable["legacy_or_no_figures"] += 1
            continue
        question_id = str(record.get("id", "unknown"))
        source_hash = record.get("dataset_sha256")
        if not isinstance(source_hash, str):
            raise ValueError(f"Result {question_id} has no saved dataset hash.")
        clean_version = payload.get("cleaning_version")
        clean_on = payload.get("clean_on")
        dataset = record.get("dataset")
        variant = record.get("variant")
        if (
            not isinstance(clean_version, (int, str))
            or isinstance(clean_version, bool)
            or not isinstance(clean_on, bool)
            or not isinstance(dataset, str)
            or not isinstance(variant, str)
        ):
            raise ValueError(f"Result {question_id} lacks cache-key metadata.")
        found = find_verifier_cache(
            cache_dir,
            dataset=dataset,
            variant=variant,
            question_id=question_id,
            cleaning_version=clean_version,
            clean_on=clean_on,
            source_sha256=source_hash,
            verifier_model=verifier_model,
        )
        if found is None:
            missing_cache_ids.append(question_id)
            continue
        _, cached = found
        figures = [Figure.model_validate(figure) for figure in figures_data]
        original_ledger = ledger_from_cache(cached, record, figures=figures)
        code = record.get("generated_code")
        if not isinstance(code, str):
            raise ValueError(f"Result {question_id} has no generated analyst code.")
        dataset_text_pool: list[str] = []
        for candidate in records:
            if (
                candidate.get("status") != "correct"
                or candidate.get("dataset") != dataset
                or candidate.get("id") == question_id
            ):
                continue
            other_figures = candidate.get("figures")
            if not isinstance(other_figures, list):
                continue
            dataset_text_pool.extend(
                other["value"]
                for other in other_figures
                if isinstance(other, dict) and isinstance(other.get("value"), str)
            )
        for index, figure_data in enumerate(figures_data):
            if not isinstance(figure_data, dict):
                raise ValueError(f"Result {question_id} has an invalid figure.")
            corrupted, corruption_type = mutate_figure(figure_data, dataset_text_pool)
            if corruption_type is None or corrupted is None:
                value = figure_data.get("value")
                category = (
                    "text_swap"
                    if isinstance(value, str)
                    else "unknown_numeric_unit"
                )
                not_mutable[category] += 1
                continue
            corrupted_figures = [
                figure.model_copy(
                    update={"value": corrupted} if position == index else {}
                )
                for position, figure in enumerate(figures)
            ]
            metadata = cached.get("key")
            if not isinstance(metadata, dict):
                raise ValueError("Verifier cache is missing its key metadata.")
            verifier_cleaning_version = cached.get("verifier_cleaning_version")
            if not isinstance(verifier_cleaning_version, str):
                verifier_cleaning_version = VERIFIER_CLEANING_VERSION
            cost = float(cached.get("verifier_cost_usd", 0.0))
            latency = float(cached.get("verifier_latency_s", 0.0))
            mutated_ledger = ledger_from_cached_outcome(
                question_id,
                corrupted_figures,
                code,
                columns=cached.get("columns")
                if isinstance(cached.get("columns"), list)
                else None,
                rows=cached.get("rows")
                if isinstance(cached.get("rows"), list)
                else None,
                verifier_sql=cached.get("verifier_sql")
                if isinstance(cached.get("verifier_sql"), str)
                else None,
                failure_reason=cached.get("failure_reason")
                if isinstance(cached.get("failure_reason"), str)
                else None,
                cleaning_version=verifier_cleaning_version,
                verifier_model=str(metadata.get("verifier_model")),
                verifier_cost_usd=cost,
                verifier_latency_s=latency,
                verifier_attempts=(
                    cached.get("verifier_attempts", 0)
                    if isinstance(cached.get("verifier_attempts", 0), int)
                    and not isinstance(cached.get("verifier_attempts", 0), bool)
                    else 0
                ),
            )
            mutations.append({
                "question_id": question_id,
                "claim_index": index,
                "label": figure_data.get("label"),
                "corruption_type": corruption_type,
                "original_value": figure_data.get("value"),
                "corrupted_value": corrupted,
                "status": mutated_ledger[index].status,
                "reason": mutated_ledger[index].reason,
                "original_status": original_ledger[index].status,
            })

    report = mutation_report(mutations, missing_cache_ids, not_mutable)
    mutation_payload = {
        "mutation_schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_results_file": source_path.name,
        "mode": payload.get("mode", "analyst"),
        "verifier_model_filter": verifier_model,
        "cache_only": True,
        "cache_requirement": (
            "A matching keyed verifier cache record with the saved source SHA-256, "
            "variant, question id, cleaning version, clean_on, verifier model, "
            "cleaned-data hash, SQL result columns, and result rows."
        ),
        "metrics": report,
    }
    output_path = write_json_unique(
        source_path.parent,
        source_path.stem,
        ".mutation.json",
        mutation_payload,
    )
    print(
        f"Mutation report saved to {output_path}; cache-missing questions: "
        f"{report['cache_missing_question_ids']}; corruption catch rates: "
        f"{report['corruption_types']}; comparator leaks: {report['comparator_leaks']}"
    )
    return output_path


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
    parser.add_argument(
        "--mode",
        choices=("analyst", "single_shot"),
        default="analyst",
    )
    report_options = parser.add_mutually_exclusive_group()
    report_options.add_argument("--compare", action="store_true")
    report_options.add_argument("--failures", metavar="RESULTS_FILE_OR_LATEST")
    report_options.add_argument(
        "--retry-provider-errors",
        metavar="RESULTS_FILE",
    )
    report_options.add_argument(
        "--retry-not-run",
        metavar="VERIFICATION_FILE",
    )
    report_options.add_argument("--verify", metavar="RESULTS_FILE_OR_LATEST")
    report_options.add_argument(
        "--verify-many",
        nargs="+",
        metavar="RESULTS_FILE_OR_LATEST:N",
        help="Verify multiple analyst results files, or the N newest with latest:N.",
    )
    report_options.add_argument("--mutate", metavar="RESULTS_FILE_OR_LATEST")
    parser.add_argument("--limit", type=_parse_limit)
    parser.add_argument(
        "--repeat",
        type=_parse_repeat,
        default=1,
        help="Run the selected questions N times, saving one results file per run.",
    )
    parser.add_argument(
        "--ids",
        type=_parse_ids,
        help="Select question ids for a benchmark run or --verify.",
    )
    parser.add_argument(
        "--debug-payload",
        action="store_true",
        help="Print safe message metadata for each --verify model call.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable deterministic cleaning before profiling and analysis.",
    )
    parser.add_argument("--model")
    parser.add_argument("--verifier-model")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--record", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.debug_payload and not (
        args.verify or args.verify_many or args.retry_not_run
    ):
        parser.error(
            "--debug-payload can only be used with --verify, --verify-many, "
            "or --retry-not-run."
        )
    if args.mode == "single_shot" and args.no_clean:
        parser.error("--mode single_shot always uses cleaning; --no-clean is not allowed.")
    if args.verify:
        try:
            _verify_results(
                args.verify,
                dry_run=args.dry_run,
                verifier_model=args.verifier_model,
                ids=args.ids,
                debug_payload=args.debug_payload,
                record_summary=args.record,
            )
        except BenchmarkPreflightError as error:
            print(str(error), file=sys.stderr)
            return 2
        except SpendLimitError as error:
            print(f"Verification failed: {error}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError, OSError) as error:
            print(f"Verification failed: {error}", file=sys.stderr)
            return 1
        return 0
    if args.verify_many:
        try:
            _verify_many(
                args.verify_many,
                dry_run=args.dry_run,
                verifier_model=args.verifier_model,
                ids=args.ids,
                debug_payload=args.debug_payload,
                record=args.record,
            )
        except BenchmarkPreflightError as error:
            print(str(error), file=sys.stderr)
            return 2
        except SpendLimitError as error:
            print(f"Verification failed: {error}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError, OSError) as error:
            print(f"Combined verification failed: {error}", file=sys.stderr)
            return 1
        return 0
    if args.mutate:
        try:
            _mutate_results(
                args.mutate,
                verifier_model=args.verifier_model,
            )
        except (ValueError, FileNotFoundError, OSError) as error:
            print(f"Mutation report failed: {error}", file=sys.stderr)
            return 1
        return 0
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
    if args.retry_not_run:
        try:
            _retry_not_run(
                args.retry_not_run,
                debug_payload=args.debug_payload,
            )
        except (ValueError, FileNotFoundError, OSError, SpendLimitError) as error:
            print(f"NOT_RUN retry failed: {error}", file=sys.stderr)
            return 1
        except BenchmarkPreflightError as error:
            print(str(error), file=sys.stderr)
            return 2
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
            mode=args.mode,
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
