"""Generate independent verifier SQL and build claim-ledger entries."""

import hashlib
import json
import socket
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from core.agents import Figure
from core.cleaning import CLEANING_VERSION, CleaningResult, clean_table
from core.ingest import load_table, mask_text, profile
from core.llm import (
    Completion,
    LLMClient,
    Provider,
    default_model,
)
from core.llm.client import DEFAULT_CACHE_DIR, DEFAULT_MODELS_FILE, DEFAULT_SPEND_FILE
from core.llm.gemini import GeminiProvider

from .comparator import compare_values
from .ledger import build_ledger_entries
from .models import (
    VERIFIER_REPLY_ADAPTER,
    CleaningFlag,
    Comparison,
    ComparisonResult,
    LedgerEntry,
    RefusalReply,
    Rules,
    UnverifiableReply,
    VerifierReply,
    load_rules,
)
from .runner import SQLRunOutcome, run_sql

DEFAULT_PROMPT_FILE = Path(__file__).with_name("prompts") / "verifier_system.txt"
MAX_INVALID_OUTPUT_RETRIES = 1
MAX_EXECUTION_RETRIES = 1
MAX_MODEL_CALLS = 3
MAX_NETWORK_RETRIES = 2
NETWORK_RETRY_BACKOFF_SECONDS = (2, 6)


class VerifierOutputError(ValueError):
    """Raised when a verifier response is not valid JSON matching its schema."""

    def __init__(
        self,
        message: str,
        *,
        cost_usd: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        raw_reply: str | None = None,
    ) -> None:
        super().__init__(message)
        self.cost_usd = cost_usd
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.raw_reply = raw_reply


def is_transient_verifier_error(error: Exception) -> bool:
    """Return whether a provider error is safe to retry as transient infrastructure."""
    if isinstance(error, (ConnectionError, TimeoutError, socket.gaierror)):
        return True

    error_name = type(error).__name__
    if error_name in {"GeminiRateLimitError", "GeminiTimeoutError"}:
        return True

    code = getattr(error, "code", None)
    if isinstance(code, int) and (code == 429 or 500 <= code <= 599):
        return True

    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int) and (
        status_code == 429 or 500 <= status_code <= 599
    ):
        return True

    return type(error).__module__.startswith(("httpx", "httpx2")) and error_name in {
        "ConnectError",
        "ConnectTimeout",
        "PoolTimeout",
        "ReadTimeout",
        "TimeoutException",
        "WriteTimeout",
    }


def _schema_error(error: ValidationError) -> str:
    issues = [
        f"{'.'.join(str(part) for part in issue['loc']) or '<root>'} ({issue['type']})"
        for issue in error.errors(include_input=False)
    ]
    return ", ".join(issues)


def _extract_single_json_object(text: str) -> dict[str, object]:
    decoder = json.JSONDecoder()
    objects: list[dict[str, object]] = []
    found_non_object_value = False
    position = 0
    while position < len(text):
        if text[position] not in "{[":
            position += 1
            continue
        try:
            payload, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position += 1
            continue
        if isinstance(payload, dict):
            objects.append(payload)
            if len(objects) > 1:
                raise VerifierOutputError(
                    "Verifier response contained multiple JSON objects; "
                    "exactly one is required.",
                    raw_reply=text,
                )
            position = end
        else:
            found_non_object_value = True
            position += 1
    if found_non_object_value:
        raise VerifierOutputError(
            "Verifier response contained a JSON value that was not an object.",
            raw_reply=text,
        )
    if not objects:
        raise VerifierOutputError(
            "Verifier response did not contain a JSON object.",
            raw_reply=text,
        )
    return objects[0]


def parse_verifier_reply(text: str) -> VerifierReply:
    payload = _extract_single_json_object(text)
    if "kind" not in payload and "type" in payload:
        raise VerifierOutputError(
            "Verifier response used 'type'; expected 'kind'.",
            raw_reply=text,
        )
    try:
        return VERIFIER_REPLY_ADAPTER.validate_python(payload)
    except ValidationError as error:
        raise VerifierOutputError(
            "Verifier response did not match the required schema: "
            f"{_schema_error(error)}.",
            raw_reply=text,
        ) from error


def _invalid_reply_reason(error: VerifierOutputError) -> str:
    raw_head = mask_text(error.raw_reply or "")[:300]
    return (
        f"Verifier response remained invalid after one retry: {error}. "
        f"PII-masked raw reply head (first 300 characters): {raw_head}"
    )


class VerifierAgent:
    """Ask the independent verifier using only the question and data profile."""

    def __init__(
        self,
        *,
        provider: Provider | None = None,
        verifier_model: str | None = None,
        prompt_file: Path = DEFAULT_PROMPT_FILE,
        models_file: Path = DEFAULT_MODELS_FILE,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        spend_file: Path = DEFAULT_SPEND_FILE,
    ) -> None:
        self.prompt_file = Path(prompt_file)
        self.models_file = Path(models_file)
        self.verifier_model = (
            verifier_model
            if verifier_model is not None
            else default_model(self.models_file)
        )
        self.provider = provider
        self.client = LLMClient(
            cache_dir=cache_dir,
            spend_file=spend_file,
            models_file=self.models_file,
        )
        gemini_provider = (
            provider
            if isinstance(provider, GeminiProvider)
            else self.client.provider_registry.get("gemini")
            if provider is None
            else None
        )
        if isinstance(gemini_provider, GeminiProvider):
            gemini_provider.max_retries = 0
        self.request_attempts = 0

    def _load_prompt(self) -> str:
        if not self.prompt_file.is_file():
            raise FileNotFoundError(
                f"Verifier system prompt is missing: {self.prompt_file}. "
                "Create a non-empty prompt file before running the verifier."
            )
        prompt = self.prompt_file.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"Verifier system prompt is empty: {self.prompt_file}.")
        return prompt

    def messages(
        self,
        question: str,
        dataset_profile: dict[str, object],
        cleaning_summary: list[str],
        *,
        retry_error: str | None = None,
    ) -> list[dict[str, str]]:
        payload = {
            "question": question,
            "profile": dataset_profile,
            "cleaning_summary": cleaning_summary,
        }
        messages = [{
            "role": "user",
            "content": (
                f"{self._load_prompt()}\n\n"
                f"{json.dumps(payload, ensure_ascii=False)}"
            ),
        }]
        if retry_error:
            messages.append({"role": "user", "content": retry_error})
        return messages

    def request(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[VerifierReply, float, int, int]:
        for retry_index in range(MAX_NETWORK_RETRIES + 1):
            self.request_attempts += 1
            try:
                completion: Completion = self.client.chat(
                    messages,
                    self.verifier_model,
                    provider=self.provider,
                    use_cache=False,
                )
                break
            except Exception as error:
                if not is_transient_verifier_error(error):
                    raise
                if retry_index == MAX_NETWORK_RETRIES:
                    raise
                time.sleep(NETWORK_RETRY_BACKOFF_SECONDS[retry_index])
        try:
            reply = parse_verifier_reply(completion.text)
        except VerifierOutputError as error:
            raise VerifierOutputError(
                str(error),
                cost_usd=completion.cost_usd,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
                raw_reply=error.raw_reply,
            ) from error
        return (
            reply,
            completion.cost_usd,
            completion.input_tokens,
            completion.output_tokens,
        )


@dataclass(frozen=True)
class VerificationRun:
    ledger: list[LedgerEntry]
    verifier_sql: str | None
    columns: list[str] | None
    rows: list[list[object]] | None
    failure_reason: str | None
    cleaned_data_sha256: str
    profile_sha256: str
    cleaning_log: list[dict[str, object]]
    verifier_model: str
    verifier_cost_usd: float
    input_tokens: int
    output_tokens: int
    verifier_latency_s: float
    verifier_attempts: int
    cacheable: bool


def _cleaned_fingerprint(
    cleaning: CleaningResult,
) -> tuple[str, list[dict[str, object]]]:
    parquet_path = cleaning.parquet_path
    cleaning_log = [
        entry.model_dump(mode="json")
        for entry in cleaning.logs
    ]
    fingerprint = hashlib.sha256()
    fingerprint.update(parquet_path.read_bytes())
    fingerprint.update(b"\0")
    fingerprint.update(json.dumps(
        cleaning_log,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8"))
    return fingerprint.hexdigest(), cleaning_log


def _profile_fingerprint(profile_payload: dict[str, object]) -> str:
    encoded = json.dumps(
        profile_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verifier_fingerprints(dataset_path: str | Path) -> tuple[str, str]:
    """Return hashes of the verifier-cleaned data and exact profile payload."""
    source = Path(dataset_path).resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Dataset path is not a file: {source}")
    dataset = load_table(source)
    with tempfile.TemporaryDirectory(prefix="auditlens-verifier-fingerprint-") as work_dir:
        cleaning = clean_table(dataset, "verifier", work_dir)
        data_fingerprint, _ = _cleaned_fingerprint(cleaning)
        profile_payload = profile(
            cleaning.dataframe,
            cleaning_logs=cleaning.logs,
            cleaning_enabled=True,
        ).model_dump(mode="json")
        profile_payload.pop("cleaning_summary")
        return data_fingerprint, _profile_fingerprint(profile_payload)


def cleaned_data_fingerprint(dataset_path: str | Path) -> str:
    """Hash the verifier-cleaned Parquet and its cleaning log without saving either."""
    return verifier_fingerprints(dataset_path)[0]


def _unverifiable_comparison(
    figures: Sequence[Figure],
    reason: str,
    *,
    verifier_sql: str | None = None,
    cleaning_flags: list[CleaningFlag] | None = None,
) -> Comparison:
    return Comparison(results=[
        ComparisonResult(
            status="UNVERIFIABLE",
            verifier_value=None,
            reason=reason,
            verifier_sql=verifier_sql,
            cleaning_flags_for_columns_used=cleaning_flags or [],
        )
        for _ in figures
    ])


def _comparison_from_outcome(
    outcome: SQLRunOutcome,
    figures: Sequence[Figure],
    rules: Rules,
    sql: str,
) -> Comparison:
    if outcome.rejection is not None:
        rejection = outcome.rejection
        return _unverifiable_comparison(
            figures,
            rejection.reason,
            verifier_sql=rejection.verifier_sql,
            cleaning_flags=rejection.cleaning_flags_for_columns_used,
        )
    if outcome.execution_error:
        return _unverifiable_comparison(
            figures,
            outcome.execution_error,
            verifier_sql=sql,
        )
    if outcome.failure_reason:
        return _unverifiable_comparison(
            figures,
            outcome.failure_reason,
            verifier_sql=sql,
        )
    columns = outcome.columns or []
    rows = outcome.rows or []
    if len(rows) > 1:
        return _unverifiable_comparison(
            figures,
            "list answers not supported yet",
            verifier_sql=sql,
        )
    if not rows:
        return _unverifiable_comparison(
            figures,
            "Verifier SQL returned no result rows.",
            verifier_sql=sql,
        )
    if len(columns) != len(figures):
        return _unverifiable_comparison(
            figures,
            "Verifier result column count does not match the analyst figure count; "
            "positional alignment is unavailable.",
            verifier_sql=sql,
        )

    results = []
    for figure, verifier_value in zip(figures, rows[0], strict=True):
        comparison = compare_values(
            figure.value,
            verifier_value,
            figure.unit,
            rules,
        )
        results.append(ComparisonResult(
            status=comparison.status,
            verifier_value=comparison.verifier_value,
            reason=comparison.reason,
            verifier_sql=sql,
            cleaning_flags_for_columns_used=[],
        ))
    return Comparison(results=results)


def _final_ledger(
    question_id: str,
    analyst_figures: Sequence[Figure],
    analyst_code: str,
    comparison: Comparison,
    *,
    cleaning_version: str,
    verifier_model: str,
    verifier_cost_usd: float,
    verifier_latency_s: float,
    verifier_attempts: int = 0,
) -> list[LedgerEntry]:
    return build_ledger_entries(
        question_id,
        analyst_figures,
        comparison,
        analyst_code,
        cleaning_version=cleaning_version,
        verifier_model=verifier_model,
        verifier_cost_usd=verifier_cost_usd,
        verifier_latency_s=verifier_latency_s,
        verifier_attempts=verifier_attempts,
    )


def ledger_from_cached_outcome(
    question_id: str,
    analyst_figures: Sequence[Figure],
    analyst_code: str,
    *,
    columns: list[str] | None,
    rows: list[list[object]] | None,
    verifier_sql: str | None,
    failure_reason: str | None,
    cleaning_version: str,
    verifier_model: str,
    verifier_cost_usd: float,
    verifier_latency_s: float,
    verifier_attempts: int = 0,
) -> list[LedgerEntry]:
    """Rebuild claim comparisons from cached SQL output without a model call."""
    figures = list(analyst_figures)
    if not figures:
        raise ValueError("At least one analyst figure is required for verification.")
    if failure_reason:
        comparison = _unverifiable_comparison(figures, failure_reason, verifier_sql=verifier_sql)
    else:
        comparison = _comparison_from_outcome(
            SQLRunOutcome(columns=columns, rows=rows),
            figures,
            load_rules(),
            verifier_sql or "",
        )
    return _final_ledger(
        question_id,
        figures,
        analyst_code,
        comparison,
        cleaning_version=cleaning_version,
        verifier_model=verifier_model,
        verifier_cost_usd=verifier_cost_usd,
        verifier_latency_s=verifier_latency_s,
        verifier_attempts=verifier_attempts,
    )


def verify_detailed(
    dataset_path: str | Path,
    question: str,
    analyst_figures: Sequence[Figure],
    *,
    analyst_code: str,
    question_id: str,
    verifier_model: str | None = None,
    provider: Provider | None = None,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
    models_file: Path = DEFAULT_MODELS_FILE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    spend_file: Path = DEFAULT_SPEND_FILE,
) -> VerificationRun:
    """Verify figures and return the SQL outcome without sending analyst output or code."""
    started = time.perf_counter()
    if not question.strip():
        raise ValueError("The verifier question must not be empty.")
    if not question_id.strip():
        raise ValueError("The verifier question_id must not be empty.")
    figures = list(analyst_figures)
    if not figures:
        raise ValueError("At least one analyst figure is required for verification.")

    source = Path(dataset_path).resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Dataset path is not a file: {source}")
    dataset = load_table(source)
    verifier = VerifierAgent(
        provider=provider,
        verifier_model=verifier_model,
        prompt_file=prompt_file,
        models_file=models_file,
        cache_dir=cache_dir,
        spend_file=spend_file,
    )
    rules = load_rules()
    total_cost = 0.0
    input_tokens = 0
    output_tokens = 0
    verifier_sql: str | None = None
    columns: list[str] | None = None
    rows: list[list[object]] | None = None
    failure_reason: str | None = None
    cacheable = False
    invalid_retries = 0
    execution_retries = 0
    retry_error: str | None = None

    with tempfile.TemporaryDirectory(prefix="auditlens-verifier-") as work_dir:
        cleaning = clean_table(dataset, "verifier", work_dir)
        dataset_profile = profile(
            cleaning.dataframe,
            cleaning_logs=cleaning.logs,
            cleaning_enabled=True,
        )
        profile_payload = dataset_profile.model_dump(mode="json")
        cleaning_summary = profile_payload.pop("cleaning_summary")
        profile_sha256 = _profile_fingerprint(profile_payload)
        parquet_path = cleaning.parquet_path
        cleaned_data_sha256, cleaning_log = _cleaned_fingerprint(cleaning)
        original_messages = verifier.messages(
            question,
            profile_payload,
            cleaning_summary,
        )

        for call_number in range(1, MAX_MODEL_CALLS + 1):
            messages = list(original_messages)
            if retry_error:
                messages.append({"role": "user", "content": retry_error})
            try:
                reply, call_cost, call_input_tokens, call_output_tokens = (
                    verifier.request(messages)
                )
                total_cost += call_cost
                input_tokens += call_input_tokens
                output_tokens += call_output_tokens
            except VerifierOutputError as error:
                total_cost += error.cost_usd
                input_tokens += error.input_tokens
                output_tokens += error.output_tokens
                if (
                    invalid_retries < MAX_INVALID_OUTPUT_RETRIES
                    and call_number < MAX_MODEL_CALLS
                ):
                    invalid_retries += 1
                    retry_error = f"Previous verifier response was invalid: {error}"
                    continue
                comparison = _unverifiable_comparison(
                    figures,
                    _invalid_reply_reason(error),
                )
                failure_reason = comparison.results[0].reason
                break
            except Exception as error:
                if not is_transient_verifier_error(error):
                    raise
                reason = (
                    f"Verifier infrastructure error after {MAX_NETWORK_RETRIES} retries "
                    f"({type(error).__name__}): {mask_text(str(error))[:200]}"
                )
                comparison = Comparison(results=[
                    ComparisonResult(
                        status="NOT_RUN",
                        verifier_value=None,
                        reason=reason,
                    )
                    for _ in figures
                ])
                failure_reason = reason
                break

            if isinstance(reply, (UnverifiableReply, RefusalReply)):
                comparison = _unverifiable_comparison(figures, reply.reason)
                failure_reason = reply.reason
                cacheable = True
                break

            verifier_sql = reply.sql
            outcome = run_sql(reply.sql, parquet_path, cleaning.logs)
            columns = outcome.columns
            rows = outcome.rows
            if outcome.execution_error:
                if (
                    execution_retries < MAX_EXECUTION_RETRIES
                    and call_number < MAX_MODEL_CALLS
                ):
                    execution_retries += 1
                    retry_error = (
                        f"Previous SQL execution error: {outcome.execution_error}"
                    )
                    continue
                comparison = _unverifiable_comparison(
                    figures,
                    outcome.execution_error,
                    verifier_sql=reply.sql,
                )
                failure_reason = outcome.execution_error
                break

            comparison = _comparison_from_outcome(
                outcome,
                figures,
                rules,
                reply.sql,
            )
            if outcome.rejection is not None:
                failure_reason = outcome.rejection.reason
            elif outcome.failure_reason:
                failure_reason = outcome.failure_reason
            else:
                cacheable = True
            break
        else:
            comparison = _unverifiable_comparison(
                figures,
                "Verifier exhausted its three-call limit without a usable result.",
            )
            failure_reason = comparison.results[0].reason

        latency_s = time.perf_counter() - started
        ledger = _final_ledger(
            question_id,
            figures,
            analyst_code,
            comparison,
            cleaning_version=CLEANING_VERSION,
            verifier_model=verifier.verifier_model,
            verifier_cost_usd=total_cost,
            verifier_latency_s=latency_s,
            verifier_attempts=verifier.request_attempts,
        )
        return VerificationRun(
            ledger=ledger,
            verifier_sql=verifier_sql,
            columns=columns,
            rows=rows,
            failure_reason=failure_reason,
            cleaned_data_sha256=cleaned_data_sha256,
            profile_sha256=profile_sha256,
            cleaning_log=cleaning_log,
            verifier_model=verifier.verifier_model,
            verifier_cost_usd=total_cost,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            verifier_latency_s=latency_s,
            verifier_attempts=verifier.request_attempts,
            cacheable=cacheable,
        )


def verify(
    dataset_path: str | Path,
    question: str,
    analyst_figures: Sequence[Figure],
    *,
    analyst_code: str,
    question_id: str,
    verifier_model: str | None = None,
    provider: Provider | None = None,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
    models_file: Path = DEFAULT_MODELS_FILE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    spend_file: Path = DEFAULT_SPEND_FILE,
) -> list[LedgerEntry]:
    """Verify analyst figures without sending analyst output or code to the verifier."""
    return verify_detailed(
        dataset_path,
        question,
        analyst_figures,
        analyst_code=analyst_code,
        question_id=question_id,
        verifier_model=verifier_model,
        provider=provider,
        prompt_file=prompt_file,
        models_file=models_file,
        cache_dir=cache_dir,
        spend_file=spend_file,
    ).ledger
