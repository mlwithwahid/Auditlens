"""Generate independent verifier SQL and build claim-ledger entries."""

import json
import tempfile
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from core.agents import Figure
from core.cleaning import CLEANING_VERSION, clean_table
from core.ingest import load_table, profile
from core.llm import (
    Completion,
    LLMClient,
    Provider,
    default_model,
)
from core.llm.client import DEFAULT_CACHE_DIR, DEFAULT_MODELS_FILE, DEFAULT_SPEND_FILE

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


class VerifierOutputError(ValueError):
    """Raised when a verifier response is not valid JSON matching its schema."""

    def __init__(self, message: str, *, cost_usd: float = 0.0) -> None:
        super().__init__(message)
        self.cost_usd = cost_usd


def _schema_error(error: ValidationError) -> str:
    issues = [
        f"{'.'.join(str(part) for part in issue['loc']) or '<root>'} ({issue['type']})"
        for issue in error.errors(include_input=False)
    ]
    return ", ".join(issues)


def parse_verifier_reply(text: str) -> VerifierReply:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise VerifierOutputError("Verifier response was not valid JSON.") from error
    try:
        return VERIFIER_REPLY_ADAPTER.validate_python(payload)
    except ValidationError as error:
        raise VerifierOutputError(
            "Verifier response did not match the required schema: "
            f"{_schema_error(error)}."
        ) from error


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

    def request(self, messages: list[dict[str, str]]) -> tuple[VerifierReply, float]:
        completion: Completion = self.client.chat(
            messages,
            self.verifier_model,
            provider=self.provider,
        )
        try:
            reply = parse_verifier_reply(completion.text)
        except VerifierOutputError as error:
            raise VerifierOutputError(
                str(error),
                cost_usd=completion.cost_usd,
            ) from error
        return reply, completion.cost_usd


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
) -> list[LedgerEntry]:
    return build_ledger_entries(
        question_id,
        analyst_figures,
        comparison,
        analyst_code,
        cleaning_version=cleaning_version,
        verifier_model=verifier_model,
        verifier_cost_usd=verifier_cost_usd,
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
        parquet_path = cleaning.parquet_path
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
                reply, call_cost = verifier.request(messages)
                total_cost += call_cost
            except VerifierOutputError as error:
                total_cost += error.cost_usd
                if (
                    invalid_retries < MAX_INVALID_OUTPUT_RETRIES
                    and call_number < MAX_MODEL_CALLS
                ):
                    invalid_retries += 1
                    retry_error = f"Previous verifier response was invalid: {error}"
                    continue
                comparison = _unverifiable_comparison(
                    figures,
                    f"Verifier response remained invalid after one retry: {error}",
                )
                break

            if isinstance(reply, (UnverifiableReply, RefusalReply)):
                comparison = _unverifiable_comparison(figures, reply.reason)
                break

            outcome = run_sql(reply.sql, parquet_path, cleaning.logs)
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
                break

            comparison = _comparison_from_outcome(
                outcome,
                figures,
                rules,
                reply.sql,
            )
            break
        else:
            comparison = _unverifiable_comparison(
                figures,
                "Verifier exhausted its three-call limit without a usable result.",
            )

        return _final_ledger(
            question_id,
            figures,
            analyst_code,
            comparison,
            cleaning_version=CLEANING_VERSION,
            verifier_model=verifier.verifier_model,
            verifier_cost_usd=total_cost,
        )
