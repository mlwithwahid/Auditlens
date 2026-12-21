"""Orchestrate cleaning, isolated analysis, and independent claim verification."""

import json
import logging
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.agents import (
    AnalystAgent,
    ClarifyingQuestionResponse,
    Figure,
    RefusalResponse,
)
from core.cleaning import CleaningResult, clean_table, cleaning_summary
from core.ingest import load_table
from core.llm.client import DEFAULT_MODELS_FILE, default_model
from core.llm.types import Provider
from core.verify import LedgerEntry, verify

logger = logging.getLogger("auditlens.service")
DEFAULT_UPLOAD_WORK_DIR = Path("data/cache/service")


class AnalysisLedgerEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    label: str
    status: Literal["VERIFIED", "MISMATCH", "UNVERIFIABLE", "NOT_RUN"]
    verifier_sql: str | None
    verifier_value: int | float | str | None
    reason: str


class AnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    reply_type: Literal["answer", "refusal", "clarification"]
    message: str | None = None
    figures: list[Figure] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    ledger_entries: list[AnalysisLedgerEntry] = Field(default_factory=list)
    cleaning_summary: list[str]
    flagged_columns: list[str]
    cost_usd: float = Field(ge=0)
    latency_seconds: float = Field(ge=0)
    models_used: list[str]


def _read_spend(spend_file: Path) -> float:
    if not spend_file.exists():
        return 0.0
    payload = json.loads(spend_file.read_text(encoding="utf-8"))
    total = payload.get("total_usd")
    if not isinstance(total, (int, float)) or isinstance(total, bool) or total < 0:
        raise ValueError("Spend file has an invalid total_usd value.")
    return float(total)


def _ledger_entry(entry: LedgerEntry) -> AnalysisLedgerEntry:
    return AnalysisLedgerEntry(
        label=entry.label,
        status=entry.status,
        verifier_sql=entry.verifier_sql,
        verifier_value=entry.verifier_value,
        reason=(
            "Verification infrastructure failed; this figure was not verified."
            if entry.status == "NOT_RUN"
            else entry.reason
        ),
    )


def _not_run_entries(figures: list[Figure]) -> list[AnalysisLedgerEntry]:
    return [
        AnalysisLedgerEntry(
            label=figure.label,
            status="NOT_RUN",
            verifier_sql=None,
            verifier_value=None,
            reason="Verification infrastructure failed; this figure was not verified.",
        )
        for figure in figures
    ]


def analyze(
    dataset_path: str | Path,
    question: str,
    *,
    provider: Provider | None = None,
    analyst_prompt_file: Path | None = None,
    verifier_prompt_file: Path | None = None,
    models_file: Path | None = None,
    cache_dir: Path | None = None,
    spend_file: Path | None = None,
    work_dir: Path | None = None,
) -> AnalysisResult:
    """Clean a dataset, analyze it in Docker, and independently verify each figure."""
    if not question.strip():
        raise ValueError("The analysis question must not be empty.")

    started = time.perf_counter()
    source = Path(dataset_path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Dataset path is not a file.")
    selected_spend_file = Path(spend_file) if spend_file else Path("data/spend.json")
    selected_work_dir = Path(work_dir) if work_dir else DEFAULT_UPLOAD_WORK_DIR
    selected_work_dir.mkdir(parents=True, exist_ok=True)
    before_spend = _read_spend(selected_spend_file)
    analyst_options: dict[str, object] = {"provider": provider}
    if analyst_prompt_file is not None:
        analyst_options["prompt_file"] = analyst_prompt_file
    if models_file is not None:
        analyst_options["models_file"] = models_file
    if cache_dir is not None:
        analyst_options["cache_dir"] = cache_dir
    analyst_options["spend_file"] = selected_spend_file
    analyst = AnalystAgent(**analyst_options)

    dataset = load_table(source)
    with tempfile.TemporaryDirectory(prefix="auditlens-service-", dir=selected_work_dir) as temp:
        cleaning: CleaningResult = clean_table(dataset, "analyst", temp)
        cleaning_notes = cleaning_summary(cleaning.logs)
        flagged_columns = list(dict.fromkeys(
            entry.column for entry in cleaning.logs if entry.flagged
        ))
        analyst_result = analyst.run_cleaned(source, question, cleaning)

        if isinstance(analyst_result, RefusalResponse):
            reply_type: Literal["answer", "refusal", "clarification"] = "refusal"
            figures: list[Figure] = []
            assumptions: list[str] = []
            ledger_entries: list[AnalysisLedgerEntry] = []
            message = analyst_result.message
            models_used = [analyst.model]
        elif isinstance(analyst_result, ClarifyingQuestionResponse):
            reply_type = "clarification"
            figures = []
            assumptions = []
            ledger_entries = []
            message = analyst_result.question
            models_used = [analyst.model]
        else:
            reply_type = "answer"
            figures = analyst_result.figures
            assumptions = analyst_result.assumptions
            message = None
            models_used = [analyst.model]
            verifier_options: dict[str, object] = {
                "analyst_code": analyst_result.code,
                "question_id": uuid.uuid4().hex,
                "provider": provider,
                "spend_file": selected_spend_file,
            }
            if verifier_prompt_file is not None:
                verifier_options["prompt_file"] = verifier_prompt_file
            if models_file is not None:
                verifier_options["models_file"] = models_file
            if cache_dir is not None:
                verifier_options["cache_dir"] = cache_dir
            try:
                verified = verify(source, question, figures, **verifier_options)
                ledger_entries = [_ledger_entry(entry) for entry in verified]
                models_used.append(
                    verified[0].verifier_model
                    if verified
                    else default_model(models_file or DEFAULT_MODELS_FILE)
                )
            except Exception as error:
                logger.error("verification_failed error_type=%s", type(error).__name__)
                ledger_entries = _not_run_entries(figures)
                models_used.append(default_model(models_file or DEFAULT_MODELS_FILE))

    after_spend = _read_spend(selected_spend_file)
    return AnalysisResult(
        reply_type=reply_type,
        message=message,
        figures=figures,
        assumptions=assumptions,
        ledger_entries=ledger_entries,
        cleaning_summary=cleaning_notes,
        flagged_columns=flagged_columns,
        cost_usd=max(0.0, after_spend - before_spend),
        latency_seconds=time.perf_counter() - started,
        models_used=list(dict.fromkeys(models_used)),
    )
