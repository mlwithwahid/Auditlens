"""Answer benchmark questions directly from a bounded, masked dataset sample."""

import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from core.agents import (
    AnalystResult,
    ClarifyingQuestionResponse,
    Figure,
    RefusalResponse,
)
from core.cleaning import clean_table
from core.ingest import load_table, mask_text, profile
from core.llm import FakeProvider, GeminiProvider, Provider
from core.llm.client import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODELS_FILE,
    DEFAULT_SPEND_FILE,
    LLMClient,
    default_model,
    load_api_key,
)

DEFAULT_PROMPT_FILE = Path(__file__).with_name("prompts") / "single_shot_system.txt"
MAX_SAMPLE_ROWS = 200
MIN_SAMPLE_ROWS = 20
MAX_INPUT_TOKEN_ESTIMATE = 20_000
BYTES_PER_ESTIMATED_TOKEN = 3
MAX_INPUT_BYTES = MAX_INPUT_TOKEN_ESTIMATE * BYTES_PER_ESTIMATED_TOKEN


class SingleShotAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["completed"]
    figures: list[Figure]
    assumptions: list[str]


class BaselineOutputError(ValueError):
    """Raised when a single-shot response does not match the required JSON contract."""


SingleShotResponse = Annotated[
    SingleShotAnswer | RefusalResponse | ClarifyingQuestionResponse,
    Field(discriminator="type"),
]
SINGLE_SHOT_RESPONSE_ADAPTER = TypeAdapter(SingleShotResponse)
FENCED_JSON_PATTERN = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class SingleShotRun:
    response: AnalystResult | RefusalResponse | ClarifyingQuestionResponse
    rows_included: int
    total_rows: int
    sample_truncated: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_seconds: float


def _extract_json_object(text: str) -> object:
    content = text.strip()
    if content.startswith("```") or content.endswith("```"):
        match = FENCED_JSON_PATTERN.fullmatch(content)
        if match is None:
            raise BaselineOutputError("Model response did not contain one fenced JSON object.")
        content = match.group(1).strip()
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise BaselineOutputError("Model response was not valid JSON.") from error
    if not isinstance(payload, dict):
        raise BaselineOutputError("Model response must be one JSON object.")
    return payload


def _parse_response(
    text: str,
) -> SingleShotAnswer | RefusalResponse | ClarifyingQuestionResponse:
    payload = _extract_json_object(text)
    try:
        return SINGLE_SHOT_RESPONSE_ADAPTER.validate_python(payload)
    except ValidationError as error:
        issues = [
            f"{'.'.join(str(part) for part in issue['loc']) or '<root>'} "
            f"({issue['type']})"
            for issue in error.errors(include_input=False)
        ]
        raise BaselineOutputError(
            "Model response did not match the required schema: "
            + ", ".join(issues)
            + "."
        ) from error


def _mask_sample(dataframe: pd.DataFrame) -> pd.DataFrame:
    masked = dataframe.copy()
    masked.columns = [mask_text(str(column)) for column in dataframe.columns]
    for column in masked.columns:
        masked[column] = masked[column].map(
            lambda value: mask_text(value) if isinstance(value, str) else value
        )
    return masked


def _build_messages(
    prompt: str,
    question: str,
    dataset_profile: dict[str, object],
    sample_csv: str,
    *,
    rows_included: int,
    total_rows: int,
) -> list[dict[str, str]]:
    payload = {
        "question": question,
        "profile": dataset_profile,
        "sample_csv": sample_csv,
        "rows_included": rows_included,
        "total_rows": total_rows,
        "sample_truncated": rows_included < total_rows,
    }
    content = f"{prompt}\n\n{json.dumps(payload, ensure_ascii=False)}"
    if len(content.encode("utf-8")) > MAX_INPUT_BYTES:
        raise ValueError(
            "The single-shot prompt, question, profile, and minimum sample exceed "
            f"the {MAX_INPUT_TOKEN_ESTIMATE:,}-token estimated input cap."
        )
    return [{"role": "user", "content": content}]


def _bounded_messages(
    prompt: str,
    question: str,
    dataframe: pd.DataFrame,
    dataset_profile: dict[str, object],
) -> tuple[list[dict[str, str]], int, int, bool]:
    total_rows = len(dataframe)
    max_rows = min(MAX_SAMPLE_ROWS, total_rows)
    masked = _mask_sample(dataframe)
    minimum_rows = min(MIN_SAMPLE_ROWS, total_rows)

    for rows_included in range(max_rows, minimum_rows - 1, -1):
        sample_csv = masked.head(rows_included).to_csv(index=False, lineterminator="\n")
        try:
            messages = _build_messages(
                prompt,
                question,
                dataset_profile,
                sample_csv,
                rows_included=rows_included,
                total_rows=total_rows,
            )
        except ValueError:
            continue
        return messages, rows_included, total_rows, rows_included < total_rows

    if total_rows < MIN_SAMPLE_ROWS:
        sample_csv = masked.head(max_rows).to_csv(index=False, lineterminator="\n")
        try:
            messages = _build_messages(
                prompt,
                question,
                dataset_profile,
                sample_csv,
                rows_included=max_rows,
                total_rows=total_rows,
            )
        except ValueError as error:
            raise ValueError(
                "The single-shot input exceeds its estimated token cap even with "
                "the full dataset sample."
            ) from error
        return messages, max_rows, total_rows, False

    raise ValueError(
        f"Fewer than {MIN_SAMPLE_ROWS} rows fit within the single-shot input budget "
        f"of about {MAX_INPUT_TOKEN_ESTIMATE:,} tokens."
    )


class SingleShotAgent:
    """Call the configured LLM once per valid response without code or a sandbox."""

    def __init__(
        self,
        *,
        provider: Provider | None = None,
        prompt_file: Path = DEFAULT_PROMPT_FILE,
        models_file: Path = DEFAULT_MODELS_FILE,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        spend_file: Path = DEFAULT_SPEND_FILE,
    ) -> None:
        self.prompt_file = Path(prompt_file)
        self.models_file = Path(models_file)
        self.model = default_model(self.models_file)
        self.provider = provider
        self.last_sample: tuple[int, int, bool] | None = None
        self.client = LLMClient(
            cache_dir=cache_dir,
            spend_file=spend_file,
            models_file=self.models_file,
            provider_registry={
                "fake": FakeProvider(),
                "gemini": GeminiProvider(
                    api_key_loader=lambda: load_api_key("gemini"),
                    models_file=self.models_file,
                ),
            },
        )

    def _load_prompt(self) -> str:
        if not self.prompt_file.is_file():
            raise FileNotFoundError(
                f"Single-shot system prompt is missing: {self.prompt_file}. "
                "Create a non-empty prompt file before running the baseline."
            )
        prompt = self.prompt_file.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"Single-shot system prompt is empty: {self.prompt_file}.")
        return prompt

    def run(self, dataset_file: str | Path, question: str) -> SingleShotRun:
        self.last_sample = None
        prompt = self._load_prompt()
        if not question.strip():
            raise ValueError("The single-shot question must not be empty.")
        source = Path(dataset_file).resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"Dataset path is not a file: {source}")

        started = time.perf_counter()
        dataset = load_table(source)
        with tempfile.TemporaryDirectory(prefix="auditlens-single-shot-") as work_dir:
            cleaning = clean_table(dataset, "single-shot", work_dir)
            dataset_profile = profile(
                cleaning.dataframe,
                cleaning_logs=cleaning.logs,
                cleaning_enabled=True,
            ).model_dump(mode="json")
            messages, rows_included, total_rows, sample_truncated = _bounded_messages(
                prompt,
                question,
                cleaning.dataframe,
                dataset_profile,
            )
            self.last_sample = (rows_included, total_rows, sample_truncated)

            last_error: str | None = None
            input_tokens = 0
            output_tokens = 0
            cost_usd = 0.0
            for _attempt in range(2):
                current_messages = list(messages)
                if last_error is not None:
                    used_bytes = sum(
                        len(message["content"].encode("utf-8"))
                        for message in current_messages
                    )
                    available_bytes = MAX_INPUT_BYTES - used_bytes
                    if available_bytes <= len("Previous response was invalid: \n"):
                        break
                    retry_detail = f"Previous response was invalid: {last_error}"
                    while len(retry_detail.encode("utf-8")) > available_bytes:
                        retry_detail = retry_detail[:-1]
                    current_messages.append({
                        "role": "user",
                        "content": retry_detail,
                    })
                completion = self.client.chat(
                    current_messages,
                    self.model,
                    provider=self.provider,
                )
                input_tokens += completion.input_tokens
                output_tokens += completion.output_tokens
                cost_usd += completion.cost_usd
                try:
                    parsed = _parse_response(completion.text)
                except BaselineOutputError as error:
                    last_error = str(error)
                    continue
                if isinstance(parsed, SingleShotAnswer):
                    response: AnalystResult | RefusalResponse | ClarifyingQuestionResponse = (
                        AnalystResult(
                            code="",
                            assumptions=parsed.assumptions,
                            figures=parsed.figures,
                        )
                    )
                else:
                    response = parsed
                return SingleShotRun(
                    response=response,
                    rows_included=rows_included,
                    total_rows=total_rows,
                    sample_truncated=sample_truncated,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                    latency_seconds=time.perf_counter() - started,
                )
        raise BaselineOutputError(
            f"Single-shot model response remained invalid after one retry: {last_error}"
        )
