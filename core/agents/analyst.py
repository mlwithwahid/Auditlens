"""Profile datasets, request analysis code, and run it in the Docker sandbox."""

import json
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from core.cleaning import CleaningLog, CleaningResult, clean_table
from core.ingest import load_table, profile, save_working_copy
from core.llm import FakeProvider, GeminiProvider, Provider
from core.llm.client import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODELS_FILE,
    DEFAULT_SPEND_FILE,
    LLMClient,
    load_api_key,
)
from core.sandbox.ast_check import check_code
from core.sandbox.runner import SandboxResult, run_code

DEFAULT_PROMPT_FILE = Path(__file__).with_name("prompts") / "analyst_system.txt"
MAX_AGENT_RETRIES = 2


class CodeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["code"]
    code: str = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)


class RefusalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["refusal"]
    message: str = Field(min_length=1)


class ClarifyingQuestionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["clarifying_question"]
    question: str = Field(min_length=1)


ModelResponse = Annotated[
    CodeResponse | RefusalResponse | ClarifyingQuestionResponse,
    Field(discriminator="type"),
]
MODEL_RESPONSE_ADAPTER = TypeAdapter(ModelResponse)


class Figure(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    label: str = Field(min_length=1)
    value: int | float | str
    unit: str


class SandboxFiguresResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    figures: list[Figure]


FIGURES_ADAPTER = TypeAdapter(SandboxFiguresResponse)


class AnalystResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["completed"] = "completed"
    code: str
    assumptions: list[str]
    figures: list[Figure]


class AnalystOutputError(ValueError):
    """Raised when a model or sandbox response does not match its required schema."""


class AnalystExecutionError(RuntimeError):
    """Raised when analysis code still fails after the allowed retries."""


def _default_gemini_model(models_file: Path) -> str:
    with models_file.open("r", encoding="utf-8") as source:
        document = yaml.safe_load(source)

    models = document.get("models") if isinstance(document, dict) else None
    if not isinstance(models, dict):
        raise ValueError(f"No models mapping found in {models_file}.")

    defaults = [
        name
        for name, config in models.items()
        if isinstance(config, dict)
        and config.get("provider") == "gemini"
        and config.get("default") is True
    ]
    if len(defaults) != 1:
        raise ValueError(
            f"Expected exactly one default Gemini model in {models_file}; found {len(defaults)}."
        )
    return str(defaults[0])


def _schema_error(error: ValidationError) -> str:
    issues = [
        f"{'.'.join(str(part) for part in issue['loc']) or '<root>'} ({issue['type']})"
        for issue in error.errors(include_input=False)
    ]
    return ", ".join(issues)


def _parse_model_response(text: str) -> ModelResponse:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise AnalystOutputError("Model response was not valid JSON.") from error

    try:
        return MODEL_RESPONSE_ADAPTER.validate_python(payload)
    except ValidationError as error:
        raise AnalystOutputError(
            f"Model response did not match the required schema: {_schema_error(error)}."
        ) from error


def _parse_figures(text: str) -> list[Figure]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise AnalystOutputError("Sandbox stdout was not valid JSON.") from error

    try:
        return FIGURES_ADAPTER.validate_python(payload)
    except ValidationError as error:
        raise AnalystOutputError(
            f"Sandbox JSON did not match the required figure schema: {_schema_error(error)}."
        ) from error


def _sandbox_error(result: SandboxResult) -> str:
    if result.timed_out:
        return "Sandbox execution timed out."
    if not result.ok:
        return f"Sandbox execution failed with exit code {result.exit_code}."
    if result.truncated:
        return "Sandbox output was truncated."
    return ""


class AnalystAgent:
    """Use only the masked profile as model input and execute code in Docker."""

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
        self.model = _default_gemini_model(self.models_file)
        self.provider = provider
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
                f"Analyst system prompt is missing: {self.prompt_file}. "
                "Create a non-empty prompt file before running the analyst."
            )
        prompt = self.prompt_file.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"Analyst system prompt is empty: {self.prompt_file}.")
        return prompt

    def run(self, dataset_file: str | Path, question: str, *, clean: bool = True) -> (
        AnalystResult | RefusalResponse | ClarifyingQuestionResponse
    ):
        prompt = self._load_prompt()
        if not question.strip():
            raise ValueError("The analyst question must not be empty.")

        source = Path(dataset_file).resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"Dataset path is not a file: {source}")
        dataset = load_table(source)
        if clean:
            with tempfile.TemporaryDirectory(prefix="auditlens-cleaning-") as work_dir:
                cleaning = clean_table(dataset, "analyst", work_dir)
                return self._run_dataset(
                    source,
                    question,
                    cleaning.dataframe,
                    cleaning.logs,
                    cleaning.parquet_path,
                    prompt,
                    cleaning_enabled=True,
                )
        return self._run_dataset(
            source,
            question,
            dataset,
            [],
            None,
            prompt,
            cleaning_enabled=False,
        )

    def run_cleaned(
        self,
        dataset_file: str | Path,
        question: str,
        cleaning: CleaningResult,
    ) -> AnalystResult | RefusalResponse | ClarifyingQuestionResponse:
        """Analyze a caller-cleaned dataset without repeating ingestion or cleaning."""
        prompt = self._load_prompt()
        if not question.strip():
            raise ValueError("The analyst question must not be empty.")
        source = Path(dataset_file).resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"Dataset path is not a file: {source}")
        return self._run_dataset(
            source,
            question,
            cleaning.dataframe,
            cleaning.logs,
            cleaning.parquet_path,
            prompt,
            cleaning_enabled=True,
        )

    def _run_dataset(
        self,
        source: Path,
        question: str,
        dataset: pd.DataFrame,
        cleaning_logs: list[CleaningLog],
        working_copy: Path | None,
        prompt: str,
        *,
        cleaning_enabled: bool,
    ) -> AnalystResult | RefusalResponse | ClarifyingQuestionResponse:
        masked_profile = profile(
            dataset,
            cleaning_logs=cleaning_logs,
            cleaning_enabled=cleaning_enabled,
        ).model_dump(mode="json")
        payload = {
            "question": question,
            "profile": masked_profile,
            "source_file_name": source.name,
            "dataset_path": "/data/table.parquet",
        }
        messages = [
            {
                "role": "user",
                "content": f"{prompt}\n\n{json.dumps(payload, ensure_ascii=False)}",
            }
        ]
        last_error = ""

        for attempt in range(MAX_AGENT_RETRIES + 1):
            current_messages = list(messages)
            if last_error:
                current_messages.append({
                    "role": "user",
                    "content": f"Attempt {attempt} failed: {last_error}",
                })

            completion = self.client.chat(
                current_messages,
                self.model,
                provider=self.provider,
            )
            try:
                response = _parse_model_response(completion.text)
            except AnalystOutputError as error:
                last_error = str(error)
                continue

            if isinstance(response, (RefusalResponse, ClarifyingQuestionResponse)):
                return response

            violations = check_code(response.code)
            if violations:
                last_error = "Code rejected by the sandbox AST check: " + "; ".join(violations)
                continue

            try:
                figures = self._run_in_sandbox(
                    response.code,
                    working_copy if working_copy is not None else dataset,
                )
            except AnalystOutputError as error:
                last_error = str(error)
                continue

            return AnalystResult(
                code=response.code,
                assumptions=response.assumptions,
                figures=figures,
            )

        raise AnalystExecutionError(
            f"Analyst could not produce valid results after {MAX_AGENT_RETRIES} retries. "
            f"Last error: {last_error}"
        )

    @staticmethod
    def _run_in_sandbox(code: str, dataset: pd.DataFrame | Path) -> list[Figure]:
        sandbox_code = (
            "import pandas as pd\n"
            "df = pd.read_parquet('/data/table.parquet')\n"
            f"{code}"
        )
        if isinstance(dataset, Path):
            working_copy = dataset.resolve(strict=True)
            if not working_copy.is_file():
                raise ValueError("Analyst working copy is not a file.")
            result = run_code(sandbox_code, working_copy.parent)
        else:
            with tempfile.TemporaryDirectory(prefix="auditlens-analyst-data-") as data_dir_name:
                working_copy = save_working_copy(dataset, "analyst", data_dir_name)
                result = run_code(sandbox_code, working_copy.parent)

        error = _sandbox_error(result)
        if error:
            raise AnalystOutputError(error)
        return _parse_figures(result.stdout).figures
