"""Strict, model-free contracts for verifier inputs and claims."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

VerificationStatus = Literal["VERIFIED", "MISMATCH", "UNVERIFIABLE", "NOT_RUN"]
ClaimValue = int | float | str
DEFAULT_RULES_FILE = Path(__file__).with_name("rules.yaml")


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    money_and_ratios_relative_tolerance: float = Field(ge=0)
    percent_absolute_tolerance: float = Field(ge=0)
    statuses: dict[VerificationStatus, str]

    @model_validator(mode="before")
    @classmethod
    def reject_obsolete_rules(cls, value: object) -> object:
        if isinstance(value, dict):
            obsolete = [key for key in ("counts", "text_compare") if key in value]
            if obsolete:
                raise ValueError(
                    "Delete these obsolete lines from core/verify/rules.yaml: "
                    f"{', '.join(obsolete)}."
                )
        if isinstance(value, dict) and "single_figure_questions_only" in value:
            raise ValueError(
                "Remove the single_figure_questions_only line from "
                "core/verify/rules.yaml; multi-figure claims are supported."
            )
        return value

    @model_validator(mode="after")
    def require_all_status_descriptions(self) -> "Rules":
        required = {"VERIFIED", "MISMATCH", "UNVERIFIABLE"}
        if set(self.statuses) != required:
            raise ValueError(
                "statuses must define exactly VERIFIED, MISMATCH, and UNVERIFIABLE."
            )
        if any(not description.strip() for description in self.statuses.values()):
            raise ValueError("Each status description must be non-empty.")
        return self


class SQLReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["sql"]
    sql: str = Field(min_length=1)


class UnverifiableReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["unverifiable"]
    reason: str = Field(min_length=1)


class RefusalReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["refusal"]
    reason: str = Field(min_length=1)


VerifierReply = Annotated[
    SQLReply | UnverifiableReply | RefusalReply,
    Field(discriminator="kind"),
]
VERIFIER_REPLY_ADAPTER = TypeAdapter(VerifierReply)


class CleaningFlag(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    column: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    failed_to_parse_count: int = Field(ge=0)
    failed_to_parse_share: float = Field(ge=0, le=1)


class ComparisonResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    status: VerificationStatus
    verifier_value: ClaimValue | None
    reason: str = Field(min_length=1)
    verifier_sql: str | None = None
    cleaning_flags_for_columns_used: list[CleaningFlag] = Field(default_factory=list)


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    results: list[ComparisonResult]


class LedgerEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    claim_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    analyst_value: ClaimValue
    verifier_value: ClaimValue | None
    status: VerificationStatus
    reason: str = Field(min_length=1)
    analyst_code_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    verifier_sql: str | None
    cleaning_flags_for_columns_used: list[CleaningFlag]
    cleaning_version: str = Field(min_length=1)
    verifier_model: str = Field(min_length=1)
    verifier_attempts: int = Field(default=0, ge=0)
    verifier_cost_usd: float = Field(ge=0)
    verifier_latency_s: float = Field(ge=0)


def load_rules(path: Path = DEFAULT_RULES_FILE) -> Rules:
    """Load and validate the user-authored verifier rules YAML."""
    rules_path = Path(path)
    if not rules_path.is_file():
        raise FileNotFoundError(f"Verifier rules file is missing: {rules_path}")

    try:
        payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Verifier rules YAML is invalid: {rules_path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Verifier rules must be a YAML mapping: {rules_path}")

    try:
        return Rules.model_validate(payload)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or '<root>'}: "
            f"{issue['msg']}"
            for issue in error.errors(include_input=False)
        )
        raise ValueError(f"Verifier rules are invalid in {rules_path}: {details}") from error
