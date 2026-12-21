"""Build deterministic, multi-figure claim ledger entries."""

import hashlib
from collections.abc import Sequence

from core.agents import Figure

from .models import Comparison, LedgerEntry


def build_ledger_entries(
    question_id: str,
    analyst_figures: Sequence[Figure],
    comparison: Comparison,
    analyst_code: str,
    *,
    cleaning_version: str,
    verifier_model: str,
    verifier_cost_usd: float,
    verifier_attempts: int = 0,
    verifier_latency_s: float = 0.0,
) -> list[LedgerEntry]:
    """Create one ledger entry per figure, aligned by list position."""
    if len(analyst_figures) != len(comparison.results):
        raise ValueError(
            "The number of comparison results must match the number of analyst figures."
        )

    code_hash = hashlib.sha256(analyst_code.encode("utf-8")).hexdigest()
    entries = []
    for index, (figure, result) in enumerate(
        zip(analyst_figures, comparison.results, strict=True)
    ):
        claim_seed = f"{question_id}\0{index}\0{figure.label}"
        claim_id = hashlib.sha256(claim_seed.encode("utf-8")).hexdigest()
        entries.append(LedgerEntry(
            claim_id=claim_id,
            question_id=question_id,
            label=figure.label,
            analyst_value=figure.value,
            verifier_value=result.verifier_value,
            status=result.status,
            reason=result.reason,
            analyst_code_hash=code_hash,
            verifier_sql=result.verifier_sql,
            cleaning_flags_for_columns_used=result.cleaning_flags_for_columns_used,
            cleaning_version=cleaning_version,
            verifier_model=verifier_model,
            verifier_attempts=verifier_attempts,
            verifier_cost_usd=verifier_cost_usd,
            verifier_latency_s=verifier_latency_s,
        ))
    return entries
