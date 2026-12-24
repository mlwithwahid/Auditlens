import json

import pytest

from scripts.ablation_report import _pool_runs, _summarize_setup


def _saved_run(tmp_path, verification_status="MISMATCH"):
    source_path = tmp_path / "run.json"
    records = [
        {
            "id": "q_wrong",
            "status": "wrong_answer",
            "got": 9,
            "figures": [{"label": "total", "value": 9, "unit": "count"}],
            "cost": 0.01,
            "latency": 1.0,
            "latency_unit": "seconds",
        },
        {
            "id": "q_correct",
            "status": "correct",
            "got": 10,
            "figures": [{"label": "total", "value": 10, "unit": "count"}],
            "cost": 0.02,
            "latency": 2.0,
            "latency_unit": "seconds",
        },
        {
            "id": "q_loud",
            "status": "provider_error",
            "got": None,
            "figures": [],
            "cost": 0.0,
            "latency": 0.0,
            "latency_unit": "seconds",
        },
        {
            "id": "q_refused",
            "status": "wrongly_refused",
            "got": "refusal",
            "figures": [],
            "refusal_message": "Cannot answer.",
            "cost": 0.0,
            "latency": 0.5,
            "latency_unit": "seconds",
        },
    ]
    payload = {
        "mode": "analyst",
        "run_kind": "full",
        "dry_run": False,
        "complete": True,
        "results": records,
    }
    source_path.write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "run.verification.json").write_text(json.dumps({
        "source_results_file": source_path.name,
        "mode": "analyst",
        "dry_run": False,
        "results": [
            {
                "id": "q_wrong",
                "question_verification_status": verification_status,
                "added_cost_usd": 0.003,
                "added_latency_s": 0.25,
            },
            {
                "id": "q_correct",
                "question_verification_status": "VERIFIED",
                "added_cost_usd": 0.004,
                "added_latency_s": 0.5,
            },
        ],
    }), encoding="utf-8")
    run = (1.0, source_path, payload)
    return source_path, payload, run


def test_silent_rate_arithmetic_on_hand_made_results(tmp_path):
    _, _, run = _saved_run(tmp_path)
    pooled = _pool_runs([run])

    metrics = _summarize_setup(
        pooled,
        expected_behavior_ids={"q_refused"},
        with_verifier=False,
    )

    assert metrics["silent_wrong"] == 1
    assert metrics["answered"] == 2
    assert metrics["wrong"] == 1
    assert metrics["loud_failures"] == 1
    assert metrics["wrongly_refused"] == 1
    assert metrics["distinct_questions"] == 4
    assert metrics["distinct_pairs"] == 4


@pytest.mark.parametrize(
    ("verification_status", "expected_silent"),
    [("VERIFIED", 1), ("MISMATCH", 0), ("NOT_RUN", 0)],
)
def test_verified_run_counts_only_verified_wrong_as_silent(
    tmp_path, verification_status, expected_silent
):
    _, payload, run = _saved_run(tmp_path, verification_status)
    pooled = _pool_runs([run])

    metrics = _summarize_setup(
        pooled,
        expected_behavior_ids={"q_refused"},
        with_verifier=True,
    )

    assert metrics["silent_wrong"] == expected_silent
    assert metrics["answered"] == 2
    assert metrics["cost_per_question"] == pytest.approx(
        (0.01 + 0.02 + 0.003 + 0.004) / 4
    )
    assert payload["results"][0]["id"] == "q_wrong"
