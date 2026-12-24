import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from core.agents import ClarifyingQuestionResponse, Figure, RefusalResponse
from core.llm.fake import FakeProvider
from core.llm.gemini import GeminiRateLimitError, GeminiTimeoutError, MissingAPIKeyError
from core.llm.types import Completion
from core.verify import LedgerEntry, SQLRunOutcome, VerificationRun, verifier_fingerprints
from eval.ground_truth import GROUND_TRUTH, GROUND_TRUTH_HR
from scripts import run_benchmark
from scripts.benchmark_verification import (
    _mask_json_text,
    cache_key_metadata,
    cache_path,
    mutate_figure,
    write_verifier_cache,
)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_runtime(tmp_path, questions):
    dataset_file = tmp_path / "synthetic.csv"
    dataset_file.write_text("value\n1\n", encoding="utf-8")
    config_file = tmp_path / "questions.yaml"
    config_file.write_text(json.dumps({
        "dataset": "superstore",
        "raw_file": str(dataset_file),
        "default_tolerance_rel": 0.005,
        "questions": questions,
    }), encoding="utf-8")
    return run_benchmark.DatasetRuntime(
        config_file=config_file,
        load_ground_truth=lambda: pd.read_csv(dataset_file),
        ground_truth={
            question["id"]: lambda df: int(df["value"].sum())
            for question in questions
            if question["answerable"]
        },
    )


def _question(question_id):
    return {
        "id": question_id,
        "category": "aggregate",
        "question": "Count the rows",
        "answerable": True,
        "match_type": "exact_int",
    }


def _saved_verification_fixture(tmp_path, monkeypatch, records):
    root = tmp_path / "repo"
    dataset_file = root / "data" / "raw" / "sample.csv"
    dataset_file.parent.mkdir(parents=True)
    dataset_file.write_text("value,name\n10,North\n", encoding="utf-8")
    results_dir = root / "data" / "results"
    results_dir.mkdir(parents=True)
    cache_dir = root / "data" / "cache" / "verifier"
    prompt_file = tmp_path / "verifier_system.txt"
    prompt_file.write_text("Test verifier prompt", encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "REPOSITORY_ROOT", root)
    monkeypatch.setattr(run_benchmark, "DEFAULT_VERIFIER_PROMPT_FILE", prompt_file)
    monkeypatch.setattr(run_benchmark, "RESULTS_DIRECTORY", results_dir)
    result_file = results_dir / "run.json"
    records = [
        {
            "results_schema_version": 2,
            "id": record.get("id", "q001"),
            "dataset": record.get("dataset", "superstore"),
            "variant": record.get("variant", "clean"),
            "dataset_path": "data/raw/sample.csv",
            "dataset_sha256": hashlib.sha256(dataset_file.read_bytes()).hexdigest(),
            "question_text": record.get("question_text", "Count values."),
            "figures": record.get(
                "figures",
                [{"label": "count", "value": 10, "unit": "count"}],
            ),
            "category": "aggregate",
            "status": record.get("status", "correct"),
            "got": record.get("got", 10),
            "expected": record.get("expected", 10),
            "generated_code": record.get("generated_code", "PRIVATE_CODE_MARKER"),
            "assumptions": record.get("assumptions", []),
        }
        for record in records
    ]
    result_file.write_text(json.dumps({
        "results_schema_version": 2,
        "cleaning_version": 3,
        "clean_on": True,
        "run_kind": "partial",
        "complete": False,
        "dry_run": False,
        "results": records,
    }), encoding="utf-8")
    return root, dataset_file, results_dir, cache_dir, result_file, records


def _write_cached_sql_result(
    dataset_file,
    cache_dir,
    record,
    *,
    columns=("result",),
    rows=((10,),),
    model="fake-small",
    failure_reason=None,
):
    cleaned_data_sha256, profile_sha256 = verifier_fingerprints(dataset_file)
    metadata = cache_key_metadata(
        dataset=record["dataset"],
        variant=record["variant"],
        question_id=record["id"],
        cleaning_version=3,
        clean_on=True,
        verifier_model=model,
        cleaned_data_sha256=cleaned_data_sha256,
        profile_sha256=profile_sha256,
    )
    return write_verifier_cache(
        cache_dir,
        metadata,
        source_sha256=record["dataset_sha256"],
        verifier_sql="SELECT SUM(value) AS result FROM data",
        columns=list(columns) if columns is not None else None,
        rows=[list(row) for row in rows] if rows is not None else None,
        row_count=len(rows) if rows is not None else None,
        failure_reason=failure_reason,
        cleaning_log=[],
        verifier_cleaning_version="v3",
        verifier_cost_usd=0.0001,
        input_tokens=10,
        output_tokens=5,
        verifier_latency_s=0.25,
    )


def _configure_dry_run(monkeypatch, tmp_path, questions):
    runtime = _synthetic_runtime(tmp_path, questions)
    monkeypatch.setattr(
        run_benchmark,
        "DATASET_RUNTIMES",
        {"superstore": runtime, "hr": runtime},
    )
    prompt_file = tmp_path / "analyst_system.txt"
    prompt_file.write_text("Test prompt", encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "DEFAULT_ANALYST_PROMPT_FILE", prompt_file)
    monkeypatch.setenv("MAX_SPEND_USD", "5")
    monkeypatch.setattr(run_benchmark, "DEFAULT_SPEND_FILE", tmp_path / "spend.json")
    return runtime


def test_every_answerable_question_id_has_ground_truth():
    datasets = [
        ("questions.yaml", GROUND_TRUTH),
        ("questions_hr.yaml", GROUND_TRUTH_HR),
    ]

    for filename, functions in datasets:
        payload = yaml.safe_load((ROOT / "eval" / filename).read_text(encoding="utf-8"))
        answerable_ids = {
            question["id"] for question in payload["questions"] if question["answerable"]
        }
        assert answerable_ids == set(functions)


def test_cli_accepts_all_requested_options():
    args = run_benchmark.build_parser().parse_args([
        "--dataset",
        "hr",
        "--limit",
        "3",
        "--repeat",
        "4",
        "--ids",
        "h001,h002",
        "--dry-run",
        "--model",
        "fake-small",
        "--resume",
        "previous.json",
        "--label",
        "smoke",
        "--record",
        "--variant",
        "superstore_format_noise",
        "--compare",
    ])

    assert args.dataset == "hr"
    assert args.limit == 3
    assert args.repeat == 4
    assert args.ids == ["h001", "h002"]
    assert args.dry_run
    assert args.model == "fake-small"
    assert args.resume == Path("previous.json")
    assert args.label == "smoke"
    assert args.record
    assert args.variant == "superstore_format_noise"
    assert args.compare
    retry_args = run_benchmark.build_parser().parse_args([
        "--retry-provider-errors",
        "older-run.json",
    ])
    assert retry_args.retry_provider_errors == "older-run.json"
    retry_not_run_args = run_benchmark.build_parser().parse_args([
        "--retry-not-run",
        "older.verification.json",
    ])
    assert retry_not_run_args.retry_not_run == "older.verification.json"
    verify_args = run_benchmark.build_parser().parse_args([
        "--verify",
        "latest",
        "--ids",
        "q001",
        "--debug-payload",
        "--dry-run",
        "--verifier-model",
        "fake-small",
    ])
    assert verify_args.verify == "latest"
    assert verify_args.ids == ["q001"]
    assert verify_args.debug_payload
    assert verify_args.dry_run
    assert verify_args.verifier_model == "fake-small"
    mutate_args = run_benchmark.build_parser().parse_args([
        "--mutate",
        "saved.json",
        "--verifier-model",
        "fake-small",
    ])
    assert mutate_args.mutate == "saved.json"


def test_verify_cli_passes_id_filter_and_debug_option(monkeypatch):
    received = {}

    def fake_verify(results_file, **options):
        received["results_file"] = results_file
        received.update(options)
        return Path("unused.json")

    monkeypatch.setattr(run_benchmark, "_verify_results", fake_verify)

    assert run_benchmark.main([
        "--verify",
        "latest",
        "--ids",
        "q001",
        "--debug-payload",
    ]) == 0
    assert received == {
        "results_file": "latest",
        "dry_run": False,
        "verifier_model": None,
        "ids": ["q001"],
        "debug_payload": True,
        "record_summary": False,
    }
    with pytest.raises(SystemExit) as error:
        run_benchmark.main(["--debug-payload"])
    assert error.value.code == 2


def test_summary_uses_all_questions_for_status_rates_and_normalizes_latency(capsys):
    statuses = [
        "correct",
        "wrong_number",
        "wrong_answer",
        "wrongly_refused",
        "invalid_output",
        "invalid_output",
        "sandbox_error",
        "provider_error",
        "budget_stopped",
        "correct",
    ]
    records = [
        {
            "id": f"q{index:03d}",
            "category": "aggregate",
            "status": status,
            "attempts": 0 if status == "budget_stopped" else 1,
            "latency": 8000 if index == 0 else 8,
            "latency_unit": "seconds" if index else None,
            "cost": 0,
        }
        for index, status in enumerate(statuses, 1)
    ]

    summary = run_benchmark._summarize(records)
    run_benchmark._print_summary(summary, "clean")

    output = capsys.readouterr().out
    assert summary["invalid_output_rate"] == 0.2
    assert summary["provider_error_rate"] == 0.1
    assert summary["accuracy"] == 0.2
    assert summary["accuracy_excluding_provider_errors"] == pytest.approx(2 / 9)
    assert summary["provider_error_count"] == 1
    assert summary["average_latency"] == 8
    assert "Invalid-output: 2/10 (20.0%); ids: q005, q006" in output
    assert "Provider-error: 1/10 (10.0%); ids: q008" in output
    assert "Average latency: 8.0s" in output
    assert "Budget-stopped: 1/10 (10.0%); ids: q009" in output
    assert "Accuracy (all questions): 20.00%" in output
    assert "Accuracy (excluding provider_error): 22.22% (provider_error count: 1)" in output


def test_legacy_millisecond_latency_prints_seconds_with_one_decimal(capsys):
    summary = run_benchmark._summarize([{
        "id": "q001",
        "category": "aggregate",
        "status": "correct",
        "attempts": 1,
        "latency": 8333.053,
        "cost": 0,
    }])

    run_benchmark._print_summary(summary, "clean")

    assert "Average latency: 8.3s" in capsys.readouterr().out


def test_failure_report_latest_is_offline_and_omits_non_error_fields(
    monkeypatch, tmp_path, capsys
):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    result_file = results_dir / "run.json"
    result_file.write_text(json.dumps({
        "results": [
            {
                "id": "q001",
                "status": "invalid_output",
                "got": None,
                "expected": 4,
                "attempts": 3,
                "final_error": "TypeError: " + ("x" * 140) + "\nprivate dataset row",
                "generated_code": "private dataset row",
                "refusal_message": "The requested operation is unavailable.",
                "clarifying_question": "Which date range should I use?",
            },
            {"id": "q002", "status": "correct"},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "RESULTS_DIRECTORY", results_dir)
    for name in ("_load_models", "load_api_key", "_prepare_agent"):
        monkeypatch.setattr(
            run_benchmark,
            name,
            lambda *_args, **_kwargs: pytest.fail("failure report must not use APIs or Docker"),
        )

    assert run_benchmark.main(["--failures", "latest"]) == 0

    output = capsys.readouterr().out
    failure_line = output.strip()
    assert "q001 | invalid_output | got=null vs expected=4 | attempts=3" in failure_line
    assert "error_category=type_error" in failure_line
    assert "private dataset row" not in output
    assert "refusal_message=\"The requested operation is unavailable.\"" in failure_line
    assert "clarifying_question=\"Which date range should I use?\"" in failure_line
    assert len(failure_line.split("| error=", 1)[1].split(" | error_category=", 1)[0]) == 151


@pytest.mark.parametrize(
    ("error", "category"),
    [
        ("SyntaxError: invalid syntax", "parse_error"),
        ("KeyError: missing key", "key_error"),
        ("Sandbox execution timed out.", "timeout"),
        ("Sandbox stdout was not valid JSON.", "invalid_json"),
        ("Provider returned an error", "other"),
    ],
)
def test_failure_error_categories(error, category):
    assert run_benchmark._error_category(error) == category


def test_variant_selects_manifest_file_and_rejects_mismatched_dataset(
    monkeypatch, tmp_path
):
    runtime = _synthetic_runtime(tmp_path, [_question("q001")])
    hr_config = tmp_path / "hr-questions.yaml"
    hr_config.write_text(json.dumps({
        "dataset": "hr",
        "raw_file": "hr.csv",
        "default_tolerance_rel": 0.005,
        "questions": [_question("h001")],
    }), encoding="utf-8")
    hr_runtime = run_benchmark.DatasetRuntime(
        config_file=hr_config,
        load_ground_truth=runtime.load_ground_truth,
        ground_truth={"h001": lambda df: int(df["value"].sum())},
    )
    monkeypatch.setattr(
        run_benchmark,
        "DATASET_RUNTIMES",
        {"superstore": runtime, "hr": hr_runtime},
    )
    messy_dir = tmp_path / "messy"
    messy_dir.mkdir()
    messy_file = messy_dir / "synthetic_format_noise.csv"
    messy_file.write_text("value\n2\n", encoding="utf-8")
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({
        "variants": {
            "format_noise": {
                "source": "synthetic.csv",
                "file": messy_file.name,
            },
        },
    }), encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "MESSY_DIRECTORY", messy_dir)
    monkeypatch.setattr(run_benchmark, "MESSY_MANIFEST_FILE", manifest_file)

    cases = run_benchmark._question_cases("superstore", "format_noise")
    assert cases[0].raw_file == messy_file
    assert cases[0].variant == "format_noise"
    with pytest.raises(ValueError, match="does not match --dataset 'hr'"):
        run_benchmark._question_cases("hr", "format_noise")


def test_dry_run_resume_skips_previously_scored_questions(monkeypatch, tmp_path):
    questions = [_question("q001"), _question("q002")]
    _configure_dry_run(monkeypatch, tmp_path, questions)
    providers = []

    class CountingDryRunProvider(run_benchmark.DryRunProvider):
        def __init__(self):
            super().__init__()
            providers.append(self)

    monkeypatch.setattr(run_benchmark, "DryRunProvider", CountingDryRunProvider)

    def fail_if_docker_runs(*args, **kwargs):
        del args, kwargs
        raise AssertionError("dry-run must not invoke Docker")

    monkeypatch.setattr("core.agents.analyst.run_code", fail_if_docker_runs)

    def fail_if_client_chat_runs(*args, **kwargs):
        del args, kwargs
        pytest.fail("dry-run must bypass LLMClient cache and spend accounting")

    monkeypatch.setattr("core.agents.analyst.LLMClient.chat", fail_if_client_chat_runs)
    results_dir = tmp_path / "results"
    summary_file = tmp_path / "docs" / "results.md"
    first_path = run_benchmark.run_benchmark(
        dataset="superstore",
        ids=["q001"],
        dry_run=True,
        results_directory=results_dir,
        summary_file=summary_file,
        sleep=lambda _delay: pytest.fail("dry-run must not wait for API calls"),
    )
    first_payload = json.loads(first_path.read_text(encoding="utf-8"))
    first_results = first_payload["results"]
    assert first_results[0]["status"] == "wrongly_refused"
    assert first_results[0]["variant"] == "clean"
    assert first_results[0]["cost"] == 0
    assert first_payload["run_kind"] == "dry_run"
    assert first_payload["clean_on"] is True
    assert first_payload["provider_error_count"] == 0
    assert first_results[0]["refusal_message"] == "Deterministic dry-run response."
    assert providers[0].calls == 1
    assert not (tmp_path / "spend.json").exists()
    assert not summary_file.exists()

    second_path = run_benchmark.run_benchmark(
        dataset="superstore",
        ids=["q001", "q002"],
        dry_run=True,
        resume=first_path,
        results_directory=results_dir,
        summary_file=summary_file,
        sleep=lambda _delay: pytest.fail("dry-run must not wait for API calls"),
    )
    second_results = json.loads(second_path.read_text(encoding="utf-8"))["results"]

    assert [record["id"] for record in second_results] == ["q001", "q002"]
    assert providers[1].calls == 1


def test_repeat_saves_each_run_and_prints_pass_and_accuracy_aggregation(
    monkeypatch, tmp_path, capsys
):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    statuses = iter(["correct", "wrong_answer", "correct"])
    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        run_benchmark,
        "_run_case",
        lambda case, *_args, **_kwargs: {
            "id": case.question_id,
            "category": case.question["category"],
            "status": next(statuses),
            "attempts": 1,
            "latency": 0.1,
            "cost": 0,
        },
    )
    results_directory = tmp_path / "results"

    run_benchmark.run_benchmark(
        dataset="superstore",
        dry_run=True,
        results_directory=results_directory,
        summary_file=tmp_path / "summary.md",
        repeat=3,
    )

    results = sorted(results_directory.glob("*.json"))
    assert len(results) == 3
    assert all(
        json.loads(path.read_text(encoding="utf-8"))["cleaning_version"] == 3
        for path in results
    )
    output = capsys.readouterr().out
    assert "q001: 2/3 passes" in output
    assert "mean=66.67%" in output
    assert "min=0.00%" in output
    assert "max=100.00%" in output


def test_repeat_runs_with_same_clock_save_distinct_result_files(
    monkeypatch, tmp_path, capsys
):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    fixed_instant = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    fixed_local_time = fixed_instant.astimezone()

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return (
                fixed_instant.astimezone(tz)
                if tz is not None
                else fixed_local_time.replace(tzinfo=None)
            )

    monkeypatch.setattr(run_benchmark, "datetime", FixedDateTime)
    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (object(), object()),
    )
    statuses = iter(["correct"] * 5)
    monkeypatch.setattr(
        run_benchmark,
        "_run_case",
        lambda case, *_args, **_kwargs: {
            "id": case.question_id,
            "category": case.question["category"],
            "status": next(statuses),
            "attempts": 1,
            "latency": 0.1,
            "cost": 0,
        },
    )
    results_directory = tmp_path / "results"

    run_benchmark.run_benchmark(
        dataset="superstore",
        dry_run=True,
        results_directory=results_directory,
        summary_file=tmp_path / "summary.md",
        repeat=5,
    )
    result_files = list(results_directory.glob("*.json"))

    assert len(result_files) == 5
    assert len({path.name for path in result_files}) == 5
    assert sorted(path.name for path in result_files) == [
        f"{fixed_local_time.strftime('%Y%m%dT%H%M%S%f%z')}-{index:06d}.json"
        for index in range(1, 6)
    ]
    assert run_benchmark._benchmark_results_path("latest", results_directory) == max(
        result_files, key=lambda path: (path.stat().st_mtime_ns, path.name)
    )
    assert run_benchmark._failure_results_path("latest", results_directory) == max(
        result_files, key=lambda path: (path.stat().st_mtime_ns, path.name)
    )
    capsys.readouterr()


def test_no_clean_flag_is_forwarded_and_recorded(monkeypatch, tmp_path):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    received_clean_values = []

    class TestAgent:
        def run(self, _path, _question, *, clean=True):
            received_clean_values.append(clean)
            return RefusalResponse(type="refusal", message="Not answering")

    recorder = run_benchmark.CallRecorder(
        run_benchmark.FakeProvider(),
        "fake-small",
        models_file=run_benchmark.DEFAULT_MODELS_FILE,
        delay_s=0,
        sleep=lambda _delay: None,
        free_mode=True,
    )
    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (TestAgent(), recorder),
    )

    args = run_benchmark.build_parser().parse_args(["--no-clean"])
    assert args.no_clean is True
    result_path = run_benchmark.run_benchmark(
        dataset="superstore",
        dry_run=True,
        clean=False,
        ids=["q001"],
        results_directory=tmp_path / "results",
        summary_file=tmp_path / "docs" / "results.md",
    )

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert received_clean_values == [False]
    assert payload["clean_on"] is False

    forwarded = {}
    monkeypatch.setattr(
        run_benchmark,
        "run_benchmark",
        lambda **kwargs: forwarded.update(kwargs),
    )
    assert run_benchmark.main(["--no-clean"]) == 0
    assert forwarded["clean"] is False


def test_budget_stop_records_pending_questions(monkeypatch, tmp_path):
    questions = [_question("q001"), _question("q002")]
    _configure_dry_run(monkeypatch, tmp_path, questions)
    run_benchmark.DEFAULT_SPEND_FILE.write_text(
        json.dumps({"total_usd": 5}),
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    summary_file = tmp_path / "docs" / "results.md"

    result_path = run_benchmark.run_benchmark(
        dataset="superstore",
        model="fake-small",
        results_directory=results_dir,
        summary_file=summary_file,
    )
    results = json.loads(result_path.read_text(encoding="utf-8"))["results"]

    assert results[0]["status"] == "budget_stopped"
    assert results[1]["status"] == "budget_stopped"
    assert not summary_file.exists()


def test_record_includes_generated_code_assumptions_and_first_figure(
    monkeypatch, tmp_path
):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    code = "import json\nprint(json.dumps({'figures': []}))"

    class CodeDryRunProvider(run_benchmark.DryRunProvider):
        def complete(self, messages, model):
            completion = super().complete(messages, model)
            return Completion(
                text=json.dumps({
                    "type": "code",
                    "code": code,
                    "assumptions": ["All rows are included."],
                }),
                input_tokens=completion.input_tokens,
                output_tokens=12,
            )

    monkeypatch.setattr(run_benchmark, "DryRunProvider", CodeDryRunProvider)
    monkeypatch.setattr(
        "core.agents.analyst.AnalystAgent._run_in_sandbox",
        staticmethod(lambda _code, _dataset: [
            Figure(label="count", value=1, unit="count"),
            Figure(label="extra", value=2, unit="count"),
        ]),
    )
    result_path = run_benchmark.run_benchmark(
        dataset="superstore",
        ids=["q001"],
        dry_run=True,
        results_directory=tmp_path / "results",
        summary_file=tmp_path / "docs" / "results.md",
    )
    record = json.loads(result_path.read_text(encoding="utf-8"))["results"][0]

    assert record["status"] == "correct"
    assert record["got"] == 1
    assert record["extra_figures"]
    assert record["generated_code"] == code
    assert record["assumptions"] == ["All rows are included."]
    assert record["results_schema_version"] == 2
    assert record["question_text"] == "Count the rows"
    assert record["dataset_path"] == "test-fixtures/synthetic.csv"
    assert not Path(record["dataset_path"]).is_absolute()
    assert len(record["figures"]) == 2
    assert record["figures"] == [
        {"label": "count", "value": 1, "unit": "count"},
        {"label": "extra", "value": 2, "unit": "count"},
    ]
    assert len(record["dataset_sha256"]) == 64


def test_verification_cache_reuses_fake_provider_outcome_and_keeps_analyst_private(
    monkeypatch, tmp_path
):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path,
        monkeypatch,
        [{
            "figures": [{"label": "count", "value": 987654321, "unit": "count"}],
        }],
    )
    original_results = result_file.read_bytes()
    fake = FakeProvider()
    fake.messages_seen = []

    def complete(messages, model):
        fake.messages_seen.append(messages)
        completion = FakeProvider.complete(fake, messages, model)
        return Completion(
            text='{"kind":"unverifiable","reason":"Test-only explicit outcome."}',
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        )

    fake.complete = complete
    monkeypatch.setattr(run_benchmark, "FakeProvider", lambda: fake)

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    first_calls = fake.calls
    verification = json.loads(output_path.read_text(encoding="utf-8"))
    cached_files = list(cache_dir.glob("*.json"))
    cache_payload = json.loads(cached_files[0].read_text(encoding="utf-8"))

    assert first_calls > 0
    assert verification["results"][0]["ledger"][0]["status"] == "UNVERIFIABLE"
    assert verification["results"][0]["ledger"][0]["verifier_attempts"] == 1
    assert cache_payload["key"]["cleaned_data_sha256"]
    assert cache_payload["source_sha256"]
    assert cache_payload["input_tokens"] > 0
    assert cache_payload["output_tokens"] > 0
    assert cache_payload["cacheable"] is True
    assert cache_payload["verifier_attempts"] == 1
    assert cache_payload["key"]["verifier_model"] == "fake-small"
    assert cache_payload["verifier_model"] == "fake-small"
    assert cache_payload["verifier_latency_s"] >= 0
    assert verification["results"][0]["ledger"][0]["verifier_latency_s"] >= 0
    assert verification["results"][0]["added_latency_s"] > 0
    assert all(
        "PRIVATE_CODE_MARKER" not in message["content"]
        and "987654321" not in message["content"]
        for call in fake.messages_seen
        for message in call
    )

    rerun_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    rerun = json.loads(rerun_path.read_text(encoding="utf-8"))

    assert fake.calls == first_calls
    assert rerun["results"][0]["cache_hit"]
    assert rerun["results"][0]["ledger"][0]["verifier_attempts"] == 1
    assert rerun["metrics"]["added_cost_usd"] == 0
    assert rerun_path != output_path
    assert output_path.exists()
    assert result_file.read_bytes() == original_results


def test_verify_debug_payload_isolated_and_filters_question_ids(
    monkeypatch, tmp_path, capsys
):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path,
        monkeypatch,
        [
            {"id": "q001"},
            {
                "id": "q002",
                "generated_code": "ANALYST_CODE_SENTINEL",
                "assumptions": ["ANALYST_ASSUMPTION_SENTINEL"],
                "figures": [{
                    "label": "ANALYST_LABEL_SENTINEL",
                    "value": 7733119,
                    "unit": "ANALYST_UNIT_SENTINEL",
                }],
            },
        ],
    )
    verifier_prompt = "Test verifier prompt " + ("V" * 100)
    run_benchmark.DEFAULT_VERIFIER_PROMPT_FILE.write_text(
        verifier_prompt, encoding="utf-8"
    )

    class CapturingFakeProvider(FakeProvider):
        def __init__(self):
            super().__init__()
            self.messages_seen = []

        def complete(self, messages, model):
            completion = super().complete(messages, model)
            self.messages_seen.append([dict(message) for message in messages])
            return Completion(
                text='{"kind":"unverifiable","reason":"Test-only outcome."}',
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            )

    provider = CapturingFakeProvider()
    monkeypatch.setattr(run_benchmark, "FakeProvider", lambda: provider)
    analyst_prompt = run_benchmark.DEFAULT_ANALYST_PROMPT_FILE.read_text(encoding="utf-8")

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
        ids=["q002"],
        debug_payload=True,
        sleep=lambda _delay: None,
    )

    messages = provider.messages_seen[0]
    contents = [message["content"] for message in messages]
    serialized_messages = json.dumps(messages)
    diagnostic_lines = [
        line[len("[verify debug] "):]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[verify debug] ")
    ]
    report = json.loads(output_path.read_text(encoding="utf-8"))
    verifier_prompt_present = any(
        verifier_prompt in content for content in contents
    )
    analyst_prompt_present = any(analyst_prompt in content for content in contents)

    assert len(provider.messages_seen) == 1
    assert report["processed_question_count"] == 1
    assert report["results"][0]["id"] == "q002"
    assert verifier_prompt_present is True, "Verifier prompt missing from call."
    assert analyst_prompt_present is False, "Analyst prompt appeared in verifier call."
    assert "ANALYST_CODE_SENTINEL" not in serialized_messages
    assert "ANALYST_ASSUMPTION_SENTINEL" not in serialized_messages
    assert "ANALYST_LABEL_SENTINEL" not in serialized_messages
    assert "ANALYST_UNIT_SENTINEL" not in serialized_messages
    assert "7733119" not in serialized_messages
    short_prompt = "Short test prompt"
    short_prompt_hash = hashlib.sha256(short_prompt.encode("utf-8")).hexdigest()
    short_preview = run_benchmark._debug_message_preview(
        f"{short_prompt}\n\npayload",
        {"verifier": (short_prompt, short_prompt_hash)},
    )
    assert short_prompt not in short_preview
    assert "[verifier prompt redacted]" in short_preview
    assert len(diagnostic_lines) == 1

    diagnostic = json.loads(diagnostic_lines[0])
    assert diagnostic["contains_verifier_prompt_hash"] is True
    assert diagnostic["contains_analyst_prompt_hash"] is False
    assert len(diagnostic["messages"]) == len(messages)
    for message_debug, message in zip(
        diagnostic["messages"], messages, strict=True
    ):
        content = message["content"]
        assert message_debug["role"] == message["role"]
        assert message_debug["character_count"] == len(content)
        assert message_debug["sha256"] == hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()
        assert message_debug["first_80"] == content[:80]


def test_failed_sandbox_verification_is_not_cached_and_reruns_model(
    monkeypatch, tmp_path
):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )
    provider = FakeProvider()

    def valid_sql_reply(messages, model):
        completion = FakeProvider.complete(provider, messages, model)
        return Completion(
            text='{"kind":"sql","sql":"SELECT COUNT(*) FROM data"}',
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        )

    provider.complete = valid_sql_reply
    monkeypatch.setattr(run_benchmark, "FakeProvider", lambda: provider)
    monkeypatch.setattr(
        "core.verify.agent.run_sql",
        lambda *_args: SQLRunOutcome(execution_error="sandbox timed out"),
    )

    first_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    first_claim = json.loads(first_path.read_text(encoding="utf-8"))["results"][0]["ledger"][0]

    second_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    second_claim = json.loads(second_path.read_text(encoding="utf-8"))["results"][0]["ledger"][0]

    assert first_claim["status"] == "UNVERIFIABLE"
    assert first_claim["verifier_attempts"] == 2
    assert second_claim["verifier_attempts"] == 2
    assert provider.calls == 4
    assert not list(cache_dir.glob("*.json"))


def test_verify_skips_legacy_and_no_figure_records_with_counts(
    monkeypatch, tmp_path, capsys
):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path,
        monkeypatch,
        [
            {"id": "old", "figures": None, "got": 17},
            {"id": "refusal", "figures": [], "status": "wrongly_refused"},
            {"id": "provider", "figures": [], "status": "provider_error"},
        ],
    )
    # Older schemas preserve only a first value and do not have a known unit.
    records = json.loads(result_file.read_text(encoding="utf-8"))["results"]
    records[0]["results_schema_version"] = 1
    records[0]["figures"] = [
        {"label": "old_count", "value": 17},
        {"label": "old_extra", "value": 18},
    ]
    result_file.write_text(json.dumps({
        "results_schema_version": 1,
        "cleaning_version": 3,
        "clean_on": True,
        "results": records,
    }), encoding="utf-8")
    monkeypatch.setattr(
        run_benchmark,
        "verify_detailed",
        lambda *_args, **_kwargs: pytest.fail("Skipped records must not be verified."),
    )

    output_path = run_benchmark._verify_results(
        result_file.name,
        dry_run=True,
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    output = capsys.readouterr().out
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert "1 legacy limited record(s)" in output
    assert "2 record(s) without figures" in output
    assert report["skipped_legacy_count"] == 1
    assert report["skipped_no_figure_count"] == 2
    assert report["skipped"][0]["limited_figure"] == {
        "label": "legacy_first_figure",
        "value": 17,
        "unit": None,
    }
    assert run_benchmark._benchmark_results_path("latest", results_dir) == result_file


def test_wrong_answer_marked_verified_is_reported_as_dangerous(
    monkeypatch, tmp_path
):
    _, dataset_file, results_dir, cache_dir, result_file, records = (
        _saved_verification_fixture(
            tmp_path,
            monkeypatch,
            [{"id": "known-failure", "status": "wrong_number", "got": 10, "expected": 12}],
        )
    )
    _write_cached_sql_result(dataset_file, cache_dir, records[0])

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    metrics = json.loads(output_path.read_text(encoding="utf-8"))["metrics"]

    assert metrics["confusion_matrix"]["wrong"]["VERIFIED"] == 1
    assert metrics["dangerous_cells"]["wrong_marked_verified"] == ["known-failure"]



def test_verify_many_reuses_cache_and_reports_combined_results_with_provenance(
    monkeypatch, tmp_path, capsys
):
    _, _, results_dir, cache_dir, first_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{"id": "q001"}]
    )
    second_file = results_dir / "repeat.json"
    second_payload = json.loads(first_file.read_text(encoding="utf-8"))
    second_payload["results"][0]["status"] = "wrong_number"
    second_payload["results"][0]["expected"] = 12
    second_file.write_text(json.dumps(second_payload), encoding="utf-8")
    provider = FakeProvider()

    def sql_response(messages, model):
        del messages, model
        provider.call_count += 1
        return Completion(
            text='{"kind":"sql","sql":"SELECT SUM(value) AS result FROM data"}',
            input_tokens=10,
            output_tokens=5,
        )

    provider.complete = sql_response
    monkeypatch.setattr(run_benchmark, "FakeProvider", lambda: provider)
    summary_file = tmp_path / "docs" / "results.md"

    report_path = run_benchmark._verify_many(
        [first_file.name, second_file.name],
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
        summary_file=summary_file,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = report["metrics"]

    assert provider.calls == 1
    assert metrics["confusion_matrix"]["correct"]["VERIFIED"] == 1
    assert metrics["confusion_matrix"]["wrong"]["VERIFIED"] == 1
    assert metrics["claim_count"] == 2
    assert metrics["distinct_claim_count"] == 1
    assert metrics["repeated_claims_collapsed"] == 1
    assert metrics["cached_claim_count"] == 1
    assert metrics["by_dataset"]["superstore"]["correct_question_count"] == 1
    assert metrics["by_variant"]["clean"]["wrong_question_count"] == 1
    assert metrics["catch_rate_wilson_95"]["successes"] == 0
    assert metrics["catch_rate_wilson_95"]["trials"] == 1
    assert metrics["dangerous_cells"]["wrong_marked_verified"] == [
        {
            "question_id": "q001",
            "run_file": "repeat.json",
            "dataset": "superstore",
            "variant": "clean",
        }
    ]
    assert report["files"] == [
        {
            "file": "run.json",
            "clean_on": True,
            "mode": "analyst",
            "verifier_reads_cleaned_copy": True,
        },
        {
            "file": "repeat.json",
            "clean_on": True,
            "mode": "analyst",
            "verifier_reads_cleaned_copy": True,
        },
    ]
    assert report["mode"] == "analyst"
    assert metrics["by_mode"]["analyst"]["correct_question_count"] == 1
    output = capsys.readouterr().out
    assert "verifier always reads the cleaned copy" in output
    assert "no_figures questions=0" in output
    assert "NOT_RUN claims=0" in output
    assert "Claims total=2; distinct claims=1; repeats collapsed=1." in output
    assert "Counts and rates by dataset" in output
    assert "UNVERIFIABLE reason category | count" in output
    assert "Verification saved to" not in output
    assert output.index("Verifier batch preflight") < output.index("run.json:")
    assert not summary_file.exists()


def test_combined_metrics_separate_no_figures_infrastructure_and_wrong_refusals():
    rows = [
        {
            "id": "refused",
            "run_file": "run.json",
            "dataset": "superstore",
            "variant": "clean",
            "correctness": "wrong",
            "analyst_status": "wrongly_refused",
            "status": "NO_FIGURES",
            "ledger": [],
        },
        {
            "id": "refused-in-repeat",
            "run_file": "repeat.json",
            "dataset": "superstore",
            "variant": "clean",
            "correctness": "wrong",
            "analyst_status": "wrongly_refused",
            "status": "NO_FIGURES",
            "ledger": [],
        },
        {
            "id": "infrastructure",
            "run_file": "run.json",
            "dataset": "superstore",
            "variant": "clean",
            "correctness": "wrong",
            "analyst_status": "wrong_number",
            "status": "NOT_RUN",
            "ledger": [{"analyst_value": 10, "status": "NOT_RUN"}],
        },
    ]

    metrics = run_benchmark._combined_verification_metrics(rows)

    assert metrics["no_figures_question_count"] == 2
    assert metrics["not_run_claim_count"] == 1
    assert metrics["wrongly_refused_question_count"] == 2


def test_combined_metrics_report_distinct_claim_rates_and_collapsed_repeats():
    def row(question_id, correctness, analyst_value):
        return {
            "id": question_id,
            "run_file": "run.json",
            "dataset": "superstore",
            "variant": "clean",
            "correctness": correctness,
            "status": "MISMATCH",
            "ledger": [
                {
                    "analyst_value": analyst_value,
                    "status": "MISMATCH",
                    "verifier_value": analyst_value + 1,
                    "verifier_sql": "SELECT 11 AS result",
                }
            ],
        }

    metrics = run_benchmark._combined_verification_metrics(
        [
            row("wrong-question", "wrong", 10),
            row("wrong-question", "wrong", 10),
            row("correct-question", "correct", 20),
        ]
    )

    assert metrics["claim_count"] == 3
    assert metrics["distinct_claim_count"] == 2
    assert metrics["repeated_claims_collapsed"] == 1
    assert metrics["distinct_confusion_matrix"]["wrong"]["MISMATCH"] == 1
    assert metrics["distinct_confusion_matrix"]["correct"]["MISMATCH"] == 1
    assert metrics["distinct_catch_rate_on_wrong"] == 1
    assert metrics["distinct_catch_rate_wilson_95"]["successes"] == 1
    assert metrics["distinct_catch_rate_wilson_95"]["trials"] == 1
    assert metrics["distinct_false_alarm_rate_on_correct"] == 1
    assert metrics["distinct_false_alarm_rate_wilson_95"]["successes"] == 1
    assert metrics["distinct_false_alarm_rate_wilson_95"]["trials"] == 1


def test_verify_many_lists_every_mismatch_without_dataset_rows(monkeypatch, tmp_path, capsys):
    _, dataset_file, results_dir, cache_dir, result_file, records = (
        _saved_verification_fixture(
            tmp_path,
            monkeypatch,
            [
                {
                    "id": "q-mismatch",
                    "status": "wrong_number",
                    "figures": [
                        {"label": "count", "value": 9, "unit": "count"},
                        {"label": "other count", "value": 11, "unit": "count"},
                    ],
                },
                {
                    "id": "q-refused",
                    "status": "wrongly_refused",
                    "figures": [],
                },
            ],
        )
    )
    _write_cached_sql_result(
        dataset_file,
        cache_dir,
        records[0],
        columns=("first", "second"),
        rows=((10, 20),),
    )

    report_path = run_benchmark._verify_many(
        [result_file.name],
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    output = capsys.readouterr().out

    assert metrics["mismatch_examples"] == [
        {
            "question_id": "q-mismatch",
            "analyst_value": 9,
            "verifier_value": 10,
            "verifier_sql": "SELECT SUM(value) AS result FROM data",
        },
        {
            "question_id": "q-mismatch",
            "analyst_value": 11,
            "verifier_value": 20,
            "verifier_sql": "SELECT SUM(value) AS result FROM data",
        },
    ]
    assert metrics["no_figures_question_count"] == 1
    assert metrics["wrongly_refused_question_count"] == 1
    assert "MISMATCH examples (verifier SQL only; no dataset rows):" in output
    assert output.count("q-mismatch") == 2
    assert '"SELECT SUM(value) AS result FROM data"' in output
    assert "North" not in output


def test_wilson_interval_matches_known_95_percent_interval():
    assert run_benchmark._wilson_interval(5, 10) == pytest.approx((0.23659, 0.76341), abs=0.00001)
    assert run_benchmark._wilson_interval(0, 0) is None


def test_verify_many_latest_count_excludes_report_files(monkeypatch, tmp_path):
    _, _, results_dir, _, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )
    (results_dir / "repeat.json").write_text(
        result_file.read_text(encoding="utf-8"), encoding="utf-8"
    )
    for name in (
        "old.verification.json",
        "old.mutation.json",
        "old-combined.verification.json",
    ):
        (results_dir / name).write_text("{}", encoding="utf-8")

    selected = run_benchmark._resolve_verify_many_files(["latest:2"], results_dir)

    assert {path.name for path in selected} == {"run.json", "repeat.json"}


def test_correct_answer_marked_mismatch_is_a_dangerous_false_alarm(
    monkeypatch, tmp_path
):
    _, dataset_file, results_dir, cache_dir, result_file, records = (
        _saved_verification_fixture(tmp_path, monkeypatch, [{}])
    )
    _write_cached_sql_result(
        dataset_file,
        cache_dir,
        records[0],
        rows=((9,),),
    )

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    metrics = json.loads(output_path.read_text(encoding="utf-8"))["metrics"]

    assert metrics["confusion_matrix"]["correct"]["MISMATCH"] == 1
    assert metrics["false_alarm_rate_on_correct"] == 1.0
    assert metrics["dangerous_cells"]["correct_marked_mismatch"] == ["q001"]


def test_verifier_figure_count_mismatch_is_unverifiable(monkeypatch, tmp_path):
    _, dataset_file, results_dir, cache_dir, result_file, records = (
        _saved_verification_fixture(tmp_path, monkeypatch, [{}])
    )
    _write_cached_sql_result(
        dataset_file,
        cache_dir,
        records[0],
        columns=("first", "second"),
        rows=((10, 11),),
    )

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))["results"][0]

    assert report["ledger"][0]["status"] == "UNVERIFIABLE"
    assert "column count" in report["ledger"][0]["reason"]


def test_multirow_results_are_counted_but_dataset_rows_are_not_cached(
    monkeypatch, tmp_path
):
    _, dataset_file, results_dir, cache_dir, result_file, records = (
        _saved_verification_fixture(
            tmp_path,
            monkeypatch,
            [{
                "figures": [{"label": "region", "value": "North", "unit": "text"}],
            }],
        )
    )
    cache_file = _write_cached_sql_result(
        dataset_file,
        cache_dir,
        records[0],
        columns=("result",),
        rows=((10,), (11,)),
    )

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    cache_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    metrics = json.loads(output_path.read_text(encoding="utf-8"))["metrics"]

    assert cache_payload["multirow"]
    assert cache_payload["row_count"] == 2
    assert cache_payload["rows"] is None
    assert metrics["multirow_unverifiable"] == {
        "unverifiable": 1,
        "total": 1,
        "share": 1.0,
    }
    assert metrics["text_unverifiable"]["share"] == 1.0


def test_verifier_network_error_becomes_not_run_with_reason(
    monkeypatch, tmp_path
):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )

    def network_error(**_kwargs):
        raise ConnectionError("network disconnected")

    monkeypatch.setattr(run_benchmark, "_invoke_verifier", network_error)
    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="fake-small",
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    claim = json.loads(output_path.read_text(encoding="utf-8"))["results"][0]["ledger"][0]

    assert claim["status"] == "NOT_RUN"
    assert "Verifier infrastructure error" in claim["reason"]
    assert not list(cache_dir.glob("*.json"))


def test_verifier_cache_rejects_infrastructure_failures(monkeypatch, tmp_path):
    _, dataset_file, _, cache_dir, _, records = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )

    with pytest.raises(ValueError, match="must not be cached"):
        _write_cached_sql_result(
            dataset_file,
            cache_dir,
            records[0],
            failure_reason="Verifier infrastructure error after 2 retries (ConnectError).",
        )

    assert not list(cache_dir.glob("*.json"))


def test_not_run_claims_are_excluded_from_metrics_and_cost_sums():
    questions = [
        {
            "id": "q-cost",
            "analyst_status": "wrong_number",
            "cache_hit": False,
            "added_cost_usd": 0.125,
            "ledger": [
                {
                    "claim_id": "claim-mismatch",
                    "status": "MISMATCH",
                    "verifier_attempts": 2,
                },
                {
                    "claim_id": "claim-verified",
                    "status": "VERIFIED",
                    "verifier_attempts": 2,
                },
            ],
        },
        {
            "id": "q-not-run",
            "analyst_status": "correct",
            "cache_hit": False,
            "added_cost_usd": 0,
            "ledger": [{
                "claim_id": "claim-not-run",
                "status": "NOT_RUN",
                "verifier_attempts": 3,
            }],
        },
        {
            "id": "q-cost-2",
            "analyst_status": "correct",
            "cache_hit": False,
            "added_cost_usd": 0.375,
            "ledger": [{
                "claim_id": "claim-unverifiable",
                "status": "UNVERIFIABLE",
                "verifier_attempts": 1,
            }],
        },
        {
            "id": "q-cached",
            "analyst_status": "correct",
            "cache_hit": True,
            "cached_claim_ids": ["claim-cached"],
            "added_cost_usd": 0,
            "ledger": [{
                "claim_id": "claim-cached",
                "status": "VERIFIED",
                "verifier_attempts": 1,
            }],
        },
    ]

    metrics = run_benchmark.verification_metrics(questions)

    assert metrics["claim_count"] == 5
    assert metrics["claim_status_counts"] == {
        "VERIFIED": 2,
        "MISMATCH": 1,
        "UNVERIFIABLE": 1,
        "NOT_RUN": 1,
    }
    assert metrics["not_run_claim_ids"] == ["claim-not-run"]
    assert metrics["confusion_matrix"]["correct"] == {
        "VERIFIED": 1,
        "MISMATCH": 0,
        "UNVERIFIABLE": 1,
    }
    assert metrics["confusion_matrix"]["wrong"]["MISMATCH"] == 1
    assert metrics["catch_rate_on_wrong"] == 1.0
    assert metrics["unverifiable_rate"] == pytest.approx(1 / 3)
    assert metrics["added_cost_usd"] == 0.5
    assert metrics["cached_claim_count"] == 1
    assert metrics["model_call_claim_count"] == 4


def test_retry_not_run_merges_only_not_run_claims(monkeypatch, tmp_path):
    _, _, results_dir, _, result_file, records = _saved_verification_fixture(
        tmp_path,
        monkeypatch,
        [{
            "figures": [
                {"label": "first", "value": 10, "unit": "count"},
                {"label": "second", "value": 20, "unit": "count"},
            ],
        }],
    )
    source_verification = results_dir / "run.verification.json"
    def claim_id(index, label):
        return hashlib.sha256(f"q001\0{index}\0{label}".encode()).hexdigest()

    ledger = [
        {
            "claim_id": claim_id(0, "first"),
            "label": "first",
            "status": "NOT_RUN",
            "verifier_attempts": 3,
            "verifier_cost_usd": 0.0,
        },
        {
            "claim_id": claim_id(1, "second"),
            "label": "second",
            "status": "VERIFIED",
            "verifier_attempts": 1,
            "verifier_cost_usd": 0.001,
        },
    ]
    source_verification.write_text(json.dumps({
        "source_results_file": result_file.name,
        "results": [{
            "id": "q001",
            "analyst_status": "correct",
            "figures": records[0]["figures"],
            "ledger": ledger,
            "cache_hit": False,
            "cached_claim_ids": [],
            "added_cost_usd": 0.0,
            "added_latency_s": 0.0,
        }],
    }), encoding="utf-8")
    original_bytes = source_verification.read_bytes()
    retry_calls = []

    def fake_verify(results_file, **options):
        temporary_source = Path(results_file)
        input_payload = json.loads(temporary_source.read_text(encoding="utf-8"))
        retry_calls.extend(input_payload["results"][0]["figures"])
        output_path = options["results_directory"] / "retried.verification.json"
        output_path.write_text(json.dumps({
            "results": [{
                "id": "q001",
                "ledger": [{
                    "claim_id": "temporary-id",
                    "label": "first",
                    "status": "MISMATCH",
                    "verifier_attempts": 1,
                    "verifier_cost_usd": 0.002,
                }],
                "added_cost_usd": 0.002,
                "added_latency_s": 1.5,
                "multirow": False,
            }],
        }), encoding="utf-8")
        return output_path

    monkeypatch.setattr(run_benchmark, "_verify_results", fake_verify)

    merged_path = run_benchmark._retry_not_run(
        source_verification.name,
        results_directory=results_dir,
    )
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    merged_result = merged["results"][0]

    assert retry_calls == [records[0]["figures"][0]]
    assert [entry["status"] for entry in merged_result["ledger"]] == [
        "MISMATCH",
        "VERIFIED",
    ]
    assert merged_result["ledger"][0]["claim_id"] == ledger[0]["claim_id"]
    assert merged_result["added_cost_usd"] == 0.002
    assert merged["retry_of"] == run_benchmark._safe_repository_reference(
        source_verification
    )
    assert merged["retry_claim_ids"] == [ledger[0]["claim_id"]]
    assert source_verification.read_bytes() == original_bytes


def test_mutation_uses_cached_sql_and_catches_off_by_one_without_dataset_access(
    monkeypatch, tmp_path
):
    _, dataset_file, results_dir, cache_dir, result_file, records = (
        _saved_verification_fixture(tmp_path, monkeypatch, [{}])
    )
    original_results = result_file.read_bytes()
    _write_cached_sql_result(dataset_file, cache_dir, records[0])
    monkeypatch.setattr(
        run_benchmark,
        "_record_dataset_file",
        lambda *_args, **_kwargs: pytest.fail("Mutation must use cache only."),
    )
    monkeypatch.setattr(
        run_benchmark,
        "verify_detailed",
        lambda *_args, **_kwargs: pytest.fail("Mutation must not call a model."),
    )

    output_path = run_benchmark._mutate_results(
        result_file.name,
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    metrics = json.loads(output_path.read_text(encoding="utf-8"))["metrics"]

    assert metrics["corruption_types"]["whole_number_plus_1"]["caught"] == 1
    assert metrics["corruption_types"]["whole_number_plus_1"]["catch_rate"] == 1.0
    assert metrics["comparator_leaks"] == []
    assert result_file.read_bytes() == original_results


def test_mutation_reports_missing_cache_without_model_call(monkeypatch, tmp_path):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )
    monkeypatch.setattr(
        run_benchmark,
        "verify_detailed",
        lambda *_args, **_kwargs: pytest.fail("Mutation must not call the verifier."),
    )

    output_path = run_benchmark._mutate_results(
        result_file.name,
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))
    rerun_path = run_benchmark._mutate_results(
        result_file.name,
        results_directory=results_dir,
        cache_directory=cache_dir,
    )

    assert report["cache_only"]
    assert report["metrics"]["cache_missing_question_ids"] == ["q001"]
    assert "cleaned-data hash" in report["cache_requirement"]
    assert rerun_path != output_path
    assert output_path.exists()


@pytest.mark.parametrize(
    ("figure", "pool", "corruption_type", "expected"),
    [
        ({"value": 4, "unit": "count"}, [], "whole_number_plus_1", 5),
        ({"value": 100.0, "unit": "USD"}, [], "money_plus_2_percent", 102.0),
        ({"value": 12.5, "unit": "percent"}, [], "percent_plus_1_point", 13.5),
        ({"value": "North", "unit": "text"}, ["South"], "text_swap", "South"),
    ],
)
def test_mutation_corrupts_each_supported_figure_type(
    figure, pool, corruption_type, expected
):
    corrupted, actual_type = mutate_figure(figure, pool)

    assert actual_type == corruption_type
    assert corrupted == expected


def test_mutation_text_swap_requires_a_distinct_saved_answer():
    corrupted, corruption_type = mutate_figure(
        {"value": " North ", "unit": "text"},
        ["north", "South"],
    )

    assert corruption_type == "text_swap"
    assert corrupted == "South"


def test_verification_cache_hashes_and_gitignored_paths(tmp_path):
    metadata = cache_key_metadata(
        dataset="superstore",
        variant="clean",
        question_id="q001",
        cleaning_version=3,
        clean_on=True,
        verifier_model="fake-small",
        cleaned_data_sha256="a" * 64,
        profile_sha256="b" * 64,
    )
    cache_file = cache_path(tmp_path, metadata)
    encoded_metadata = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()

    assert cache_file.name == f"{hashlib.sha256(encoded_metadata).hexdigest()}.json"
    changed_profile = {**metadata, "profile_sha256": "c" * 64}
    assert cache_path(tmp_path, changed_profile) != cache_file
    for relative_path in (
        Path("data/results/test.verification.json"),
        Path("data/results/test.mutation.json"),
        Path("data/cache/verifier") / cache_file.name,
    ):
        result = run_benchmark.subprocess.run(
            ["git", "check-ignore", "--quiet", str(relative_path)],
            cwd=ROOT,
            check=False,
        )
        assert result.returncode == 0, f"{relative_path} must be covered by .gitignore"


def test_structured_masking_preserves_figure_and_sql_values_and_masks_text():
    masked = _mask_json_text({
        "message": "Call 9876543210 or text.person@example.com",
        "figures": [{"value": "9876543210"}],
        "ledger": {
            "analyst_value": 145454.9481,
            "verifier_value": 2297200.8603,
            "reason": "Contact 9876543210",
        },
        "sql_result": {"columns": ["phone"], "rows": [["9876543210"]]},
    })

    assert masked["message"] == "Call ***-***-**** or te*********@example.com"
    assert masked["figures"][0]["value"] == "9876543210"
    assert masked["ledger"]["analyst_value"] == 145454.9481
    assert masked["ledger"]["verifier_value"] == 2297200.8603
    assert masked["ledger"]["reason"] == "Contact ***-***-****"
    assert masked["sql_result"]["rows"] == [["9876543210"]]
    formatted = run_benchmark._format_mismatch_example({
        "question_id": "h007",
        "analyst_value": 145454.9481,
        "verifier_value": 2297200.8603,
        "verifier_sql": "SELECT 145454.9481, 2297200.8603",
    })
    assert "145454.9481" in formatted
    assert "2297200.8603" in formatted


def test_verify_refuses_over_budget_before_provider_call(monkeypatch, tmp_path, capsys):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )
    monkeypatch.setenv("MAX_SPEND_USD", "0")
    monkeypatch.setattr(
        run_benchmark,
        "_invoke_verifier",
        lambda **_kwargs: pytest.fail("Budget preflight must precede provider calls."),
    )

    with pytest.raises(run_benchmark.BenchmarkPreflightError, match="exceeds MAX_SPEND_USD"):
        run_benchmark._verify_results(
            result_file.name,
            verifier_model="gemini-3.5-flash-lite",
            results_directory=results_dir,
            cache_directory=cache_dir,
        )

    assert "worst-case estimate=" in capsys.readouterr().out


def test_verification_uses_shared_api_key_loader(monkeypatch, tmp_path, capsys):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )
    loaded_providers = []
    provider_loaders = []
    secret_value = "test-key-not-for-output"

    def shared_loader(provider):
        loaded_providers.append(provider)
        return secret_value

    class LoaderCheckingProvider:
        def complete(self, messages, model):
            assert provider_loaders[0]() == secret_value
            return FakeProvider().complete(messages, model)

    def gemini_provider(*, api_key_loader, models_file, max_retries):
        del models_file
        assert max_retries == 0
        provider_loaders.append(api_key_loader)
        return LoaderCheckingProvider()

    monkeypatch.setattr(run_benchmark, "load_api_key", shared_loader)
    monkeypatch.setattr(run_benchmark, "GeminiProvider", gemini_provider)

    output_path = run_benchmark._verify_results(
        result_file.name,
        verifier_model="gemini-3.5-flash-lite",
        results_directory=results_dir,
        cache_directory=cache_dir,
        sleep=lambda _delay: None,
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert loaded_providers
    assert set(loaded_providers) == {"gemini"}
    assert provider_loaders
    assert report["metrics"]["added_cost_usd"] > 0
    assert report["metrics"]["model_call_claim_count"] == 1
    assert secret_value not in capsys.readouterr().out


def test_spaced_verifier_provider_waits_four_seconds_between_calls():
    fake = FakeProvider()
    delays = []
    provider = run_benchmark._SpacedVerifierProvider(
        fake,
        "fake-small",
        delay_s=4,
        sleep=delays.append,
        free_mode=True,
    )

    provider.complete([], "fake-small")
    provider.complete([], "fake-small")

    assert len(delays) == 1
    assert delays[0] >= 3.9


def test_dry_run_uses_fake_provider_and_writes_no_verifier_spend_or_cache(
    monkeypatch, tmp_path
):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path, monkeypatch, [{}]
    )
    fake = FakeProvider()
    monkeypatch.setattr(run_benchmark, "FakeProvider", lambda: fake)

    output_path = run_benchmark._verify_results(
        result_file.name,
        dry_run=True,
        results_directory=results_dir,
        cache_directory=cache_dir,
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert fake.calls > 0
    assert report["dry_run"]
    assert report["metrics"]["added_cost_usd"] == 0
    assert not list(cache_dir.rglob("spend.json"))
    assert not list(cache_dir.glob("*.json"))


def test_api_spacing_is_shared_across_questions(monkeypatch, tmp_path):
    _, _, results_dir, cache_dir, result_file, _ = _saved_verification_fixture(
        tmp_path,
        monkeypatch,
        [{"id": "q001"}, {"id": "q002"}],
    )
    delays = []
    fake = FakeProvider()
    monkeypatch.setattr(
        run_benchmark,
        "GeminiProvider",
        lambda **_kwargs: fake,
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-used")

    run_benchmark._verify_results(
        result_file.name,
        verifier_model="gemini-3.5-flash-lite",
        results_directory=results_dir,
        cache_directory=cache_dir,
        sleep=delays.append,
    )

    assert len(delays) == 3
    assert all(0 < delay <= 4 for delay in delays)


def test_main_routes_verify_and_mutate_options(monkeypatch, tmp_path):
    results = []
    mutations = []
    monkeypatch.setattr(
        run_benchmark,
        "_verify_results",
        lambda value, **options: results.append((value, options)) or tmp_path / "v.json",
    )
    monkeypatch.setattr(
        run_benchmark,
        "_mutate_results",
        lambda value, **options: mutations.append((value, options)) or tmp_path / "m.json",
    )

    assert run_benchmark.main([
        "--verify",
        "latest",
        "--dry-run",
        "--verifier-model",
        "fake-small",
    ]) == 0
    assert run_benchmark.main([
        "--mutate",
        "run.json",
        "--verifier-model",
        "fake-small",
    ]) == 0

    assert results == [(
        "latest",
        {
            "dry_run": True,
            "verifier_model": "fake-small",
            "ids": None,
            "debug_payload": False,
            "record_summary": False,
        },
    )]
    assert mutations == [("run.json", {"verifier_model": "fake-small"})]


def test_main_routes_verify_many_options(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        run_benchmark,
        "_verify_many",
        lambda value, **options: calls.append((value, options)) or tmp_path / "combined.json",
    )

    assert run_benchmark.main([
        "--verify-many",
        "first.json",
        "second.json",
        "--record",
    ]) == 0

    assert calls == [(
        ["first.json", "second.json"],
        {
            "dry_run": False,
            "verifier_model": None,
            "ids": None,
            "debug_payload": False,
            "record": True,
        },
    )]


@pytest.mark.parametrize(
    ("error", "error_label"),
    [
        (GeminiTimeoutError("timeout"), "GeminiTimeoutError"),
        (GeminiRateLimitError("rate limited"), "GeminiRateLimitError"),
        (run_benchmark.APIError(503, {"error": {"message": "unavailable"}}), "HTTP 503"),
    ],
)
def test_provider_errors_are_recorded_and_later_questions_continue(
    monkeypatch, tmp_path, error, error_label
):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001"), _question("q002")])

    class FlakyProvider:
        def __init__(self):
            self.calls = 0

        def complete(self, messages, model):
            del messages, model
            self.calls += 1
            if self.calls == 1:
                raise error
            return Completion(
                text='{"type":"refusal","message":"not answering"}',
                input_tokens=2,
                output_tokens=2,
            )

    provider = FlakyProvider()
    recorder = run_benchmark.CallRecorder(
        provider,
        "fake-small",
        models_file=run_benchmark.DEFAULT_MODELS_FILE,
        delay_s=0,
        sleep=lambda _delay: None,
        free_mode=True,
    )

    class TestAgent:
        def run(self, _path, _question, *, clean=True):
            del clean
            completion = recorder.complete([], "fake-small")
            assert completion.text.startswith('{"type":"refusal"')
            return RefusalResponse(type="refusal", message="not answering")

    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (TestAgent(), recorder),
    )
    result_path = run_benchmark.run_benchmark(
        dataset="superstore",
        dry_run=True,
        ids=["q001", "q002"],
        results_directory=tmp_path / "results",
        summary_file=tmp_path / "docs" / "results.md",
    )
    results = json.loads(result_path.read_text(encoding="utf-8"))["results"]

    assert results[0]["status"] == "provider_error"
    assert results[0]["provider_error"] == error_label
    assert 0 < len(results[0]["final_error"]) <= 200
    if error_label == "GeminiTimeoutError":
        assert results[0]["final_error"] == "timeout"
    assert results[1]["status"] == "wrongly_refused"
    assert results[1]["refusal_message"] == "not answering"
    assert results[1]["clarifying_question"] is None
    assert provider.calls == 2
    assert all(record["cost"] == 0 for record in results)


def test_authentication_error_aborts_after_saving_partial_results(monkeypatch, tmp_path):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001"), _question("q002")])

    class MissingKeyProvider:
        def complete(self, messages, model):
            del messages, model
            raise MissingAPIKeyError("do not expose this provider error")

    recorder = run_benchmark.CallRecorder(
        MissingKeyProvider(),
        "fake-small",
        models_file=run_benchmark.DEFAULT_MODELS_FILE,
        delay_s=0,
        sleep=lambda _delay: None,
        free_mode=True,
    )

    class TestAgent:
        def run(self, _path, _question, *, clean=True):
            del clean
            recorder.complete([], "fake-small")

    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (TestAgent(), recorder),
    )

    with pytest.raises(run_benchmark.BenchmarkRunAbort) as error:
        run_benchmark.run_benchmark(
            dataset="superstore",
            dry_run=True,
            ids=["q001", "q002"],
            results_directory=tmp_path / "results",
            summary_file=tmp_path / "docs" / "results.md",
        )

    records = json.loads(error.value.result_path.read_text(encoding="utf-8"))["results"]
    assert len(records) == 1
    assert records[0]["status"] == "provider_error"
    assert records[0]["provider_error"] == "authentication"
    assert "do not expose" not in error.value.args[0]


def test_preflight_requires_key_before_preparing_real_agent(monkeypatch, tmp_path, capsys):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    key_checks = []
    monkeypatch.setattr(
        run_benchmark,
        "load_api_key",
        lambda provider: key_checks.append(provider) or None,
    )
    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: pytest.fail("preflight must precede agent creation"),
    )

    exit_code = run_benchmark.main([
        "--dataset",
        "superstore",
        "--limit",
        "1",
        "--model",
        "gemini-3.5-flash-lite",
    ])

    assert exit_code == 2
    assert key_checks == ["gemini"]
    assert "GEMINI_API_KEY was not found" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_cost_estimate_refuses_to_start_above_cap(monkeypatch, tmp_path, capsys):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    monkeypatch.setattr(run_benchmark, "load_api_key", lambda _provider: "loaded")
    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: pytest.fail("preflight must precede agent creation"),
    )
    monkeypatch.setenv("MAX_SPEND_USD", "0.01")

    exit_code = run_benchmark.main([
        "--dataset",
        "superstore",
        "--limit",
        "1",
        "--model",
        "gemini-3.5-flash-lite",
    ])

    stderr = capsys.readouterr().err
    assert exit_code == 2
    assert "worst-case estimate ($0.04350000)" in stderr
    assert "Increase MAX_SPEND_USD" in stderr
    assert not (tmp_path / "results").exists()


def test_repeat_cost_estimate_multiplies_before_starting(monkeypatch, tmp_path, capsys):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    monkeypatch.setattr(run_benchmark, "load_api_key", lambda _provider: "loaded")
    monkeypatch.setenv("MAX_SPEND_USD", "0.05")

    with pytest.raises(run_benchmark.BenchmarkPreflightError, match="0.08700000"):
        run_benchmark.run_benchmark(
            dataset="superstore",
            limit=1,
            repeat=2,
            model="gemini-3.5-flash-lite",
            results_directory=tmp_path / "results",
        )

    assert "worst-case estimate=$0.08700000" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()


def test_cost_estimate_uses_approved_token_limits():
    assert run_benchmark._worst_case_cost(
        1,
        {"input_per_million": 0.1, "output_per_million": 0.4},
    ) == pytest.approx(0.0093)


def test_analyst_gemini_loader_uses_shared_dotenv_helper(monkeypatch, tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("test prompt", encoding="utf-8")
    loaded_providers = []
    monkeypatch.setattr(
        "core.agents.analyst.load_api_key",
        lambda provider: loaded_providers.append(provider) or "available",
    )

    agent = run_benchmark.AnalystAgent(prompt_file=prompt_file)
    provider = agent.client.provider_registry["gemini"]

    assert provider.api_key_loader() == "available"
    assert loaded_providers == ["gemini"]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"dry_run": True, "limit": None, "ids": None, "complete": True}, False),
        ({"dry_run": False, "limit": 1, "ids": None, "complete": True}, False),
        ({"dry_run": False, "limit": None, "ids": ["q001"], "complete": True}, False),
        ({"dry_run": False, "limit": None, "ids": None, "complete": False}, False),
        (
            {"dry_run": False, "limit": None, "ids": None, "complete": True},
            True,
        ),
    ],
)
def test_summary_recording_policy(options, expected):
    assert run_benchmark._should_record_summary(
        explicitly_requested=False,
        **options,
    ) is expected


def test_record_flag_cannot_override_summary_recording_policy():
    assert not run_benchmark._should_record_summary(
        explicitly_requested=True,
        dry_run=True,
        limit=1,
        ids=None,
        complete=False,
    )


def test_partial_dry_run_does_not_append_summary_even_with_record(monkeypatch, tmp_path):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    summary_file = tmp_path / "docs" / "results.md"
    run_benchmark.run_benchmark(
        dataset="superstore",
        ids=["q001"],
        dry_run=True,
        record=True,
        results_directory=tmp_path / "results",
        summary_file=summary_file,
    )

    assert not summary_file.exists()


def test_full_real_run_appends_variant_and_retry_summary_without_network(
    monkeypatch, tmp_path
):
    _configure_dry_run(monkeypatch, tmp_path, [_question("q001")])
    summary_file = tmp_path / "docs" / "results.md"

    class TestRecorder:
        attempts = 0
        input_tokens = 0
        output_tokens = 0
        cost = 0
        generated_code = None
        assumptions = []

        def reset_question(self):
            self.attempts = 2

    class TestAgent:
        def run(self, _path, _question, *, clean=True):
            del clean
            return RefusalResponse(type="refusal", message="Not answering")

    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (TestAgent(), TestRecorder()),
    )
    monkeypatch.setattr(run_benchmark, "load_api_key", lambda _provider: "test-key")
    full_path = run_benchmark.run_benchmark(
        dataset="superstore",
        results_directory=tmp_path / "results",
        summary_file=summary_file,
    )
    full_payload = json.loads(full_path.read_text(encoding="utf-8"))
    assert full_payload["run_kind"] == "full"
    assert full_payload["provider_error_count"] == 0

    partial_path = run_benchmark.run_benchmark(
        dataset="superstore",
        ids=["q001"],
        results_directory=tmp_path / "results",
        summary_file=summary_file,
    )
    partial_payload = json.loads(partial_path.read_text(encoding="utf-8"))
    assert partial_payload["run_kind"] == "partial"

    content = summary_file.read_text(encoding="utf-8")
    assert "Benchmark summary (variant: clean, mode: analyst)" in content
    assert "variant: clean; label: unlabeled" in content
    assert "Wrongly-refused 1/1 (100.0%); ids: q001" in content
    assert "Attempts > 1: 1/1 (100.00%)" in content


def test_compare_reads_saved_results_without_model_or_provider_setup(
    monkeypatch, tmp_path, capsys
):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "clean.json").write_text(json.dumps({
        "created_at": "2026-12-18T12:00:00+05:30",
        "cleaning_version": 2,
        "dataset": "superstore",
        "variant": "clean",
        "model": "fake-small",
        "dry_run": False,
        "clean_on": False,
        "run_kind": "full",
        "provider_error_count": 0,
        "complete": True,
        "results": [
            {"id": "q001", "status": "correct", "attempts": 2},
            {"id": "q002", "status": "wrong_answer", "attempts": 1},
        ],
    }), encoding="utf-8")
    (results_dir / "messy.json").write_text(json.dumps({
        "created_at": "2026-12-18T12:01:00+05:30",
        "cleaning_version": 2,
        "dataset": "superstore",
        "variant": "superstore_format_noise",
        "model": "fake-small",
        "dry_run": False,
        "run_kind": "full",
        "provider_error_count": 0,
        "complete": True,
        "results": [
            {
                "id": "q001",
                "dataset": "superstore",
                "variant": "superstore_format_noise",
                "status": "correct",
                "attempts": 1,
            },
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "RESULTS_DIRECTORY", results_dir)
    monkeypatch.setattr(
        run_benchmark,
        "_load_models",
        lambda *_args, **_kwargs: pytest.fail("--compare must not load models"),
    )
    monkeypatch.setattr(
        run_benchmark,
        "load_api_key",
        lambda *_args, **_kwargs: pytest.fail("--compare must not load API keys"),
    )

    assert run_benchmark.main(["--compare"]) == 0
    output = capsys.readouterr().out
    assert "clean" in output
    assert "superstore_format_noise" in output
    assert "50.00%" in output
    assert "1/2 (50.00%)" in output
    assert "clean.json" in output


def test_compare_uses_latest_full_real_run_and_excludes_legacy_files(
    monkeypatch, tmp_path, capsys
):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    common = {
        "dataset": "hr",
        "variant": "clean",
        "dry_run": False,
        "complete": True,
        "cleaning_version": 2,
    }

    def write_result(name, metadata, statuses):
        records = [
            {"id": f"h{index:03d}", "status": status, "attempts": 1}
            for index, status in enumerate(statuses, 1)
        ]
        (results_dir / name).write_text(
            json.dumps({**common, **metadata, "results": records}),
            encoding="utf-8",
        )

    write_result("legacy.json", {}, ["correct"])
    write_result(
        "dry.json",
        {
            "created_at": "2026-12-19T12:00:00+05:30",
            "run_kind": "dry_run",
            "provider_error_count": 0,
        },
        ["correct"],
    )
    write_result(
        "partial.json",
        {
            "created_at": "2026-12-19T12:01:00+05:30",
            "run_kind": "partial",
            "provider_error_count": 0,
        },
        ["correct"],
    )
    write_result(
        "a_newer.json",
        {
            "created_at": "2026-12-19T12:03:00+05:30",
            "run_kind": "full",
            "provider_error_count": 1,
        },
        ["provider_error", "correct"],
    )
    write_result(
        "z_older.json",
        {
            "created_at": "2026-12-19T12:02:00+05:30",
            "run_kind": "full",
            "provider_error_count": 0,
        },
        ["correct", "wrong_answer"],
    )
    write_result(
        "v1_latest.json",
        {
            "created_at": "2026-12-19T12:04:00+05:30",
            "run_kind": "full",
            "provider_error_count": 0,
            "cleaning_version": 1,
        },
        ["correct"],
    )
    monkeypatch.setattr(run_benchmark, "RESULTS_DIRECTORY", results_dir)

    assert run_benchmark.main(["--compare"]) == 0

    output = capsys.readouterr().out
    assert "unknown run metadata" in output
    assert "legacy.json" in output
    assert "a_newer.json" in output
    assert "z_older.json" not in output
    assert "dry.json" not in output
    assert "partial.json" not in output
    assert "Provider errors" in output
    assert "Cleaning version" in output
    assert "50.00%" in output
    assert "100.00%" in output
    data_row = next(
        line for line in output.splitlines()
        if line.startswith("hr ") and line.split("|")[3].strip() == "2"
    )
    assert data_row.split("|")[6].strip() == "1"


def test_retry_provider_errors_merges_only_failed_records(monkeypatch, tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    source_path = results_dir / "previous.json"

    def record(question_id, status):
        return {
            "id": question_id,
            "dataset": "superstore",
            "variant": "clean",
            "category": "aggregate",
            "status": status,
            "got": None,
            "expected": 1,
            "attempts": 1,
            "latency": 0.1,
            "cost": 0,
        }

    source_path.write_text(json.dumps({
        "created_at": "2026-12-19T12:00:00+05:30",
        "dataset": "superstore",
        "variant": "clean",
        "model": "fake-small",
        "dry_run": False,
        "run_kind": "full",
        "provider_error_count": 1,
        "complete": True,
        "results": [
            record("q001", "provider_error"),
            record("q002", "correct"),
        ],
    }), encoding="utf-8")
    calls = []

    def fake_run_benchmark(**kwargs):
        calls.append(kwargs)
        retry_directory = kwargs["results_directory"]
        retry_directory.mkdir(parents=True)
        retry_path = retry_directory / "retry.json"
        retry_path.write_text(json.dumps({
            "results": [record("q001", "correct")],
        }), encoding="utf-8")
        return retry_path

    monkeypatch.setattr(run_benchmark, "run_benchmark", fake_run_benchmark)

    result_path = run_benchmark._retry_provider_errors(
        "previous.json",
        results_directory=results_dir,
    )
    payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert calls[0]["ids"] == ["q001"]
    assert calls[0]["dataset"] == "superstore"
    assert calls[0]["dry_run"] is False
    assert calls[0]["clean"] is False
    assert [item["status"] for item in payload["results"]] == ["correct", "correct"]
    assert payload["retry_of"] == source_path.name
    assert payload["run_kind"] == "full"
    assert payload["provider_error_count"] == 0
    assert payload["cleaning_version"] == 3
    assert payload["clean_on"] is False


def test_variant_columns_are_read_from_manifest_and_header_printed(
    monkeypatch, tmp_path, capsys
):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "variants": {
            "format_noise": {
                "transformations": [
                    {"name": "categorical", "by_column": {"Category": {}}},
                    {"name": "order_date_text_format"},
                    {"name": "header_noise", "columns": ["Ship Mode "]},
                ],
            },
        },
    }), encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "MESSY_MANIFEST_FILE", manifest_path)

    run_benchmark._print_variant_header("format_noise")

    assert "columns touched: Category, Order Date, Ship Mode " in capsys.readouterr().out


def test_clarifying_question_text_is_stored_without_dataset_rows(tmp_path):
    question = _question("q001")
    runtime = _synthetic_runtime(tmp_path, [question])
    case = run_benchmark.QuestionCase(
        dataset="superstore",
        variant="clean",
        question=question,
        raw_file=tmp_path / "synthetic.csv",
        tolerance=0.005,
        runtime=runtime,
    )

    class ClarifyingAgent:
        def run(self, _path, _question_text, *, clean=True):
            del clean
            return ClarifyingQuestionResponse(
                type="clarifying_question",
                question="Which reporting period should I use?",
            )

    recorder = run_benchmark.CallRecorder(
        run_benchmark.FakeProvider(),
        "fake-small",
        models_file=run_benchmark.DEFAULT_MODELS_FILE,
        delay_s=0,
        sleep=lambda _delay: None,
        free_mode=True,
    )
    result = run_benchmark._run_case(case, ClarifyingAgent(), recorder, 1)

    assert result["clarifying_question"] == "Which reporting period should I use?"
    assert result["refusal_message"] is None
    assert "value" not in json.dumps(result)


def test_failed_attempt_error_is_truncated_to_200_characters(tmp_path):
    question = _question("q001")
    runtime = _synthetic_runtime(tmp_path, [question])
    case = run_benchmark.QuestionCase(
        dataset="superstore",
        variant="clean",
        question=question,
        raw_file=tmp_path / "synthetic.csv",
        tolerance=0.005,
        runtime=runtime,
    )

    class FailedAgent:
        def run(self, _path, _question_text, *, clean=True):
            del clean
            raise run_benchmark.AnalystExecutionError(
                f"Failed after retries. Last error: {'x' * 250}"
            )

    recorder = run_benchmark.CallRecorder(
        run_benchmark.FakeProvider(),
        "fake-small",
        models_file=run_benchmark.DEFAULT_MODELS_FILE,
        delay_s=0,
        sleep=lambda _delay: None,
        free_mode=True,
    )
    result = run_benchmark._run_case(case, FailedAgent(), recorder, 1)

    assert result["final_error"] == "x" * 200


def test_single_shot_mode_is_recorded_on_run_and_each_question(
    monkeypatch, tmp_path
):
    question = _question("q001")
    _configure_dry_run(monkeypatch, tmp_path, [question])
    prompt_file = tmp_path / "single_shot_system.txt"
    prompt_file.write_text("Test single-shot prompt", encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "DEFAULT_SINGLE_SHOT_PROMPT_FILE", prompt_file)
    results_dir = tmp_path / "results"

    result_path = run_benchmark._run_benchmark_once(
        dataset="superstore",
        ids=["q001"],
        dry_run=True,
        mode="single_shot",
        results_directory=results_dir,
        summary_file=tmp_path / "summary.md",
        sleep=lambda _delay: None,
    )

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    record = payload["results"][0]
    assert payload["mode"] == "single_shot"
    assert payload["clean_on"] is True
    assert payload["rows_included"] == {"q001": 1}
    assert payload["total_rows"] == {"q001": 1}
    assert payload["sample_truncated"] == {"q001": False}
    assert record["mode"] == "single_shot"
    assert record["rows_included"] == 1
    assert record["total_rows"] == 1
    assert record["sample_truncated"] is False
    assert record["generated_code"] == ""


def test_single_shot_mode_rejects_no_clean_flag():
    with pytest.raises(SystemExit):
        run_benchmark.main(["--mode", "single_shot", "--no-clean"])


def test_verify_accepts_single_shot_without_analyst_code(
    monkeypatch, tmp_path
):
    _, _, results_dir, cache_dir, result_file, _ = (
        _saved_verification_fixture(
            tmp_path,
            monkeypatch,
            [{"id": "q001"}],
        )
    )
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    payload["mode"] = "single_shot"
    payload["results"][0]["generated_code"] = ""
    payload["results"][0]["mode"] = "single_shot"
    result_file.write_text(json.dumps(payload), encoding="utf-8")

    def fake_invoke_verifier(**kwargs):
        assert kwargs["analyst_code"] == ""
        data_hash, profile_hash = verifier_fingerprints(kwargs["dataset_file"])
        entry = LedgerEntry(
            claim_id="baseline-claim",
            question_id="q001",
            label="count",
            analyst_value=10,
            verifier_value=10,
            status="VERIFIED",
            reason="Values agree.",
            analyst_code_hash=hashlib.sha256(b"").hexdigest(),
            verifier_sql="SELECT SUM(value) AS result FROM data",
            cleaning_flags_for_columns_used=[],
            cleaning_version="v3",
            verifier_model="fake-small",
            verifier_attempts=1,
            verifier_cost_usd=0.0,
            verifier_latency_s=0.0,
        )
        return VerificationRun(
            ledger=[entry],
            verifier_sql="SELECT SUM(value) AS result FROM data",
            columns=["result"],
            rows=[[10]],
            failure_reason=None,
            cleaned_data_sha256=data_hash,
            profile_sha256=profile_hash,
            cleaning_log=[],
            verifier_model="fake-small",
            verifier_cost_usd=0.0,
            input_tokens=0,
            output_tokens=0,
            verifier_latency_s=0.0,
            verifier_attempts=1,
            cacheable=False,
        )

    monkeypatch.setattr(run_benchmark, "_invoke_verifier", fake_invoke_verifier)

    verification_path = run_benchmark._verify_results(
        result_file.name,
        dry_run=True,
        results_directory=results_dir,
        cache_directory=cache_dir,
        sleep=lambda _delay: None,
    )

    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    assert verification["mode"] == "single_shot"
    assert verification["results"][0]["mode"] == "single_shot"


def test_compare_keeps_analysis_modes_separate(monkeypatch, tmp_path, capsys):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    common = {
        "created_at": "2026-12-23T12:00:00+05:30",
        "cleaning_version": 3,
        "dataset": "superstore",
        "variant": "clean",
        "dry_run": False,
        "clean_on": True,
        "run_kind": "full",
        "provider_error_count": 0,
        "complete": True,
    }
    for mode in ("analyst", "single_shot"):
        (results_dir / f"{mode}.json").write_text(json.dumps({
            **common,
            "mode": mode,
            "results": [{"id": "q001", "status": "correct", "attempts": 1}],
        }), encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "RESULTS_DIRECTORY", results_dir)

    assert run_benchmark.main(["--compare"]) == 0

    output = capsys.readouterr().out
    assert "Mode" in output
    assert "analyst" in output
    assert "single_shot" in output


def test_model_preflight_rejects_unknown_model_without_key_lookup(monkeypatch):
    monkeypatch.setattr(
        run_benchmark,
        "load_api_key",
        lambda _provider: pytest.fail("unknown model must be rejected first"),
    )

    with pytest.raises(run_benchmark.BenchmarkPreflightError, match="not defined"):
        run_benchmark._preflight_model(
            "missing-model",
            {"known-model": {"provider": "gemini"}},
            dry_run=False,
        )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (run_benchmark.APIError(401, {"error": {"message": "unauthorized"}}), True),
        (run_benchmark.APIError(403, {"error": {"message": "forbidden"}}), True),
        (run_benchmark.APIError(503, {"error": {"message": "unavailable"}}), False),
    ],
)
def test_provider_auth_error_classifier(error, expected):
    assert run_benchmark._is_auth_api_error(error) is expected
