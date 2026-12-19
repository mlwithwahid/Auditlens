import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from core.agents import Figure, RefusalResponse
from core.llm.gemini import GeminiRateLimitError, GeminiTimeoutError, MissingAPIKeyError
from core.llm.types import Completion
from eval.ground_truth import GROUND_TRUTH, GROUND_TRUTH_HR
from scripts import run_benchmark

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


def _configure_dry_run(monkeypatch, tmp_path, questions):
    runtime = _synthetic_runtime(tmp_path, questions)
    monkeypatch.setattr(
        run_benchmark,
        "DATASET_RUNTIMES",
        {"superstore": runtime, "hr": runtime},
    )
    prompt_file = tmp_path / "analyst_system.txt"
    prompt_file.write_text("Test prompt", encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "DEFAULT_PROMPT_FILE", prompt_file)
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
    assert args.ids == ["h001", "h002"]
    assert args.dry_run
    assert args.model == "fake-small"
    assert args.resume == Path("previous.json")
    assert args.label == "smoke"
    assert args.record
    assert args.variant == "superstore_format_noise"
    assert args.compare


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
    assert summary["average_latency"] == 8
    assert "Invalid-output: 2/10 (20.0%); ids: q005, q006" in output
    assert "Provider-error: 1/10 (10.0%); ids: q008" in output
    assert "Average latency: 8.0s" in output
    assert "Budget-stopped: 1/10 (10.0%); ids: q009" in output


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
    assert len(failure_line.split("| error=", 1)[1].split(" | error_category=", 1)[0]) == 120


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
    first_results = json.loads(first_path.read_text(encoding="utf-8"))["results"]
    assert first_results[0]["status"] == "wrongly_refused"
    assert first_results[0]["variant"] == "clean"
    assert first_results[0]["cost"] == 0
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
        def run(self, _path, _question):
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
    assert results[1]["status"] == "wrongly_refused"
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
        def run(self, _path, _question):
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
        def run(self, _path, _question):
            return RefusalResponse(type="refusal", message="Not answering")

    monkeypatch.setattr(
        run_benchmark,
        "_prepare_agent",
        lambda *_args, **_kwargs: (TestAgent(), TestRecorder()),
    )
    run_benchmark.run_benchmark(
        dataset="superstore",
        results_directory=tmp_path / "results",
        summary_file=summary_file,
    )

    content = summary_file.read_text(encoding="utf-8")
    assert "Benchmark summary (variant: clean)" in content
    assert "variant: clean; label: unlabeled" in content
    assert "Wrongly-refused 1/1 (100.0%); ids: q001" in content
    assert "Attempts > 1: 1/1 (100.00%)" in content


def test_compare_reads_saved_results_without_model_or_provider_setup(
    monkeypatch, tmp_path, capsys
):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "clean.json").write_text(json.dumps({
        "dataset": "superstore",
        "results": [
            {"id": "q001", "status": "correct", "attempts": 2},
            {"id": "q002", "status": "wrong_answer", "attempts": 1},
        ],
    }), encoding="utf-8")
    (results_dir / "messy.json").write_text(json.dumps({
        "dataset": "superstore",
        "variant": "superstore_format_noise",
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
