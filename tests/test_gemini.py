import json

import pytest
from google.genai.errors import APIError
from httpx2 import ConnectError, TimeoutException

from core.llm import (
    Completion,
    GeminiConfigurationError,
    GeminiProvider,
    GeminiRateLimitError,
    GeminiTimeoutError,
    LLMClient,
    MissingAPIKeyError,
    calculate_cost,
)
from scripts import check_key


class MockModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate_content(self, *, model, contents):
        self.calls.append((model, contents))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class MockClient:
    def __init__(self, responses):
        self.models = MockModels(responses)
        self.closed = False

    def close(self):
        self.closed = True


class MockResponse:
    text = "mock reply"

    class Usage:
        prompt_token_count = 11
        candidates_token_count = 4
        thoughts_token_count = 3

    usage_metadata = Usage()


def test_gemini_completion_includes_thinking_tokens(monkeypatch):
    mock_client = MockClient([MockResponse()])
    client_options = []

    def create_client(**kwargs):
        client_options.append(kwargs)
        return mock_client

    monkeypatch.setattr("core.llm.gemini.genai.Client", create_client)
    provider = GeminiProvider(api_key_loader=lambda: "test-key")

    completion = provider.complete(
        [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}],
        "gemini-3.8-flash",
    )

    assert completion == Completion(text="mock reply", input_tokens=11, output_tokens=7)
    assert mock_client.models.calls[0] == (
        "gemini-3.8-flash",
        [
            {"role": "user", "parts": [{"text": "question"}]},
            {"role": "model", "parts": [{"text": "answer"}]},
        ],
    )
    assert mock_client.closed
    assert client_options[0]["api_key"] == "test-key"
    assert client_options[0]["http_options"].timeout == 30000
    assert client_options[0]["http_options"].retry_options.attempts == 1


def test_request_timeout_is_read_from_models_config(monkeypatch, tmp_path):
    mock_client = MockClient([MockResponse()])
    client_options = []
    models_file = tmp_path / "models.yaml"
    models_file.write_text(
        "models:\n"
        "  gemini-3.8-flash:\n"
        "    request_timeout_ms: 45000\n",
        encoding="utf-8",
    )

    def create_client(**kwargs):
        client_options.append(kwargs)
        return mock_client

    monkeypatch.setattr("core.llm.gemini.genai.Client", create_client)
    GeminiProvider(
        api_key_loader=lambda: "test-key",
        models_file=models_file,
    ).complete([{"role": "user", "content": "question"}], "gemini-3.8-flash")

    assert client_options[0]["http_options"].timeout == 45000


def test_missing_request_timeout_configuration_is_clear(monkeypatch, tmp_path):
    mock_client = MockClient([MockResponse()])
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    models_file = tmp_path / "models.yaml"
    models_file.write_text("models: {}\n", encoding="utf-8")

    with pytest.raises(GeminiConfigurationError, match="request_timeout_ms"):
        GeminiProvider(
            api_key_loader=lambda: "test-key",
            models_file=models_file,
        ).complete([{"role": "user", "content": "question"}], "gemini-3.8-flash")

    assert not mock_client.models.calls


def test_missing_key_fails_before_client_creation(monkeypatch):
    def unexpected_client(**kwargs):
        pytest.fail("Gemini client should not be created without a key")

    monkeypatch.setattr("core.llm.gemini.genai.Client", unexpected_client)

    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY is missing"):
        GeminiProvider(api_key_loader=lambda: None).complete(
            [{"role": "user", "content": "question"}],
            "gemini-3.8-flash",
        )


def test_system_role_is_not_sent_as_a_prompt():
    with pytest.raises(ValueError, match="Unsupported Gemini message role"):
        GeminiProvider(api_key_loader=lambda: "test-key").complete(
            [{"role": "system", "content": "not supplied by this adapter"}],
            "gemini-3.8-flash",
        )


def test_rate_limit_retries_at_most_twice(monkeypatch):
    mock_client = MockClient(
        [APIError(429, {"error": {"message": "rate limited"}})] * 3
    )
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    monkeypatch.setattr("core.llm.gemini.time.sleep", lambda _: None)

    with pytest.raises(GeminiRateLimitError, match="after 2 retries"):
        GeminiProvider(api_key_loader=lambda: "test-key").complete(
            [{"role": "user", "content": "question"}],
            "gemini-3.8-flash",
        )

    assert len(mock_client.models.calls) == 3
    assert mock_client.closed


def test_504_deadline_retries_then_returns_completion(monkeypatch):
    deadline_error = APIError(
        504,
        {"error": {"status": "DEADLINE_EXCEEDED", "message": "deadline exceeded"}},
    )
    mock_client = MockClient([deadline_error, deadline_error, MockResponse()])
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    monkeypatch.setattr("core.llm.gemini.time.sleep", lambda _: None)

    completion = GeminiProvider(api_key_loader=lambda: "test-key").complete(
        [{"role": "user", "content": "question"}],
        "gemini-3.5-flash-lite",
    )

    assert completion.text == "mock reply"
    assert len(mock_client.models.calls) == 3


def test_flash_lite_is_default_with_configured_prices_and_timeout():
    models = check_key._load_models(check_key.DEFAULT_MODELS_FILE)
    flash_lite = models["gemini-3.5-flash-lite"]

    assert flash_lite["provider"] == "gemini"
    assert flash_lite["default"] is True
    assert flash_lite["request_timeout_ms"] == 30000
    assert models["gemini-3.8-flash"]["provider"] == "gemini"
    assert "default" not in models["gemini-3.8-flash"]
    assert calculate_cost(
        "gemini-3.5-flash-lite",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    ) == pytest.approx(2.8)


def test_504_deadline_after_two_retries_raises_timeout_error(monkeypatch):
    deadline_error = APIError(
        504,
        {"error": {"status": "DEADLINE_EXCEEDED", "message": "deadline exceeded"}},
    )
    mock_client = MockClient([deadline_error] * 3)
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    monkeypatch.setattr("core.llm.gemini.time.sleep", lambda _: None)

    with pytest.raises(GeminiTimeoutError, match="504 DEADLINE_EXCEEDED.*after 2 retries"):
        GeminiProvider(api_key_loader=lambda: "test-key").complete(
            [{"role": "user", "content": "question"}],
            "gemini-3.5-flash-lite",
        )

    assert len(mock_client.models.calls) == 3
    assert mock_client.closed


def test_timeout_retries_and_then_returns_completion(monkeypatch):
    mock_client = MockClient(
        [
            TimeoutException("request timed out"),
            TimeoutException("request timed out"),
            MockResponse(),
        ]
    )
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    monkeypatch.setattr("core.llm.gemini.time.sleep", lambda _: None)

    completion = GeminiProvider(api_key_loader=lambda: "test-key").complete(
        [{"role": "user", "content": "question"}],
        "gemini-3.8-flash",
    )

    assert completion.output_tokens == 7
    assert len(mock_client.models.calls) == 3


def test_timeout_error_after_two_retries(monkeypatch):
    mock_client = MockClient(
        [
            TimeoutException("request timed out"),
            TimeoutException("request timed out"),
            TimeoutException("request timed out"),
        ]
    )
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    monkeypatch.setattr("core.llm.gemini.time.sleep", lambda _: None)

    with pytest.raises(GeminiTimeoutError, match="after 2 retries"):
        GeminiProvider(api_key_loader=lambda: "test-key").complete(
            [{"role": "user", "content": "question"}],
            "gemini-3.8-flash",
        )

    assert len(mock_client.models.calls) == 3
    assert mock_client.closed


def test_connect_error_retries_twice_then_propagates(monkeypatch):
    connect_error = ConnectError("connection dropped")
    mock_client = MockClient([connect_error, connect_error, connect_error])
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    monkeypatch.setattr("core.llm.gemini.time.sleep", lambda _: None)

    with pytest.raises(ConnectError) as raised:
        GeminiProvider(api_key_loader=lambda: "test-key").complete(
            [{"role": "user", "content": "question"}],
            "gemini-3.8-flash",
        )

    assert raised.value is connect_error
    assert len(mock_client.models.calls) == 3
    assert mock_client.closed


def test_default_registry_preserves_cache_and_spend_accounting(monkeypatch, tmp_path):
    mock_client = MockClient([MockResponse()])
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("core.llm.gemini.genai.Client", lambda **kwargs: mock_client)
    client = LLMClient(
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )
    messages = [{"role": "user", "content": "question"}]

    first = client.chat(messages, "gemini-3.8-flash")
    second = client.chat(messages, "gemini-3.8-flash")

    assert first == second
    assert len(mock_client.models.calls) == 1
    assert json.loads((tmp_path / "spend.json").read_text(encoding="utf-8"))[
        "total_usd"
    ] == pytest.approx((11 * 0.75 + 7 * 3.75) / 1_000_000)


def test_check_key_prints_only_reply_counts_and_latency(monkeypatch, capsys):
    class MockLLMClient:
        def __init__(self, *, cache_dir):
            assert cache_dir.exists()

        def chat(self, messages, model):
            assert messages == [{"role": "user", "content": "Reply with OK."}]
            assert model == "gemini-3.5-flash-lite"
            return Completion(text="OK", input_tokens=2, output_tokens=1)

    monkeypatch.setattr(
        check_key,
        "_load_models",
        lambda _: {
            "gemini-3.8-flash": {"provider": "gemini"},
            "gemini-3.5-flash-lite": {"provider": "gemini", "default": True},
        },
    )
    monkeypatch.setattr(check_key, "LLMClient", MockLLMClient)

    check_key.main()

    output = capsys.readouterr().out.splitlines()
    assert output[:3] == ["Reply: OK", "Input tokens: 2", "Output tokens: 1"]
    assert output[3].startswith("Latency: ")
    assert len(output) == 4
