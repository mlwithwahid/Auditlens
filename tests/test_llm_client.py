import json
import logging

import pytest

from core.llm import (
    Completion,
    FakeProvider,
    LLMClient,
    SpendLimitError,
    UnknownModelError,
    calculate_cost,
    chat,
)

MESSAGES = [{"role": "user", "content": "hello"}]


class FixedProvider:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        del messages, model
        self.calls += 1
        return Completion(text="fixed response", input_tokens=100, output_tokens=200)


def test_second_identical_call_uses_cache(tmp_path):
    provider = FakeProvider()

    first = chat(
        MESSAGES,
        "fake-small",
        provider=provider,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )
    second = chat(
        MESSAGES,
        "fake-small",
        provider=provider,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )

    assert first == second
    assert provider.calls == 1


def test_model_or_messages_change_cache_key(tmp_path):
    provider = FakeProvider()

    chat(
        MESSAGES,
        "fake-small",
        provider=provider,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )
    chat(
        [{"role": "user", "content": "different"}],
        "fake-small",
        provider=provider,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )
    chat(
        MESSAGES,
        "fake-large",
        provider=provider,
        cache_dir=tmp_path / "cache",
        spend_file=tmp_path / "spend.json",
    )

    assert provider.calls == 3
    assert len(list((tmp_path / "cache").glob("*.json"))) == 3


def test_spend_limit_is_checked_before_provider(tmp_path):
    provider = FakeProvider()
    spend_file = tmp_path / "spend.json"
    spend_file.write_text(json.dumps({"total_usd": 5.0}), encoding="utf-8")

    with pytest.raises(SpendLimitError):
        chat(
            MESSAGES,
            "fake-small",
            provider=provider,
            cache_dir=tmp_path / "cache",
            spend_file=spend_file,
        )

    assert provider.calls == 0


def test_cost_is_computed_from_models_yaml():
    cost = calculate_cost("fake-small", input_tokens=100, output_tokens=200)
    assert cost == pytest.approx(0.00009)


def test_spend_persists_across_client_instances(tmp_path):
    spend_file = tmp_path / "spend.json"
    provider = FixedProvider()
    first = LLMClient(cache_dir=tmp_path / "cache-one", spend_file=spend_file)
    second = LLMClient(cache_dir=tmp_path / "cache-two", spend_file=spend_file)

    first.chat(MESSAGES, "fake-small", provider=provider)
    second.chat([{"role": "user", "content": "another call"}], "fake-small", provider=provider)

    payload = json.loads(spend_file.read_text(encoding="utf-8"))
    assert payload["total_usd"] == pytest.approx(0.00018)


def test_cached_calls_do_not_increase_spend(tmp_path):
    spend_file = tmp_path / "spend.json"
    provider = FixedProvider()
    client = LLMClient(cache_dir=tmp_path / "cache", spend_file=spend_file)

    client.chat(MESSAGES, "fake-small", provider=provider)
    spend_after_call = json.loads(spend_file.read_text(encoding="utf-8"))["total_usd"]
    client.chat(MESSAGES, "fake-small", provider=provider)

    assert provider.calls == 1
    assert json.loads(spend_file.read_text(encoding="utf-8"))["total_usd"] == spend_after_call


def test_call_without_response_cache_always_reaches_provider(tmp_path):
    provider = FixedProvider()
    client = LLMClient(cache_dir=tmp_path / "cache", spend_file=tmp_path / "spend.json")

    client.chat(MESSAGES, "fake-small", provider=provider, use_cache=False)
    client.chat(MESSAGES, "fake-small", provider=provider, use_cache=False)

    assert provider.calls == 2
    assert not list((tmp_path / "cache").glob("*.json"))


def test_unknown_model_has_clear_error(tmp_path):
    provider = FakeProvider()

    with pytest.raises(UnknownModelError, match="Unknown model: missing-model"):
        chat(
            MESSAGES,
            "missing-model",
            provider=provider,
            cache_dir=tmp_path / "cache",
            spend_file=tmp_path / "spend.json",
        )


def test_log_output_contains_no_message_text(tmp_path, caplog):
    provider = FakeProvider()

    with caplog.at_level(logging.INFO, logger="auditlens.llm"):
        chat(
            [{"role": "user", "content": "secret message text"}],
            "fake-small",
            provider=provider,
            cache_dir=tmp_path / "cache",
            spend_file=tmp_path / "spend.json",
        )

    assert "secret message text" not in caplog.text
    assert "model=fake-small" in caplog.text
