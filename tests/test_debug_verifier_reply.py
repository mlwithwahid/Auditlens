from core.llm import Completion, FakeProvider
from scripts.debug_verifier_reply import format_attempt


class LongReplyFakeProvider(FakeProvider):
    def complete(self, messages, model):
        completion = super().complete(messages, model)
        return Completion(
            text="x" * 601,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        )


def test_format_attempt_limits_raw_reply_and_shows_model_and_parse_error():
    provider = LongReplyFakeProvider()
    completion = provider.complete([{"role": "user", "content": "test"}], "fake-model")

    formatted = format_attempt(
        "fake-model",
        2,
        completion.text,
        "Verifier response did not match the required schema: <root> (union_tag_not_found).",
    )

    assert provider.calls == 1
    assert formatted == (
        "Attempt 2\n"
        "Model: fake-model\n"
        "RAW reply (first 600 characters):\n"
        f"{'x' * 600}\n"
        "Parse error: Verifier response did not match the required schema: "
        "<root> (union_tag_not_found)."
    )
