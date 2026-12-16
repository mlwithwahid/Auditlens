from .types import Completion


class FakeProvider:
    """Deterministic provider used for tests and local development."""

    def __init__(self) -> None:
        self.call_count = 0

    @property
    def calls(self) -> int:
        return self.call_count

    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        del model
        self.call_count += 1
        input_tokens = sum(len(message.get("content", "")) for message in messages)
        return Completion(text="fake response", input_tokens=input_tokens, output_tokens=3)
