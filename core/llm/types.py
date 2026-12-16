from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        """Generate a completion for the supplied messages."""
