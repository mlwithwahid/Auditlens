from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float = field(default=0.0, compare=False)


class Provider(Protocol):
    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        """Generate a completion for the supplied messages."""
