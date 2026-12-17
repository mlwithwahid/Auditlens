"""Send one tiny request to the configured Gemini model."""

import tempfile
import time
from pathlib import Path

from core.llm import LLMClient
from core.llm.client import DEFAULT_MODELS_FILE, _load_models


def main() -> None:
    models = _load_models(DEFAULT_MODELS_FILE)
    default_models = [
        name
        for name, config in models.items()
        if config.get("provider") == "gemini" and config.get("default") is True
    ]
    if len(default_models) != 1:
        raise SystemExit(
            "Expected exactly one default Gemini model in core/llm/models.yaml."
        )
    model = default_models[0]

    with tempfile.TemporaryDirectory() as cache_dir:
        client = LLMClient(cache_dir=Path(cache_dir))
        started = time.perf_counter()
        completion = client.chat(
            [{"role": "user", "content": "Reply with OK."}],
            model,
        )
        latency_ms = (time.perf_counter() - started) * 1000

    print(f"Reply: {completion.text}")
    print(f"Input tokens: {completion.input_tokens}")
    print(f"Output tokens: {completion.output_tokens}")
    print(f"Latency: {latency_ms:.2f} ms")


if __name__ == "__main__":
    main()
