import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Mapping

import yaml
from dotenv import load_dotenv

from .fake import FakeProvider
from .gemini import GeminiProvider
from .types import Completion, Provider

logger = logging.getLogger("auditlens.llm")

DEFAULT_MODELS_FILE = Path(__file__).with_name("models.yaml")
DEFAULT_CACHE_DIR = Path("data/cache")
DEFAULT_SPEND_FILE = Path("data/spend.json")


class SpendLimitError(RuntimeError):
    """Raised when the persisted spend is already at the configured limit."""


class UnknownModelError(ValueError):
    """Raised when a requested model is absent from models.yaml."""


def load_api_key(provider: str) -> str | None:
    """Load runtime dotenv config; developers must not inspect or print the `.env` file."""
    load_dotenv()
    environment_name = {
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(provider)
    return os.getenv(environment_name) if environment_name else None


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(payload, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def _load_models(models_file: Path) -> dict[str, dict[str, object]]:
    with models_file.open("r", encoding="utf-8") as source:
        document = yaml.safe_load(source) or {}
    models = document.get("models", {})
    return models if isinstance(models, dict) else {}


def default_model(models_file: Path = DEFAULT_MODELS_FILE) -> str:
    """Return the single model marked as the default in the model configuration."""
    models = _load_models(Path(models_file))
    defaults = [
        name
        for name, config in models.items()
        if isinstance(config, dict) and config.get("default") is True
    ]
    if len(defaults) != 1:
        raise ValueError(
            f"Expected exactly one default model in {models_file}; found {len(defaults)}."
        )
    return defaults[0]


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    models_file: Path = DEFAULT_MODELS_FILE,
) -> float:
    models = _load_models(models_file)
    if model not in models:
        raise UnknownModelError(f"Unknown model: {model}")
    pricing = models[model]
    input_price = float(pricing["input_per_million"])
    output_price = float(pricing["output_per_million"])
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def _cache_key(model: str, messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMClient:
    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        spend_file: Path = DEFAULT_SPEND_FILE,
        models_file: Path = DEFAULT_MODELS_FILE,
        provider_registry: Mapping[str, Provider] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.spend_file = Path(spend_file)
        self.models_file = Path(models_file)
        if provider_registry is None:
            self.provider_registry = {
                "fake": FakeProvider(),
                "gemini": GeminiProvider(
                    api_key_loader=lambda: load_api_key("gemini"),
                    models_file=self.models_file,
                ),
            }
        else:
            self.provider_registry = dict(provider_registry)

    def _read_spend(self) -> float:
        if not self.spend_file.exists():
            return 0.0
        payload = json.loads(self.spend_file.read_text(encoding="utf-8"))
        return float(payload.get("total_usd", 0.0))

    def _write_spend(self, total: float) -> None:
        _atomic_write_json(self.spend_file, {"total_usd": total})

    def _check_spend_limit(self) -> None:
        limit = float(os.getenv("MAX_SPEND_USD", "5"))
        spend = self._read_spend()
        if spend >= limit:
            raise SpendLimitError(
                f"Spend limit of ${limit:.4f} reached; the persisted total is ${spend:.4f}. "
                "A call may overshoot the limit because exact cost is known only after completion."
            )

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        provider: Provider | None = None,
        *,
        use_cache: bool = True,
    ) -> Completion:
        models = _load_models(self.models_file)
        if model not in models:
            raise UnknownModelError(f"Unknown model: {model}")

        cache_path = self.cache_dir / f"{_cache_key(model, messages)}.json"
        if use_cache and cache_path.exists():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            completion = Completion(**payload, cost_usd=0.0)
            logger.info(
                "model=%s input_tokens=%d output_tokens=%d "
                "latency_ms=0.0 cost_usd=0.0 cache_hit=true",
                model,
                completion.input_tokens,
                completion.output_tokens,
            )
            return completion

        self._check_spend_limit()
        provider_name = str(models[model]["provider"])
        selected_provider = provider
        if selected_provider is None:
            selected_provider = self.provider_registry.get(provider_name)
            if selected_provider is None:
                raise ValueError(f"No provider registered for: {provider_name}")

        started = time.perf_counter()
        completion = selected_provider.complete(messages, model)
        latency_ms = (time.perf_counter() - started) * 1000
        cost = calculate_cost(
            model,
            completion.input_tokens,
            completion.output_tokens,
            self.models_file,
        )
        completion = Completion(
            text=completion.text,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            cost_usd=cost,
        )

        if use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, {
                "text": completion.text,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
            })

        total = self._read_spend() + cost
        self._write_spend(total)
        logger.info(
            "model=%s input_tokens=%d output_tokens=%d latency_ms=%.3f "
            "cost_usd=%.8f cache_hit=false",
            model,
            completion.input_tokens,
            completion.output_tokens,
            latency_ms,
            cost,
        )
        return completion


def chat(
    messages: list[dict[str, str]],
    model: str,
    *,
    provider: Provider | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    spend_file: Path = DEFAULT_SPEND_FILE,
    models_file: Path = DEFAULT_MODELS_FILE,
    provider_registry: Mapping[str, Provider] | None = None,
) -> Completion:
    client = LLMClient(
        cache_dir=cache_dir,
        spend_file=spend_file,
        models_file=models_file,
        provider_registry=provider_registry,
    )
    return client.chat(messages, model, provider=provider)
