import os
import time
from collections.abc import Callable
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from httpx2 import ConnectError, TimeoutException

from .types import Completion

DEFAULT_MODELS_FILE = Path(__file__).with_name("models.yaml")
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 0.25


class MissingAPIKeyError(RuntimeError):
    """Raised when the Gemini API key is not configured."""


class GeminiRateLimitError(RuntimeError):
    """Raised when Gemini continues rate limiting after retries."""


class GeminiTimeoutError(RuntimeError):
    """Raised when Gemini requests time out after retries."""


class GeminiResponseError(RuntimeError):
    """Raised when Gemini returns no usable text or token usage."""


class GeminiConfigurationError(RuntimeError):
    """Raised when a Gemini model has invalid timeout configuration."""


def _load_api_key() -> str | None:
    load_dotenv()
    return os.getenv("GEMINI_API_KEY")


class GeminiProvider:
    """Gemini implementation of the shared completion provider interface."""

    def __init__(
        self,
        api_key_loader: Callable[[], str | None] = _load_api_key,
        models_file: Path = DEFAULT_MODELS_FILE,
        *,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        self.api_key_loader = api_key_loader
        self.models_file = Path(models_file)
        self.max_retries = max_retries

    def complete(self, messages: list[dict[str, str]], model: str) -> Completion:
        api_key = self.api_key_loader()
        if not api_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is missing. Set it in the environment or your .env file."
            )

        contents = self._convert_messages(messages)
        timeout_ms = self._request_timeout_ms(model)
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
        try:
            response = self._generate_content(
                client,
                contents,
                model,
                max_retries=self.max_retries,
            )
        finally:
            client.close()

        usage = response.usage_metadata
        if usage is None:
            raise GeminiResponseError("Gemini response omitted token usage metadata.")
        if usage.prompt_token_count is None or usage.candidates_token_count is None:
            raise GeminiResponseError("Gemini response omitted input or output token counts.")
        if response.text is None:
            raise GeminiResponseError("Gemini response contained no text.")

        thinking_tokens = usage.thoughts_token_count or 0
        return Completion(
            text=response.text,
            input_tokens=usage.prompt_token_count,
            output_tokens=usage.candidates_token_count + thinking_tokens,
        )

    @staticmethod
    def _convert_messages(messages: list[dict[str, str]]) -> list[dict[str, object]]:
        contents = []
        for message in messages:
            role = message.get("role")
            if role == "user":
                gemini_role = "user"
            elif role in {"assistant", "model"}:
                gemini_role = "model"
            else:
                raise ValueError(f"Unsupported Gemini message role: {role!r}")
            contents.append(
                {
                    "role": gemini_role,
                    "parts": [{"text": message.get("content", "")}],
                }
            )
        return contents

    def _request_timeout_ms(self, model: str) -> int:
        with self.models_file.open("r", encoding="utf-8") as source:
            document = yaml.safe_load(source) or {}
        models = document.get("models", {}) if isinstance(document, dict) else {}
        model_config = models.get(model) if isinstance(models, dict) else None
        timeout_ms = (
            model_config.get("request_timeout_ms")
            if isinstance(model_config, dict)
            else None
        )
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise GeminiConfigurationError(
                f"Model {model!r} must define a positive integer request_timeout_ms "
                f"in {self.models_file}."
            )
        return timeout_ms

    @staticmethod
    def _generate_content(
        client: genai.Client,
        contents: list[dict[str, object]],
        model: str,
        *,
        max_retries: int = MAX_RETRIES,
    ) -> types.GenerateContentResponse:
        for retry in range(max_retries + 1):
            try:
                return client.models.generate_content(model=model, contents=contents)
            except errors.APIError as exc:
                if exc.code == 429:
                    if retry == max_retries:
                        raise GeminiRateLimitError(
                            "Gemini rate limit (HTTP 429) persisted after "
                            f"{max_retries} retries."
                        ) from exc
                elif exc.code == 504:
                    if retry == max_retries:
                        raise GeminiTimeoutError(
                            "Gemini deadline exceeded (HTTP 504 DEADLINE_EXCEEDED) "
                            f"after {max_retries} retries."
                        ) from exc
                else:
                    raise
            except ConnectError:
                if retry == max_retries:
                    raise
            except (TimeoutError, TimeoutException) as exc:
                if retry == max_retries:
                    raise GeminiTimeoutError(
                        f"Gemini request timed out after {max_retries} retries."
                    ) from exc
            if retry < max_retries:
                time.sleep(RETRY_BACKOFF_SECONDS * (retry + 1))

        raise RuntimeError("Gemini retry loop ended unexpectedly.")
