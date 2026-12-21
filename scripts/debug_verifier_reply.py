"""Print raw verifier replies and parse errors without caching the replies."""

import argparse
import tempfile
from pathlib import Path
from typing import Sequence

import yaml

from core.cleaning import clean_table
from core.ingest import load_table, profile
from core.llm.client import DEFAULT_MODELS_FILE, default_model, load_api_key
from core.llm.gemini import GeminiProvider
from core.llm.types import Provider
from core.verify import DEFAULT_PROMPT_FILE, VerifierAgent, VerifierOutputError
from core.verify.agent import parse_verifier_reply

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
QUESTION_FILES = {
    "superstore": REPOSITORY_ROOT / "eval" / "questions.yaml",
    "hr": REPOSITORY_ROOT / "eval" / "questions_hr.yaml",
}


def format_attempt(
    model: str,
    attempt: int,
    raw_reply: str,
    parse_error: str,
) -> str:
    return (
        f"Attempt {attempt}\n"
        f"Model: {model}\n"
        f"RAW reply (first 600 characters):\n{raw_reply[:600]}\n"
        f"Parse error: {parse_error}"
    )


def _load_question(dataset: str, question_id: str) -> tuple[Path, str]:
    config_path = QUESTION_FILES[dataset]
    with config_path.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")

    raw_file = config.get("raw_file")
    questions = config.get("questions")
    if not isinstance(raw_file, str) or not isinstance(questions, list):
        raise ValueError(f"Invalid dataset configuration in {config_path}.")

    question = next(
        (
            item for item in questions
            if isinstance(item, dict) and item.get("id") == question_id
        ),
        None,
    )
    if question is None:
        raise ValueError(f"Question {question_id!r} was not found in {config_path}.")
    text = question.get("question")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Question {question_id!r} has no question text.")

    return REPOSITORY_ROOT / raw_file, text


def diagnose_verifier_reply(
    dataset: str,
    question_id: str,
    *,
    provider: Provider | None = None,
) -> None:
    dataset_path, question = _load_question(dataset, question_id)
    model = default_model(DEFAULT_MODELS_FILE)
    if provider is None:
        provider = GeminiProvider(
            api_key_loader=lambda: load_api_key("gemini"),
            models_file=DEFAULT_MODELS_FILE,
        )

    verifier = VerifierAgent(
        provider=provider,
        verifier_model=model,
        prompt_file=DEFAULT_PROMPT_FILE,
        models_file=DEFAULT_MODELS_FILE,
    )
    prompt = verifier._load_prompt()
    print(f"System prompt character count: {len(prompt)}")
    print(f"System prompt first 120 characters: {prompt[:120]}")

    dataset_frame = load_table(dataset_path)
    with tempfile.TemporaryDirectory(prefix="auditlens-verifier-debug-") as work_dir:
        cleaning = clean_table(dataset_frame, "verifier", work_dir)
        profile_payload = profile(
            cleaning.dataframe,
            cleaning_logs=cleaning.logs,
            cleaning_enabled=True,
        ).model_dump(mode="json")
        cleaning_summary = profile_payload.pop("cleaning_summary")
        messages = verifier.messages(question, profile_payload, cleaning_summary)

        for attempt in range(1, 3):
            completion = provider.complete(messages, model)
            try:
                parse_verifier_reply(completion.text)
            except VerifierOutputError as error:
                parse_error = str(error)
                print(format_attempt(model, attempt, completion.text, parse_error))
                if attempt == 1:
                    messages = [
                        *messages,
                        {
                            "role": "user",
                            "content": (
                                "Previous verifier response was invalid: "
                                f"{parse_error}"
                            ),
                        },
                    ]
                else:
                    break
            else:
                print(format_attempt(
                    model,
                    attempt,
                    completion.text,
                    "None (reply matched the required schema)",
                ))
                break


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(QUESTION_FILES), required=True)
    parser.add_argument("--question-id", required=True)
    args = parser.parse_args(argv)
    diagnose_verifier_reply(args.dataset, args.question_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
