# AuditLens: project context

## What it is
A data-analyst agent. Users upload messy CSV/Excel files and ask questions in plain language.
1. Profile the data and propose cleaning steps (deterministic, allow-listed ops, every change logged).
2. An analyst agent writes pandas code that runs in a locked-down Docker sandbox (no network, read-only filesystem, 512 MB, 20 s timeout, non-root).
3. A separate verifier agent recomputes each figure independently with DuckDB SQL, without ever seeing the analyst's code.
4. A claims ledger links every number to its code and a status: VERIFIED, MISMATCH, or UNVERIFIABLE.
5. The report writer may cite numbers only through {{claim:id}} placeholders. A post-check flags any number in the text that does not trace to a claim.
Everything is measured on a benchmark (accuracy, unsupported figures, verifier catch rate, prompt-injection success, cost, latency).

## Environment
- Windows 11, PowerShell, VS Code, Python 3.12, virtualenv in .venv (already created and active in the terminal).
- Laptop: i5, about 8 GB RAM, no GPU. Models are used through APIs only. No local LLMs.
- Docker Desktop is installed; sandbox network isolation is verified.
- Installed: fastapi, uvicorn, pandas, duckdb, pydantic (v2), pytest, ruff, python-dotenv, pyyaml.
- pyproject.toml: ruff rules E, F, I, B with line length 100; pytest testpaths=tests, pythonpath=".".
- Datasets (gitignored): data/raw/superstore.csv and data/raw/hr_attrition.csv.

## Repo layout
apps/api, apps/ui, core/{ingest,cleaning,agents,sandbox,ledger,llm}, eval, tests, scripts, docs, docker

## Already done
Repo, venv, GitHub push, smoke test, dataset inspection script (scripts/inspect_datasets.py), first benchmark files in eval/ (written by me).

## Rules
- Build one small piece at a time. Show a short plan first and wait for my OK before writing code.
- I write: all LLM system prompts, benchmark questions and ground truth (eval/questions.yaml, eval/ground_truth.py), the verifier's comparison rules, and the prompt-injection attack list. Leave clear TODO comments for these. Never invent or edit them.
- Ask before adding any dependency.
- Every module gets a pytest. Typed, small functions. `pytest -q` and `ruff check .` must pass before a task is done.
- No LLM provider is hardcoded. Providers sit behind one interface; prices live in core/llm/models.yaml.
- Never read, print, log, or commit secrets. API keys come from environment variables only. Never open .env.
- No real customer data. Public or synthetic datasets only.
- Explain each new file in 3-5 lines. Push back if something is unsafe or over-scoped.

- When a task is finished, append a short entry to docs/agent-log.md, max 6 lines:
  ## DD-MM-YYYY - task name
  - Changed: files created or edited
  - Tests: pytest and ruff result
  - Left open: TODOs or decisions for me
  Never edit earlier entries.