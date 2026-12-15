# Project: AuditLens
A data-analyst agent. Users upload CSV/Excel files and ask questions. An analyst agent writes pandas code that runs in a locked-down Docker sandbox (no network, read-only, 512 MB, 20 s timeout). A separate verifier agent recomputes each figure independently via DuckDB SQL without seeing the analyst's code. A claims ledger links each number to its code and a status (VERIFIED, MISMATCH, UNVERIFIABLE). The report writer may cite numbers only through {{claim:id}} placeholders.

## Stack
Python 3.12, FastAPI, Pydantic v2, Streamlit, pandas, DuckDB, SQLite, LangGraph, Docker, pytest, ruff. Windows 11, PowerShell.

## Rules
- Build one small piece at a time; show a short plan before writing code.
- I write the system prompts, benchmark questions, ground truth, and verifier comparison rules. Leave clear TODO comments for those; do not invent them.
- No LLM provider is hardcoded. Providers sit behind one interface; prices live in core/llm/models.yaml.
- Ask before adding any dependency.
- Add a pytest for every module. Keep functions small and typed.
- Explain what each new file does in 3-5 lines.
- Never read, print, or commit secrets. API keys come from environment variables only.
- Do not use real customer data.
- Push back if something is unsafe or over-scoped.