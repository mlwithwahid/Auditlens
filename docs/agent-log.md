## 16-12-2026 - ingestion and profiling
- Changed: core/ingest loaders, PII helpers, profiling models, synthetic tests, approved dependencies
- Tests: ingest tests 8 passed; ruff check clean; full pytest 19 passed, 2 eval benchmark failures
- Left open: q005 ground-truth/test mismatch under eval/; eval files kept unchanged

## 16-12-2026 - Docker sandbox
- Changed: sandbox runner, AST defense-in-depth checker, Docker image, tests, pytest marker
- Tests: pytest -q 33 passed with Docker; ruff check . clean
- Left open: none

## 17-12-2026 - benchmark SQL crosscheck
- Changed: added independent DuckDB crosscheck script and synthetic tests
- Tests: pytest -q 41 passed; ruff check . clean
- Left open: none

## 17-12-2026 - Gemini provider adapter
- Changed: added Gemini provider, pricing, key-check script, mocked tests, and SDK dependency
- Tests: pytest -q 49 passed; ruff check . clean
- Left open: none

## 17-12-2026 - Gemini request timeout
- Changed: added YAML-configured Gemini request timeout and mocked coverage
- Tests: pytest -q 51 passed; ruff check . clean
- Left open: none

## 17-12-2026 - Gemini flash-lite default
- Changed: added flash-lite pricing/default and 504 timeout conversion coverage
- Tests: pytest -q 54 passed; ruff check . clean
- Left open: none

## 17-12-2026 - analyst agent scaffold
- Changed: added analyst agent flow, response/figure validation, and focused tests
- Tests: pytest -q 62 passed; ruff check . clean
- Left open: analyst_system.txt intentionally absent for user-authored prompt
