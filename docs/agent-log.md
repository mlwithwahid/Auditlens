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
