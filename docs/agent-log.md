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

## 18-12-2026 - analyst contract audit
- Changed: none; Stage 1 was read-only
- Tests: not run; read-only audit
- Left open: approved code-side fixes applied in Stage 2

## 18-12-2026 - analyst sandbox contract alignment
- Changed: analyst schemas, Parquet df preload, stdout validation, AST import allow-list, pyarrow image pin, tests
- Tests: pytest -q 69 passed; ruff check . passed; Docker image rebuilt
- Left open: update user-owned prompt separately to match the finalized contract

## 18-12-2026 - benchmark runner
- Changed: added benchmark CLI, pure scoring module, FakeProvider tests, and ground-truth coverage check
- Tests: pytest -q 87 passed; ruff check . passed
- Left open: Gemini adapter does not expose temperature; internal retries keep its existing backoff

## 18-12-2026 - benchmark preflight and error handling
- Changed: shared dotenv key loading, model and spend preflight, provider error handling, free dry-run, summary recording gate
- Tests: pytest -q 106 passed; ruff check . passed; key availability check returned True
- Left open: Gemini adapter temperature remains unavailable; adapter unchanged

## 18-12-2026 - DuckDB crosscheck expansion
- Changed: added independent SQL checks for nine question IDs and top-three ranking details
- Tests: pytest -q 107 passed; ruff check . passed
- Left open: none

## 18-12-2026 - messy benchmark variants
- Changed: added deterministic generator and synthetic tests; generated ignored files in data/messy/
- Tests: pytest -q 110 passed; ruff check . passed; all 17 answerable results preserved after normalization
- Left open: benchmark runner variant selection remains a plan only

## 18-12-2026 - benchmark variant runs and comparison
- Changed: variant-aware benchmark inputs, source filename/profile handling, saved-results comparison, and mocked tests
- Tests: pytest -q 114 passed; ruff check . passed
- Left open: none

## 19-12-2026 - benchmark reporting
- Changed: corrected latency and status summaries; added offline failure reports and mocked tests
- Tests: pytest -q 122 passed; ruff check . passed
- Left open: none

## 19-12-2026 - benchmark result filtering and retries
- Changed: run metadata, latest-full comparison, provider-error retry merge, refusal/failure reporting, variant column headers, Gemini ConnectError retries, and mocked tests
- Tests: pytest -q 128 passed; ruff check . passed
- Left open: none

## 19-12-2026 - deterministic cleaning
- Changed: allow-listed cleaning, Pydantic logs, analyst profile summary, benchmark cleaning ablation, and synthetic tests
- Tests: pytest -q 135 passed; ruff check . passed
- Left open: none

## 19-12-2026 - Order Date parsing diagnosis
- Changed: appended this read-only diagnosis; no implementation or dataset changes
- Tests: not run; read-only diagnosis
- Left open: choose between cell-wise date cleaning, an explicit analyst parsing rule, or unparsed-count disclosure

## 20-12-2026 - date parsing and benchmark repeats
- Changed: core/cleaning/cleaner.py, scripts/run_benchmark.py, tests/test_cleaning.py, tests/test_benchmark.py, tests/test_sandbox.py, docs/agent-log.md
- Tests: pytest -q 143 passed (Docker); ruff check . passed
- Left open: none

## 20-12-2026 - frequency-preserving text normalization
- Changed: core/cleaning/cleaner.py, scripts/run_benchmark.py, tests/test_cleaning.py, tests/test_analyst.py, tests/test_benchmark.py, docs/agent-log.md
- Tests: pytest -q 145 passed; ruff check . passed
- Left open: none

## 20-12-2026 - verifier design
- Changed: docs/agent-log.md; approved multi-figure verifier design only
- Tests: not run; design-only stage
- Left open: implementation is a separate stage; verifier prompt, rules, and benchmark questions remain user-owned

## 20-12-2026 - verifier contracts and comparator
- Changed: core/verify models, comparator, SQL validator, ledger, cleaning-flag mapping, and tests/test_verify.py
- Tests: pytest -q 198 passed; ruff check . passed
- Left open: remove single_figure_questions_only from user-owned rules.yaml before loading; verifier prompt and execution integration remain future work

## 20-12-2026 - verifier contract audit
- Changed: appended this read-only audit entry; no verifier, prompt, rules, or eval files changed
- Tests: real rules loader and reply/SQL validator probes run; no full test suite
- Left open: apply the proposed rules/prompt edits and decide which SQL contract checks need code enforcement

## 20-12-2026 - verifier validation gates
- Changed: core/verify rules model, SQL table checks, cleaning gate, comparator comment, exports, and verifier tests
- Tests: pytest -q 207 passed; ruff check . passed
- Left open: SQL table checks are lexical; call pre_execution_gate before executing verifier SQL

## 20-12-2026 - verifier Stage B1
- Changed: verifier agent and fixed SQL runner, ledger metadata, cleaning version, and FakeProvider/Docker tests
- Tests: pytest -q 227 passed (Docker); ruff check . passed
- Left open: --verifier-model CLI deferred; list answers unsupported by design

## 20-12-2026 - verifier benchmark integration
- Changed: benchmark schema/CLI/cache/mutation, detailed verifier outcomes and per-claim latency, PII-safe text persistence, focused tests, and this log
- Tests: pytest -q 248 passed; ruff check . passed
- Left open: multi-row result values are omitted from cache to avoid saving dataset rows; mutation reports those claims as UNVERIFIABLE

## 21-12-2026 - shared verifier key loading
- Changed: verifier preflight/provider key loading, dotenv-disabled test fixture, shared-loader regression test
- Tests: pytest -q 249 passed; ruff check . passed
- Left open: mutation reports are cache-only and do not require a provider

## 21-12-2026 - unique benchmark output filenames
- Changed: counter-based exclusive result, verification, and mutation JSON outputs; fixed-clock regression coverage
- Tests: pytest -q passed twice (250 each); ruff check . passed
- Left open: none

## 21-12-2026 - verifier reply diagnostic
- Changed: added uncached verifier raw-reply diagnostic, FakeProvider output-format test, and this log
- Tests: pytest -q 251 passed (Docker); ruff check . passed
- Left open: run the diagnostic on the real model and approve any parsing fix

## 21-12-2026 - verifier reply robustness
- Changed: verifier parsing, failure-cache gating, ledger diagnostics/attempt counts, and focused tests
- Tests: pytest -q 261 passed (Docker); ruff check . passed
- Left open: none

## 21-12-2026 - verifier payload isolation
- Changed: scripts/run_benchmark.py and tests/test_benchmark.py; fixed verifier prompt selection and added --ids/--debug-payload
- Tests: pytest -q 263 passed (Docker); ruff check . passed
- Left open: none; response cache keys include model/messages and verifier calls bypass it


## 21-12-2026 - verifier infrastructure retries
- Changed: verifier retry/status/cache handling, claim-level metrics, cost reporting, --retry-not-run merge, and focused tests
- Tests: pytest -q 273 passed (Docker); ruff check . passed
- Left open: none

## 21-12-2026 - batch verification reports
- Changed: scripts/run_benchmark.py, tests/test_benchmark.py
- Tests: pytest -q 277 passed (Docker); ruff check . passed
- Left open: none

## 21-12-2026 - combined report metrics
- Changed: scripts/run_benchmark.py, tests/test_benchmark.py
- Tests: pytest -q 280 passed (Docker); ruff check . passed
- Left open: none

## 21-12-2026 - first usable AuditLens flow
- Changed: core/service.py, core/agents/analyst.py, apps/api/main.py, apps/ui/streamlit_app.py
  requirements.txt, README.md, tests/test_api.py, tests/test_service.py, tests/test_service_e2e.py
- Tests: pytest -q 293 passed (Docker); ruff check . passed
- Left open: none

## 21-12-2026 - profile payload and PII masking
- Changed: core/ingest/pii.py, profile.py, __init__.py; core/verify/agent.py, __init__.py; scripts/benchmark_verification.py, run_benchmark.py; tests/test_ingest.py, test_analyst.py, test_benchmark.py
- Tests: pytest -q 296 passed (Docker); ruff check . passed
- Left open: no profile truncation found; h007's refusal needs run/model-level diagnosis.

## 23-12-2026 - single-shot baseline and ablation report
- Changed: core/baselines/single_shot.py, scripts/run_benchmark.py, scripts/ablation_report.py, focused tests
- Tests: pytest -q 309 passed (Docker); ruff check . passed
- Left open: author single_shot_system.txt, then run and verify the four real setups
