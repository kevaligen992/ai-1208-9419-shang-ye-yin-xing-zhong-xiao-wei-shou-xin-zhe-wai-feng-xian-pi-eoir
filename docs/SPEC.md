# Service Specification

## Data Contracts

### Application Event

Each intake payload submitted to a cohort contains:

- `application_id` (str): Unique idempotency key for the loan application.
- `cohort_id` (str): Portfolio cohort identifier (for example, `retail_east`, `mfg_south`).
- `industry` (str): SME industry classification code.
- `origination_ts` (int): Unix epoch seconds when the application was submitted.
- `fold_id` (int): Out-of-fold partition identifier.
- `raw_logit` (float): Raw risk model score prior to probability calibration.
- `revenue_amount` (float | null): Reported annual revenue in the declared unit.
- `debt_amount` (float | null): Reported total liabilities in the declared unit.
- `currency_unit` (str): One of `CNY_YUAN`, `CNY_WAN`, `CNY_MILLION`, `USD_K`, `HKD_WAN`.
- `financial_state` (str): Explicit state tag (`OBSERVED`, `MISSING_FINANCIAL`, `ZERO_LIABILITY`, `WRITEOFF_ANOMALY`).
- `approval_propensity` (float): Historical funding propensity estimate in `(0, 1]`.
- `thin_file` (bool): Whether the borrower has limited bureau history.
- `outcome_ts` (int | null): Optional repayment observation timestamp.
- `defaulted` (bool | null): Optional observed default outcome.

### Decision Verdict

Every evaluated application produces an `UnderwritingDecision`:

- `decision_id` (str): Deterministic record identifier.
- `application_id` (str): Application idempotency key.
- `cohort_id` (str): Cohort identifier.
- `scorecard_version` (str): Active scorecard version used for evaluation.
- `scorecard_revision` (int): Optimistic lock revision at decision time.
- `calibrated_pd` (float): Calibrated probability of default in `[0, 1]`.
- `verdict` (str): `APPROVE`, `MANUAL_REVIEW`, `DECLINE`, or `DRIFT_HOLD`.
- `status` (str): `ACTIVE` or `SUPERSEDED_STALE`.
- `reason_codes` (list[str]): Ordered underwriting diagnostics.

## HTTP API

The HTTP server binds to port `8000` inside the container (mapped to `18318` on the host):

- `GET /healthz`: Returns service health, active scorecard version, and SQLite WAL status.
- `GET /routes`: Returns machine-readable route directory.
- `POST /api/v1/cohorts/<cohort_id>/applications`: Ingests one or more SME applications, updates cohort monitors, and returns persisted underwriting decisions.
- `GET /api/v1/cohorts/<cohort_id>/decisions`: Lists persisted decisions for the cohort, including stale-version indicators after rollback.
- `GET /api/v1/cohorts/<cohort_id>/psi`: Returns current cohort stability metrics, bin distribution summary, and drift status.
- `POST /api/v1/scorecards`: Publishes a new scorecard version or executes a rollback/restatement operation with optimistic revision validation. A restatement may carry `batch_id`; retries with the same batch are idempotent.
- `POST /api/v1/correction-batches`: Submits a durable write-off correction batch (`batch_id`, `cohort_id`, `corrections[]`). The batch and its events are persisted in SQLite; an interrupted batch can be retried and each correction takes effect exactly once. Corrections resolve the application's industry/cohort through the durable intake fact store even after the bounded collector buffer evicts the record, and immediately revise the current industry calibration and cohort default rate.
- `GET /api/v1/cohorts/<cohort_id>/calibration`: Returns the correction-aware current cohort default rate and per-industry raw/IPW/shrinkage calibration views plus the correction generation.
- `POST /api/v1/cohorts/<cohort_id>/replay`: Runs a basis-pinned per-period out-of-fold calibration replay. The body may supply `applications`, `cutoffs`, `period_key` (`fold_id` or `origination_bucket`), `basis_generation` (point-in-time replay), and `withdraw_on_basis_advanced`. Every period in one result shares one basis generation; the `arbitration` block gives the delivery verdict (`DELIVERED`, `DELIVERED_BASIS_PINNED`, or `WITHDRAWN`).

### Restatement and sealed-backtest semantics

- Each replay period has a cutoff (`cutoff_ts`) and may be sealed once (`seal_replay_period` / the `sealed_periods` ledger table). A sealed report is an immutable frozen calibration artifact; later corrections never overwrite it.
- A late correction whose event time (`outcome_ts`) is before a sealed period's cutoff is still recorded and routed to that sealed period for audit counting (`routes_to_sealed_periods`, `blocked_late_corrections`), but it only revises the *current* calibration board and live industry debiaser. A replay pinned at the seal generation reproduces the frozen metrics.
- Correction batches are idempotent by `batch_id` (content-derived when omitted) and per-application event key; interruption after a partial apply resumes without double-counting, including across process restart via the durable ledger and board rebuild.

## CLI Subcommands

- `demo`: Executes an end-to-end credit underwriting workflow across multiple currencies, cohorts, drift injection, and scorecard rollback, emitting JSON.
- `run`: Alias of `demo`.
- `bench`: Runs a scaled streaming workload (`--items`, default `1500`) and reports elapsed milliseconds, throughput, P95 latency, and `tracemalloc` peak memory bytes.
- `fuzz`: Executes randomized stress checks covering stream ordering, unit scaling, extreme risk scores, sparse cohort bins, and rollback isolation, emitting a JSON audit report.
- `fault-replay` (alias `replay`): Executes the deterministic restatement/replay adversarial verification with `--items` (default `240`), `--seed`, `--workers`, `--data-dir`, and `--budget-multiplier` (default `2.0`). The JSON report contains named `checks`, concurrency arbitration evidence, and the time/memory budget ratios; exit code is `0` only when every check and the 2x budget pass.
- `serve`: Starts the threaded HTTP API server (`--host`, `--port`, `--data-dir`).
