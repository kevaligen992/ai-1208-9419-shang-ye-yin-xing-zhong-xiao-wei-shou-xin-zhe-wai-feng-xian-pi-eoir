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
- `POST /api/v1/scorecards`: Publishes a new scorecard version or executes a rollback/restatement operation with optimistic revision validation.

## CLI Subcommands

- `demo`: Executes an end-to-end credit underwriting workflow across multiple currencies, cohorts, drift injection, and scorecard rollback, emitting JSON.
- `bench`: Runs a scaled streaming workload (`--items`, default `1500`) and reports elapsed milliseconds, throughput, P95 latency, and `tracemalloc` peak memory bytes.
- `fuzz`: Executes randomized stress checks covering stream ordering, unit scaling, extreme risk scores, sparse cohort bins, and rollback isolation, emitting a JSON audit report.
- `serve`: Starts the threaded HTTP API server (`--host`, `--port`, `--data-dir`).
