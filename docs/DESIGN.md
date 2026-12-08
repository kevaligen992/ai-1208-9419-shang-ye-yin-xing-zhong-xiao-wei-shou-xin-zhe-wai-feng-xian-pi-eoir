# Architecture Design

## System Overview

`sme_credit_calibrator` is a modular underwriting calibration service for commercial bank SME credit portfolios. Incoming loan applications carry raw scorecard logits, multi-currency financial statements, industry labels, and optional delayed repayment outcomes. Every scoring and underwriting decision is anchored to an active scorecard version published by `underwrite_db`.

## Module Boundaries and Dependency Direction

Dependencies form a directed acyclic graph from persistence and policy down to collection and streaming statistics:

- `app_collector`: Owns intake validation, event-time watermarking, duplicate suppression, temporal out-of-fold isolation (preventing post-origination performance events from contaminating earlier origination folds), and explicit tri-state representation for financial statement absence, zero reported debt, and write-off anomalies.
- `online_covar`: Owns streaming univariate and bivariate moment accumulators supporting single-pass updates and partition merges across sharded cohort batches.
- `feature_aligner`: Converts heterogeneous currency and unit amounts (CNY yuan, ten-thousand CNY, million CNY, USD thousands, HKD ten-thousands) into a uniform reporting base and produces standardized borrower feature vectors anchored to a scorecard version.
- `ipw_debiaser`: Reconciles funded repayment observations with declined application volume using bounded propensity weighting and industry prior shrinkage so sparse sectors do not destabilize portfolio estimates.
- `pd_calibrator`: Maps aligned borrower signals and raw logits into calibrated default probabilities, tracks online calibration diagnostics (Brier score and binned calibration error), and flags out-of-distribution borrower profiles.
- `cohort_psi`: Maintains sliding baseline and recent score-distribution windows per cohort, generating structured drift diagnostics even when score bands are sparse or recent windows contain no observed defaults.
- `credit_gate`: Evaluates calibrated PD, borrower thin-file attributes, OOD flags, and cohort drift status against versioned cutoffs to emit `APPROVE`, `MANUAL_REVIEW`, `DECLINE`, or `DRIFT_HOLD` verdicts.
- `underwrite_db`: Stores versioned scorecard parameters, cutoff policies, and idempotent decision snapshots in SQLite WAL mode with optimistic concurrency control.

## Version Propagation and Rollback Lifecycle

1. `underwrite_db` activates a `ScorecardVersion` with revision number, calibration slope/intercept, currency FX table, drift thresholds, and approval cutoffs.
2. `engine.CreditCalibrationEngine` binds `feature_aligner`, `ipw_debiaser`, `pd_calibrator`, `cohort_psi`, and `credit_gate` to the active version context.
3. Each underwriting verdict persists the exact `scorecard_version` and `revision` alongside the idempotency key (`application_id`).
4. When risk operations rolls back a scorecard version or issues a charge-off restatement for a cohort, `underwrite_db` records an audit entry, updates the active version pointer, and marks previously issued verdicts tied to the invalidated version as `SUPERSEDED_STALE` so downstream loan origination systems do not release funds on outdated approvals.

## Write-off Restatement and Credit Replay Lifecycle

The `replay` package closes the loop between late charge-off corrections and per-period out-of-fold calibration audits:

1. Every accepted intake persists a compact `application_facts` row in the correction ledger (SQLite WAL, `corrections.db`), so the bounded collector buffer remains a pure working window: eviction never makes a correction unresolvable.
2. A correction batch is persisted atomically as `correction_batches` + ordered `correction_events` with a monotonic generation and per-application event keys. Retrying the same `batch_id` after an interruption short-circuits as an idempotent replay or resumes remaining events; the revision-aware `CurrentCalibrationBoard` applies each event key once by reversing the prior per-application contribution and adding the corrected one. The live `IpwDebiaser` receives the same outcome revision for applications it observed.
3. Periods (fold windows or time buckets) are sealed at an explicit cutoff into immutable `sealed_periods` rows holding the full per-period calibration metrics and seal generation. A late correction whose `outcome_ts` precedes the cutoff is counted as a blocked sealed rewrite but is applied to the current board/industry/cohort views; sealed artifacts are never updated.
4. `CreditReplayer` performs a streaming, O(n) recomputation of alignment -> IPW debiasing -> calibrated PD per period from one pinned `ReplayBasis` (correction facts at a ledger generation). `ReplayArbiter` registers a lease per run and rules `DELIVERED`, `DELIVERED_BASIS_PINNED` (consistent point-in-time result behind the latest generation), or `WITHDRAWN` (strict latest-basis policy / revoked / inconsistent basis). Every delivered report carries one uniform basis generation across all periods.
5. `cli fault-replay` runs the full adversarial scenario (shuffled supplements, injected interruption, restart retry, concurrent races, independent reconciliation, and a 2x time/memory budget versus isolated intake) and emits a machine-readable pass/fail report.

## Operational Constraints

- Pure Python 3.11 standard library runtime.
- Configurable writable data directory (`APP_DATA_DIR`) so container root or source mounts can remain read-only.
- Bounded in-memory intake buffers and sliding cohort windows to keep peak memory stable under long-running streams.
