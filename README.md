> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# SME Credit Calibrator

Commercial bank small and micro enterprise (SME) out-of-fold credit risk scoring calibration, cohort stability monitoring, and underwriting decision service implemented purely with the Python 3.11 standard library.

## Scope

The service processes SME credit application and repayment performance streams across multiple reporting currencies and industry cohorts. It handles:

- Out-of-order application intake with temporal fold isolation and tri-state financial missingness tracking.
- Streaming descriptive statistics and feature alignment across heterogeneous reporting units.
- Reject-inference selection bias adjustment for funded and declined populations.
- Default probability (PD) calibration, out-of-distribution borrower tagging, and online calibration quality tracking.
- Sliding-window cohort distribution drift monitoring.
- Version-bound underwriting decisions (`APPROVE`, `MANUAL_REVIEW`, `DECLINE`, `DRIFT_HOLD`) backed by SQLite WAL persistence, optimistic revision locks, and scorecard rollback audit.

## Architecture

Eight independent packages live under `src/sme_credit_calibrator/`:

1. `app_collector` - Application and performance stream intake, temporal fold boundary checks, tri-state financial flags, bounded watermark window.
2. `online_covar` - Streaming mean, variance, and covariance estimator with mergeable partition states.
3. `feature_aligner` - Multi-currency and unit-scale normalization bound to active scorecard baselines.
4. `ipw_debiaser` - Propensity-weighted reject-inference adjustment with industry-level shrinkage.
5. `pd_calibrator` - Bounded PD probability mapping, OOD tagging, and online Brier/ECE metrics.
6. `cohort_psi` - Sliding-window score distribution stability monitor across borrower cohorts.
7. `credit_gate` - Underwriting policy arbiter balancing drift holds against thin-file SME access.
8. `underwrite_db` - SQLite WAL store for versioned scorecards, approval cutoffs, idempotent decision snapshots, and rollback restatement.
9. `replay` - Durable charge-off correction batches (SQLite WAL ledger with batch/event idempotency and interruption resume), revision-aware current industry calibration and cohort default-rate board, per-period sealed OOF backtests, basis-pinned streaming credit replay, and a concurrency arbiter that rules which in-flight results are deliverable under correction races.

## Quick Start

Run unit tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

Run CLI workflows:

```bash
PYTHONPATH=src python3 -m sme_credit_calibrator.cli demo
PYTHONPATH=src python3 -m sme_credit_calibrator.cli bench --items 1500
PYTHONPATH=src python3 -m sme_credit_calibrator.cli fuzz
PYTHONPATH=src python3 -m sme_credit_calibrator.cli fault-replay --items 240
PYTHONPATH=src python3 -m sme_credit_calibrator.cli serve --host 0.0.0.0 --port 8000
```

`fault-replay` is the adversarial acceptance workflow for the charge-off
restatement lifecycle: it seals per-period out-of-fold backtests at explicit
cutoffs, delivers shuffled late write-off corrections whose event times precede
the cutoffs, injects and retries an interrupted correction batch (exactly-once
via durable batch/event ids), races corrections against in-flight replays
through the basis arbiter, reconciles every period against an independent
out-of-order overlay, and reports replay time/peak-memory ratios against an
isolated intake baseline (must be `<= 2.0x`). It exits non-zero when any
invariant or budget check fails. The `replay` subcommand is an alias.

Run via Docker Compose:

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18318/healthz
curl -fsS http://127.0.0.1:18318/routes
```
