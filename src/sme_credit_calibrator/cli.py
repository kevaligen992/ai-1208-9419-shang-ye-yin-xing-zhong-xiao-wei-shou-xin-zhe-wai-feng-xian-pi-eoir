from __future__ import annotations

import argparse
import json
from typing import Sequence

from sme_credit_calibrator.engine import run_bench, run_demo, run_fuzz
from sme_credit_calibrator.replay.fault import run_fault_replay
from sme_credit_calibrator.server import serve_forever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sme-credit-calibrator",
        description="SME out-of-fold credit risk probability calibrator and drift gate CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end credit underwriting workflow")
    demo_p.add_argument("--data-dir", default=None, help="Optional persistence directory")

    # `run` is a documented alias for `demo` (see RUNNING.md).
    run_p = sub.add_parser("run", help="Alias for demo: run the end-to-end workflow")
    run_p.add_argument("--data-dir", default=None, help="Optional persistence directory")

    bench_p = sub.add_parser("bench", help="Run throughput, latency, and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of applications to process")

    fuzz_p = sub.add_parser("fuzz", help="Run numerical and invariance stress checks")
    fuzz_p.add_argument("--seed", type=int, default=202611, help="PRNG seed")
    fuzz_p.add_argument("--trials", type=int, default=60, help="Number of randomized trials")

    fault_p = sub.add_parser(
        "fault-replay",
        help="Verify write-off restatement, sealed-period OOF replay, batch idempotency, "
        "concurrent arbitration, out-of-order reconciliation and the 2x resource budget",
    )
    fault_p.add_argument("--items", type=int, default=240, help="Approximate application count")
    fault_p.add_argument("--seed", type=int, default=20261208, help="Scenario PRNG seed")
    fault_p.add_argument("--workers", type=int, default=3, help="Concurrent replay pool size")
    fault_p.add_argument("--data-dir", default=None, help="Optional persistence directory")
    fault_p.add_argument(
        "--budget-multiplier",
        type=float,
        default=2.0,
        help="Max replay/intake time and memory ratio (default 2.0)",
    )

    replay_p = sub.add_parser(
        "replay",
        help="Run the fault-replay reconciliation workflow (alias of fault-replay)",
    )
    replay_p.add_argument("--items", type=int, default=240, help="Approximate application count")
    replay_p.add_argument("--seed", type=int, default=20261208, help="Scenario PRNG seed")
    replay_p.add_argument("--workers", type=int, default=3, help="Concurrent replay pool size")
    replay_p.add_argument("--data-dir", default=None, help="Optional persistence directory")

    serve_p = sub.add_parser("serve", help="Start HTTP underwriting API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--data-dir", default=None, help="Persistence data directory")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in ("demo", "run"):
        report = run_demo(data_dir=args.data_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        report = run_bench(items=args.items)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.command == "fuzz":
        report = run_fuzz(seed=args.seed, trials=args.trials)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("passed") else 1
    if args.command in ("fault-replay", "replay"):
        try:
            report = run_fault_replay(
                items=args.items,
                seed=args.seed,
                data_dir=args.data_dir,
                concurrency_workers=args.workers,
                budget_multiplier=getattr(args, "budget_multiplier", 2.0),
            )
        except (ValueError, OSError) as exc:
            print(
                json.dumps(
                    {"command": args.command, "passed": False, "error": type(exc).__name__,
                     "detail": str(exc)},
                    ensure_ascii=False,
                )
            )
            return 2
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("passed") else 1
    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, data_dir=args.data_dir)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
