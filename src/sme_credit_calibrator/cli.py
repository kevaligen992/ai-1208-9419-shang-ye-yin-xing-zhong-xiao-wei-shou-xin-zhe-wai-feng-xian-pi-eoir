from __future__ import annotations

import argparse
import json
from typing import Sequence

from sme_credit_calibrator.engine import run_bench, run_demo, run_fuzz
from sme_credit_calibrator.server import serve_forever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sme-credit-calibrator",
        description="SME out-of-fold credit risk probability calibrator and drift gate CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end credit underwriting workflow")
    demo_p.add_argument("--data-dir", default=None, help="Optional persistence directory")

    bench_p = sub.add_parser("bench", help="Run throughput, latency, and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of applications to process")

    fuzz_p = sub.add_parser("fuzz", help="Run numerical and invariance stress checks")
    fuzz_p.add_argument("--seed", type=int, default=202611, help="PRNG seed")
    fuzz_p.add_argument("--trials", type=int, default=60, help="Number of randomized trials")

    serve_p = sub.add_parser("serve", help="Start HTTP underwriting API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--data-dir", default=None, help="Persistence data directory")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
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
    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, data_dir=args.data_dir)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
