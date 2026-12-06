"""Command-line interface for running the Bond Pricing Engine and benchmarks."""

from __future__ import annotations

import argparse
import sys

from bond_engine.pipeline import dump_json, format_report, run_benchmark_suite, run_end_to_end_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bond-engine",
        description="High-Precision Bond Pricing, YTM Solver, Demand Elasticity & Batch Engine",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    run_cmd = sub.add_parser("run", help="Run end-to-end sample evaluation and benchmark suite")
    run_cmd.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text")

    bench_cmd = sub.add_parser("benchmark", help="Run reproducible throughput and latency benchmarks")
    bench_cmd.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text")
    bench_cmd.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1000, 10000, 100000, 500000],
        help="Batch sizes for vectorized NumPy kernel benchmarks",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cmd = args.command or "run"
    if cmd == "run":
        payload = run_end_to_end_demo()
        print(dump_json(payload) if getattr(args, "json", False) else format_report(payload))
        return 0

    if cmd == "benchmark":
        payload = run_benchmark_suite(batch_sizes=tuple(args.sizes))
        print(dump_json(payload))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
