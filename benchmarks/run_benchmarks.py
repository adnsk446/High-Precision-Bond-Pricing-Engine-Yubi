"""Reproducible benchmark entrypoint for Decimal, NumPy kernel, and full-pipeline paths."""

from __future__ import annotations

import json

from bond_engine.pipeline import run_benchmark_suite


def main() -> None:
    results = run_benchmark_suite(
        batch_sizes=(1_000, 10_000, 100_000, 500_000),
        decimal_sample_size=500,
        repeats=7,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
