"""End-to-end deterministic evaluation pipeline and reproducible benchmark runner."""

from __future__ import annotations

import json
import os
import platform
import time
import tracemalloc
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np

from bond_engine.batch_numpy import BatchBondInputs, price_batch_kernel_numpy, price_bonds_batch
from bond_engine.calendar import HolidayCalendar
from bond_engine.elasticity import ConstantElasticityDemand, DemandElasticityEngine
from bond_engine.models import (
    BondSpec,
    BusinessDayConvention,
    DayCountConvention,
    StubType,
)
from bond_engine.pricing_decimal import price_bond_decimal
from bond_engine.ytm_solver import solve_ytm


def build_sample_portfolio() -> list[tuple[BondSpec, date, Decimal]]:
    """Representative portfolio covering all day-count conventions, frequencies, and stubs."""
    return [
        (
            BondSpec(
                bond_id="IN-GSEC-2031",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.0725"),
                frequency=2,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2031, 1, 15),
                day_count=DayCountConvention.ACT_ACT_ICMA,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            ),
            date(2026, 4, 10),
            Decimal("0.0695"),
        ),
        (
            BondSpec(
                bond_id="CORP-AAA-2029",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.0840"),
                frequency=4,
                issue_date=date(2024, 3, 31),
                maturity_date=date(2029, 3, 31),
                day_count=DayCountConvention.THIRTY_360,
                business_day_convention=BusinessDayConvention.FOLLOWING,
            ),
            date(2026, 5, 15),
            Decimal("0.0815"),
        ),
        (
            BondSpec(
                bond_id="NBFC-STUB-2028",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.0910"),
                frequency=2,
                issue_date=date(2025, 2, 1),
                maturity_date=date(2028, 6, 15),
                day_count=DayCountConvention.ACT_365,
                stub_type=StubType.SHORT_FIRST,
            ),
            date(2026, 7, 1),
            Decimal("0.0935"),
        ),
        (
            BondSpec(
                bond_id="MM-FLOAT-EQ-2027",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.0650"),
                frequency=1,
                issue_date=date(2024, 2, 29),
                maturity_date=date(2027, 2, 28),
                day_count=DayCountConvention.ACT_ACT_ISDA,
            ),
            date(2026, 2, 28),
            Decimal("0.0650"),
        ),
        (
            BondSpec(
                bond_id="ZERO-COUPON-2030",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0"),
                frequency=0,
                issue_date=date(2025, 1, 1),
                maturity_date=date(2030, 1, 1),
                day_count=DayCountConvention.ACT_360,
            ),
            date(2026, 1, 1),
            Decimal("0.0700"),
        ),
    ]


def generate_reproducible_batch(size: int, seed: int = 42) -> BatchBondInputs:
    """Create a deterministic synthetic fixed-income universe for benchmarking."""
    rng = np.random.default_rng(seed)
    face_values = np.full(size, 1000.0, dtype=np.float64)
    coupon_rates = rng.uniform(0.03, 0.11, size=size)
    freq_choices = np.array([1, 2, 4, 12], dtype=np.int64)
    frequencies = freq_choices[rng.integers(0, 4, size=size)]
    ytms = rng.uniform(0.02, 0.12, size=size)
    n_periods = rng.integers(2, 60, size=size)
    elapsed = rng.uniform(0.0, 0.98, size=size)
    return BatchBondInputs(
        face_values=face_values,
        coupon_rates=coupon_rates,
        frequencies=frequencies,
        ytms=ytms,
        n_periods=n_periods,
        elapsed_fractions=elapsed,
    )


def run_benchmark_suite(
    batch_sizes: tuple[int, ...] = (1_000, 10_000, 100_000, 500_000),
    decimal_sample_size: int = 500,
    repeats: int = 7,
) -> dict[str, Any]:
    """Execute reproducible Decimal, NumPy kernel, and full-pipeline benchmarks."""
    cal = HolidayCalendar.sample_india_calendar()
    sample_bond = BondSpec(
        bond_id="BENCH-10Y",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 4, 10)
    ytm = Decimal("0.0715")

    # 1. Individual Decimal valuation benchmark
    t0 = time.perf_counter()
    for _ in range(decimal_sample_size):
        price_bond_decimal(sample_bond, settle, ytm, calendar=cal)
    dec_elapsed = time.perf_counter() - t0
    decimal_bps = decimal_sample_size / dec_elapsed

    # 2. Vectorized NumPy pure pricing-kernel benchmark
    kernel_results: list[dict[str, Any]] = []
    for size in batch_sizes:
        batch = generate_reproducible_batch(size, seed=42)
        # Warm-up pass
        _ = price_batch_kernel_numpy(batch)

        tracemalloc.start()
        latencies_ms: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = price_batch_kernel_numpy(batch)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        lat_arr = np.array(latencies_ms, dtype=np.float64)
        median_s = float(np.median(lat_arr)) / 1000.0
        kernel_results.append(
            {
                "batch_size": size,
                "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
                "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
                "p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
                "throughput_bonds_per_sec": round(size / median_s, 1),
                "peak_traced_mib": round(peak_mem_bytes / (1024 * 1024), 3),
            }
        )

    # 3. Full-pipeline benchmark (BondSpec schedule generation -> NumPy kernel)
    pipeline_n = 2_000
    specs = [
        BondSpec(
            bond_id=f"PIPE-{i}",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.0725"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        for i in range(pipeline_n)
    ]
    settles = [settle] * pipeline_n
    ytms_f = [0.0715] * pipeline_n
    p_start = time.perf_counter()
    _ = price_bonds_batch(specs, settles, ytms_f, calendar=cal)
    pipe_elapsed = time.perf_counter() - p_start

    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "decimal_single_bond": {
            "sample_count": decimal_sample_size,
            "elapsed_s": round(dec_elapsed, 4),
            "throughput_bonds_per_sec": round(decimal_bps, 1),
        },
        "numpy_kernel_batches": kernel_results,
        "full_pipeline_batch": {
            "batch_size": pipeline_n,
            "elapsed_s": round(pipe_elapsed, 4),
            "throughput_bonds_per_sec": round(pipeline_n / pipe_elapsed, 1),
        },
    }


def run_end_to_end_demo() -> dict[str, Any]:
    """Run complete end-to-end sample evaluation: pricing, YTM round-trip, elasticity, batch."""
    cal = HolidayCalendar.sample_india_calendar()
    portfolio = build_sample_portfolio()

    valuations: list[dict[str, Any]] = []
    for bond, settle, ytm in portfolio:
        val = price_bond_decimal(bond, settle, ytm, calendar=cal)
        ytm_sol = solve_ytm(bond, settle, val.clean_price, is_clean_price=True, calendar=cal)
        round_trip_err = abs(ytm_sol.ytm - ytm)

        valuations.append(
            {
                "bond_id": bond.bond_id,
                "day_count": bond.day_count.value,
                "frequency": bond.frequency,
                "settlement_date": settle.isoformat(),
                "ytm_input": f"{ytm:.6f}",
                "clean_price": f"{val.clean_price:.6f}",
                "accrued_interest": f"{val.accrued_interest:.6f}",
                "dirty_price": f"{val.dirty_price:.6f}",
                "macaulay_duration": f"{val.macaulay_duration:.6f}",
                "modified_duration": f"{val.modified_duration:.6f}",
                "convexity": f"{val.convexity:.6f}",
                "dv01": f"{val.dv01:.6f}",
                "ytm_recovered": f"{ytm_sol.ytm:.12f}",
                "ytm_solver": ytm_sol.solver_used,
                "ytm_roundtrip_abs_err": f"{round_trip_err:.2e}",
                "cash_flow_count": len(val.cash_flows),
            }
        )

    # Demand Elasticity analysis on lead bond
    lead_bond, lead_settle, _ = portfolio[0]
    elasticity_engine = DemandElasticityEngine(
        bond=lead_bond,
        settlement_date=lead_settle,
        benchmark_yield=Decimal("0.0680"),
    )
    curve = ConstantElasticityDemand(
        base_demand=1_000_000.0,
        reference_price=1000.0,
        elasticity=-1.85,
        spread_sensitivity=0.0025,
    )
    spread_grid = [Decimal("-20"), Decimal("0"), Decimal("25"), Decimal("50"), Decimal("100")]
    grid_metrics = [
        {
            "spread_bps": f"{m.spread_bps:.1f}",
            "clean_price": f"{m.price:.4f}",
            "ytm": f"{m.ytm:.6f}",
            "quantity_demanded": f"{m.quantity_demanded:.2f}",
            "point_elasticity": f"{m.point_elasticity:.4f}",
            "proceeds": f"{m.proceeds:.2f}",
        }
        for m in elasticity_engine.spread_sensitivity_grid(spread_grid, curve)
    ]
    issuance = elasticity_engine.optimize_issuance(Decimal("950000"), curve)
    bench = run_benchmark_suite(batch_sizes=(10_000, 100_000), decimal_sample_size=200, repeats=5)

    return {
        "portfolio_valuations": valuations,
        "demand_elasticity_grid": grid_metrics,
        "issuance_optimization": {
            "supply_quantity": f"{issuance.supply_quantity:.2f}",
            "market_clearing_price": f"{issuance.market_clearing_price:.4f}",
            "market_clearing_ytm": f"{issuance.market_clearing_ytm:.6f}",
            "market_clearing_spread_bps": f"{issuance.market_clearing_spread_bps:.2f}",
            "optimal_revenue_price": f"{issuance.optimal_revenue_price:.4f}",
            "max_proceeds": f"{issuance.max_proceeds:.2f}",
        },
        "benchmarks": bench,
    }


def format_report(payload: dict[str, Any]) -> str:
    """Format end-to-end execution report for terminal readability."""
    lines = [
        "=" * 84,
        "YUBI HIGH-PRECISION BOND PRICING ENGINE — SAMPLE EVALUATION & BENCHMARK",
        "=" * 84,
        "\n[1] Portfolio Valuation & YTM Round-Trip Verification (Decimal 34-digit)",
        f"{'Bond ID':<18} {'Conv':<12} {'Clean':>11} {'Accrued':>9} {'Dirty':>11} {'ModDur':>8} {'DV01':>8} {'Solver':<15}",
        "-" * 84,
    ]
    for row in payload["portfolio_valuations"]:
        lines.append(
            f"{row['bond_id']:<18} {row['day_count']:<12} "
            f"{float(row['clean_price']):>11.4f} {float(row['accrued_interest']):>9.4f} "
            f"{float(row['dirty_price']):>11.4f} {float(row['modified_duration']):>8.4f} "
            f"{float(row['dv01']):>8.4f} {row['ytm_solver']:<15}"
        )

    lines.extend([
        "\n[2] Demand Elasticity & Yield-Spread Sensitivity (Simulated Institutional Curve)",
        f"{'Spread(bps)':>11} {'CleanPrice':>11} {'YTM':>10} {'DemandQty':>14} {'Elasticity':>11} {'Proceeds':>16}",
        "-" * 84,
    ])
    for row in payload["demand_elasticity_grid"]:
        lines.append(
            f"{row['spread_bps']:>11} {row['clean_price']:>11} {row['ytm']:>10} "
            f"{row['quantity_demanded']:>14} {row['point_elasticity']:>11} {row['proceeds']:>16}"
        )
    opt = payload["issuance_optimization"]
    lines.append(
        f"Clearing Price @ Supply {opt['supply_quantity']}: {opt['market_clearing_price']} "
        f"(YTM={opt['market_clearing_ytm']}, Spread={opt['market_clearing_spread_bps']} bps) | "
        f"Optimal Issuance Price={opt['optimal_revenue_price']} (Max Proceeds={opt['max_proceeds']})"
    )

    bench = payload["benchmarks"]
    lines.extend([
        "\n[3] Reproducible Performance Benchmarks",
        f"Environment: Python {bench['environment']['python']} | NumPy {bench['environment']['numpy']} | {bench['environment']['platform']}",
        f"Decimal Single-Bond Path : {bench['decimal_single_bond']['throughput_bonds_per_sec']:,.1f} bonds/sec",
        f"Full-Pipeline Batch Path : {bench['full_pipeline_batch']['throughput_bonds_per_sec']:,.1f} bonds/sec (n={bench['full_pipeline_batch']['batch_size']:,})",
    ])
    for kb in bench["numpy_kernel_batches"]:
        lines.append(
            f"NumPy Kernel (n={kb['batch_size']:>7,}): "
            f"{kb['throughput_bonds_per_sec']:>12,.1f} bonds/sec | "
            f"p50={kb['p50_ms']:.3f}ms p95={kb['p95_ms']:.3f}ms p99={kb['p99_ms']:.3f}ms | "
            f"peak={kb['peak_traced_mib']:.2f} MiB"
        )
    lines.append("=" * 84)
    return "\n".join(lines)


def dump_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)
