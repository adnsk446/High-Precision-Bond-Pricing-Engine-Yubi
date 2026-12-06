"""Tests for Demand Elasticity, spread sensitivity, and issuance optimization."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.elasticity import (
    ConstantElasticityDemand,
    DemandElasticityEngine,
    LogisticSpreadDemand,
    arc_elasticity,
)
from bond_engine.exceptions import ElasticityError, SolverConvergenceError
from bond_engine.models import BondSpec, DayCountConvention


def _sample_bond() -> tuple[BondSpec, date]:
    return (
        BondSpec(
            bond_id="ELAST-BOND",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.075"),
            frequency=2,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        ),
        date(2026, 4, 10),
    )


def test_constant_elasticity_exact_when_spread_sensitivity_zero() -> None:
    bond, settle = _sample_bond()
    engine = DemandElasticityEngine(bond, settle, Decimal("0.070"))
    curve = ConstantElasticityDemand(
        base_demand=100_000.0,
        reference_price=1000.0,
        elasticity=-2.0,
        spread_sensitivity=0.0,
    )
    metrics = engine.evaluate_at_price(Decimal("1000"), curve)
    assert metrics.quantity_demanded == Decimal("100000.0000000000")
    assert abs(metrics.point_elasticity - Decimal("-2.0")) < Decimal("1e-5")


def test_logistic_spread_demand_and_issuance_optimization() -> None:
    bond, settle = _sample_bond()
    engine = DemandElasticityEngine(bond, settle, Decimal("0.070"))
    curve = LogisticSpreadDemand(max_demand=1_000_000.0, midpoint_spread_bps=50.0, steepness=0.05)

    grid = engine.spread_sensitivity_grid(
        [Decimal("-25"), Decimal("25"), Decimal("75"), Decimal("150")],
        curve,
    )
    # Wider spreads -> lower clean prices and higher quantity demanded
    assert all(grid[i].price > grid[i + 1].price for i in range(len(grid) - 1))
    assert all(grid[i].quantity_demanded < grid[i + 1].quantity_demanded for i in range(len(grid) - 1))
    assert all(m.point_elasticity < Decimal("0") for m in grid)

    opt = engine.optimize_issuance(Decimal("500000"), curve)
    clearing_check = engine.evaluate_at_price(opt.market_clearing_price, curve)
    assert abs(clearing_check.quantity_demanded - Decimal("500000")) < Decimal("5.0")
    assert opt.max_proceeds >= opt.market_clearing_price * Decimal("500000") - Decimal("1e-3")


def test_arc_elasticity_and_validation_errors() -> None:
    e = arc_elasticity(Decimal("100"), Decimal("1000"), Decimal("102"), Decimal("960"))
    assert e < Decimal("0")

    with pytest.raises(ElasticityError):
        ConstantElasticityDemand(base_demand=100.0, reference_price=100.0, elasticity=0.5)

    bond, settle = _sample_bond()
    engine = DemandElasticityEngine(bond, settle, Decimal("0.070"))
    curve = LogisticSpreadDemand(max_demand=1000.0, midpoint_spread_bps=50.0)
    with pytest.raises(SolverConvergenceError):
        engine.optimize_issuance(Decimal("5000"), curve)
