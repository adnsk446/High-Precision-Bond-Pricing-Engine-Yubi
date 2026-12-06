"""Tests for Yield-to-Maturity solver (Newton-Raphson, Brent fallback, failure cases)."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.exceptions import SolverConvergenceError
from bond_engine.models import BondSpec, DayCountConvention
from bond_engine.pricing_decimal import price_bond_decimal
from bond_engine.ytm_solver import solve_ytm


def test_ytm_newton_raphson_and_negative_yield() -> None:
    bond = BondSpec(
        bond_id="SOLVER-1",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 3, 20)

    for true_y in (Decimal("-0.015"), Decimal("0"), Decimal("0.06"), Decimal("0.145")):
        val = price_bond_decimal(bond, settle, true_y)
        sol = solve_ytm(bond, settle, val.clean_price, is_clean_price=True)
        assert sol.solver_used == "newton_raphson"
        assert abs(sol.ytm - true_y) < Decimal("1e-11")


def test_ytm_brent_fallback_on_bad_guess_or_extreme_yield() -> None:
    bond = BondSpec(
        bond_id="SOLVER-BRENT",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2035, 1, 1),
        day_count=DayCountConvention.THIRTY_360,
    )
    settle = date(2026, 2, 10)
    true_y = Decimal("0.45")
    val = price_bond_decimal(bond, settle, true_y)

    # Supply invalid guess outside Newton's initial domain (-2.0 for f=2) -> triggers Brent fallback
    sol = solve_ytm(
        bond,
        settle,
        val.dirty_price,
        is_clean_price=False,
        initial_guess=Decimal("-5.0"),
    )
    assert sol.solver_used == "brent"
    assert abs(sol.ytm - true_y) < Decimal("1e-10")


def test_ytm_solver_raises_on_non_positive_target_price() -> None:
    bond = BondSpec(
        bond_id="SOLVER-FAIL",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
    )
    with pytest.raises(SolverConvergenceError):
        solve_ytm(bond, date(2025, 1, 1), Decimal("0"), is_clean_price=False)
    with pytest.raises(SolverConvergenceError):
        solve_ytm(bond, date(2025, 1, 1), Decimal("-10"), is_clean_price=True)
