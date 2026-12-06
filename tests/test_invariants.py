"""Deterministic & randomized property verification of Non-Negotiable Financial Invariants."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal, localcontext

import pytest

from bond_engine.batch_numpy import price_bonds_batch
from bond_engine.calendar import HolidayCalendar
from bond_engine.models import BondSpec, BusinessDayConvention, DayCountConvention, StubType
from bond_engine.pricing_decimal import DECIMAL_PRECISION, price_bond_decimal
from bond_engine.schedule import _add_months, generate_cash_flows
from bond_engine.ytm_solver import solve_ytm


def _build_randomized_bond_cases(count: int = 80, seed: int = 2026) -> list[tuple[BondSpec, date, Decimal]]:
    rng = random.Random(seed)
    cases: list[tuple[BondSpec, date, Decimal]] = []
    conventions = list(DayCountConvention)
    frequencies = [1, 2, 4, 12]
    faces = [Decimal("100"), Decimal("1000"), Decimal("10000")]

    for idx in range(count):
        face = rng.choice(faces)
        freq = rng.choice(frequencies)
        coupon_bps = rng.randint(50, 1400)
        coupon_rate = Decimal(coupon_bps) / Decimal("10000")
        day_count = rng.choice(conventions)

        issue = date(rng.randint(2020, 2025), rng.randint(1, 12), rng.randint(1, 28))
        n_periods = rng.randint(2, 24)
        maturity = _add_months(issue, n_periods * (12 // freq))

        total_days = (maturity - issue).days
        settlement = issue + timedelta(days=rng.randint(0, total_days - 1))

        # Include negative yields down to -1.5% alongside normal and stressed positive yields
        ytm_bps = rng.randint(-150, 1800)
        ytm = Decimal(ytm_bps) / Decimal("10000")

        bond = BondSpec(
            bond_id=f"INV-{idx}",
            face_value=face,
            coupon_rate=coupon_rate,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            day_count=day_count,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        )
        cases.append((bond, settlement, ytm))
    return cases


RANDOM_CASES = _build_randomized_bond_cases()


@pytest.mark.parametrize("bond,settlement,ytm", RANDOM_CASES)
def test_invariant_1_clean_dirty_identity(
    bond: BondSpec, settlement: date, ytm: Decimal
) -> None:
    """Invariant 1: Dirty Price == Clean Price + Accrued Interest."""
    res = price_bond_decimal(bond, settlement, ytm)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) < Decimal("1e-28")


@pytest.mark.parametrize("day_count", list(DayCountConvention))
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_invariant_2_par_bond_rule(day_count: DayCountConvention, freq: int) -> None:
    """Invariant 2: On any coupon date, Coupon Rate == YTM implies Clean Price == Face Value."""
    face = Decimal("1000")
    coupon = Decimal("0.0725")
    issue = date(2024, 3, 15)
    maturity = _add_months(issue, 4 * freq * (12 // freq))
    bond = BondSpec(
        bond_id=f"PAR-{day_count.name}-{freq}",
        face_value=face,
        coupon_rate=coupon,
        frequency=freq,
        issue_date=issue,
        maturity_date=maturity,
        day_count=day_count,
    )
    cfs = generate_cash_flows(bond)
    for cf in cfs[:: max(1, len(cfs) // 4)]:
        res = price_bond_decimal(bond, cf.accrual_start, coupon)
        assert res.accrued_interest == Decimal("0")
        assert abs(res.clean_price - face) < Decimal("1e-20")


@pytest.mark.parametrize("bond,settlement,ytm", RANDOM_CASES[:40])
def test_invariant_3_price_yield_roundtrip(
    bond: BondSpec, settlement: date, ytm: Decimal
) -> None:
    """Invariant 3: Price -> YTM -> Price recovers original clean price within tolerance."""
    res = price_bond_decimal(bond, settlement, ytm)
    sol = solve_ytm(bond, settlement, res.clean_price, is_clean_price=True)
    recalc = price_bond_decimal(bond, settlement, sol.ytm)
    assert abs(recalc.clean_price - res.clean_price) < Decimal("1e-8")


@pytest.mark.parametrize("bond,settlement,ytm", RANDOM_CASES[:40])
def test_invariant_4_and_5_negative_dp_dy_and_positive_convexity(
    bond: BondSpec, settlement: date, ytm: Decimal
) -> None:
    """Invariants 4 & 5: dP/dy < 0 (ModDur > 0) and Convexity > 0 across yields."""
    dy = Decimal("0.0005")
    res = price_bond_decimal(bond, settlement, ytm)
    res_up = price_bond_decimal(bond, settlement, ytm + dy)
    res_dn = price_bond_decimal(bond, settlement, ytm - dy)

    assert res.modified_duration > Decimal("0")
    assert res.dv01 > Decimal("0")
    assert res_up.dirty_price < res.dirty_price < res_dn.dirty_price

    assert res.convexity > Decimal("0")
    assert res_up.dirty_price + res_dn.dirty_price > Decimal("2") * res.dirty_price


def test_invariant_6_batch_decimal_parity_and_stubs() -> None:
    """Batch NumPy path matches Decimal path on randomized bonds + stub bonds."""
    cal = HolidayCalendar.sample_india_calendar()
    bonds = [c[0] for c in RANDOM_CASES[:25]]
    settles = [c[1] for c in RANDOM_CASES[:25]]
    ytms = [c[2] for c in RANDOM_CASES[:25]]

    # Append stub-period bond to verify mixed regular+stub pipeline fallback
    stub_bond = BondSpec(
        bond_id="INV-STUB",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.085"),
        frequency=2,
        issue_date=date(2025, 2, 10),
        maturity_date=date(2028, 7, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        stub_type=StubType.LONG_FIRST,
    )
    bonds.append(stub_bond)
    settles.append(date(2026, 8, 1))
    ytms.append(Decimal("0.0790"))

    batch_res = price_bonds_batch(bonds, settles, [float(y) for y in ytms], calendar=cal)
    for idx, (bond, settle, ytm) in enumerate(zip(bonds, settles, ytms, strict=True)):
        dec_res = price_bond_decimal(bond, settle, ytm, calendar=cal)
        assert abs(batch_res.dirty_prices[idx] - float(dec_res.dirty_price)) < 1e-7
        assert abs(batch_res.clean_prices[idx] - float(dec_res.clean_price)) < 1e-7
        assert abs(batch_res.convexities[idx] - float(dec_res.convexity)) < 1e-7
