"""Batch NumPy parity tests against high-precision Decimal pricing core."""

from datetime import date
from decimal import Decimal

import numpy as np

from bond_engine.batch_numpy import BatchBondInputs, price_batch_kernel_numpy, price_bonds_batch
from bond_engine.calendar import HolidayCalendar
from bond_engine.models import BondSpec, DayCountConvention, StubType
from bond_engine.pricing_decimal import price_bond_decimal


def test_batch_numpy_matches_decimal_across_conventions_and_stubs() -> None:
    cal = HolidayCalendar.sample_india_calendar()
    specs = [
        BondSpec(
            bond_id="B1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.0725"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        ),
        BondSpec(
            bond_id="B2",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.0840"),
            frequency=4,
            issue_date=date(2024, 3, 31),
            maturity_date=date(2029, 3, 31),
            day_count=DayCountConvention.THIRTY_360,
        ),
        BondSpec(
            bond_id="B3-STUB",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.0910"),
            frequency=2,
            issue_date=date(2025, 2, 1),
            maturity_date=date(2028, 6, 15),
            day_count=DayCountConvention.ACT_365,
            stub_type=StubType.SHORT_FIRST,
        ),
        BondSpec(
            bond_id="B4-ZCB",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            day_count=DayCountConvention.ACT_360,
        ),
    ]
    settles = [date(2026, 4, 10), date(2026, 5, 15), date(2026, 7, 1), date(2026, 1, 1)]
    ytms = [Decimal("0.0695"), Decimal("0.0815"), Decimal("0.0935"), Decimal("0.0700")]

    batch_res = price_bonds_batch(specs, settles, [float(y) for y in ytms], calendar=cal)

    for idx, (bond, settle, ytm) in enumerate(zip(specs, settles, ytms, strict=True)):
        dec_res = price_bond_decimal(bond, settle, ytm, calendar=cal)
        assert abs(batch_res.dirty_prices[idx] - float(dec_res.dirty_price)) < 1e-8
        assert abs(batch_res.clean_prices[idx] - float(dec_res.clean_price)) < 1e-8
        assert abs(batch_res.accrued_interest[idx] - float(dec_res.accrued_interest)) < 1e-9
        assert abs(batch_res.macaulay_durations[idx] - float(dec_res.macaulay_duration)) < 1e-9
        assert abs(batch_res.modified_durations[idx] - float(dec_res.modified_duration)) < 1e-9
        assert abs(batch_res.convexities[idx] - float(dec_res.convexity)) < 1e-8
        assert abs(batch_res.dv01s[idx] - float(dec_res.dv01)) < 1e-10


def test_batch_kernel_zero_yield_limit() -> None:
    inputs = BatchBondInputs(
        face_values=np.array([1000.0]),
        coupon_rates=np.array([0.08]),
        frequencies=np.array([2], dtype=np.int64),
        ytms=np.array([0.0]),
        n_periods=np.array([4], dtype=np.int64),
        elapsed_fractions=np.array([0.0]),
    )
    res = price_batch_kernel_numpy(inputs)
    # 4 semi-annual coupons of 40 + 1000 principal = 1160
    assert abs(res.dirty_prices[0] - 1160.0) < 1e-9
    assert abs(res.clean_prices[0] - 1160.0) < 1e-9
