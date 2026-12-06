"""Tests for HolidayCalendar business-day adjustments and cash-flow schedule generation."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.calendar import HolidayCalendar
from bond_engine.exceptions import ScheduleError
from bond_engine.models import BondSpec, BusinessDayConvention, DayCountConvention, StubType
from bond_engine.schedule import generate_cash_flows


def test_business_day_conventions_weekend_and_month_end() -> None:
    cal = HolidayCalendar()
    # 2026-01-31 is Saturday. Following -> 2026-02-02 (Monday); ModFollowing -> 2026-01-30 (Friday)
    sat_eom = date(2026, 1, 31)
    assert cal.adjust(sat_eom, BusinessDayConvention.UNADJUSTED) == sat_eom
    assert cal.adjust(sat_eom, BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
    assert cal.adjust(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)


def test_holiday_calendar_shifts_across_holiday_and_weekend() -> None:
    # 2026-08-15 is Saturday; add custom Friday holiday 2026-08-14 -> ModFollowing rolls to Thu 2026-08-13
    cal = HolidayCalendar(holidays=frozenset({date(2026, 8, 14)}))
    assert cal.adjust(date(2026, 8, 14), BusinessDayConvention.FOLLOWING) == date(2026, 8, 17)
    assert cal.adjust(date(2026, 8, 14), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 8, 17)


def test_eom_preservation_in_semiannual_schedule() -> None:
    bond = BondSpec(
        bond_id="EOM-TEST",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        issue_date=date(2024, 3, 31),
        maturity_date=date(2026, 3, 31),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs = generate_cash_flows(bond)
    assert [cf.accrual_end for cf in cfs] == [
        date(2024, 9, 30),
        date(2025, 3, 31),
        date(2025, 9, 30),
        date(2026, 3, 31),
    ]
    assert all(not cf.is_stub for cf in cfs)
    assert cfs[-1].principal_amount == Decimal("1000")
    assert all(cf.coupon_amount == Decimal("40") for cf in cfs)


def test_stub_periods_short_and_long() -> None:
    # 2025-02-01 -> 2026-06-15 semi-annual: regular periods from maturity are 2025-12-15, 2025-06-15
    short_first = BondSpec(
        bond_id="STUB-SF",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2025, 2, 1),
        maturity_date=date(2026, 6, 15),
        stub_type=StubType.SHORT_FIRST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs_sf = generate_cash_flows(short_first)
    assert len(cfs_sf) == 3
    assert cfs_sf[0].is_stub is True
    assert cfs_sf[0].accrual_start == date(2025, 2, 1)
    assert cfs_sf[0].accrual_end == date(2025, 6, 15)
    assert cfs_sf[0].coupon_amount < Decimal("30")

    long_first = BondSpec(
        bond_id="STUB-LF",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2025, 2, 1),
        maturity_date=date(2026, 6, 15),
        stub_type=StubType.LONG_FIRST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs_lf = generate_cash_flows(long_first)
    assert len(cfs_lf) == 2
    assert cfs_lf[0].is_stub is True
    assert cfs_lf[0].accrual_end == date(2025, 12, 15)
    assert cfs_lf[0].coupon_amount > Decimal("30")

    no_stub = BondSpec(
        bond_id="STUB-NONE",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2025, 2, 1),
        maturity_date=date(2026, 6, 15),
        stub_type=StubType.NONE,
    )
    with pytest.raises(ScheduleError):
        generate_cash_flows(no_stub)


def test_short_last_and_zero_coupon_schedule() -> None:
    short_last = BondSpec(
        bond_id="STUB-SL",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.08"),
        frequency=4,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2025, 8, 15),
        stub_type=StubType.SHORT_LAST,
        day_count=DayCountConvention.ACT_365,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs = generate_cash_flows(short_last)
    assert len(cfs) == 3
    assert cfs[-1].is_stub is True
    assert cfs[-1].accrual_start == date(2025, 7, 1)
    assert cfs[-1].accrual_end == date(2025, 8, 15)

    zcb = BondSpec(
        bond_id="ZCB",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        frequency=0,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
    )
    z_cfs = generate_cash_flows(zcb)
    assert len(z_cfs) == 1
    assert z_cfs[0].coupon_amount == Decimal("0")
    assert z_cfs[0].principal_amount == Decimal("1000")
