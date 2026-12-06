"""Independent reference verification tests for all 5 Day-Count conventions."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.day_count import get_day_count_strategy
from bond_engine.exceptions import DayCountError
from bond_engine.models import DayCountConvention


def test_thirty_360_reference_cases() -> None:
    s = get_day_count_strategy(DayCountConvention.THIRTY_360)
    # 2025-01-31 to 2025-03-31 -> d1=30, d2=30 -> 60/360 = 1/6
    assert s.day_count(date(2025, 1, 31), date(2025, 3, 31)) == 60
    assert s.year_fraction(date(2025, 1, 31), date(2025, 3, 31)) == Decimal("60") / Decimal("360")
    # 2024-02-28 to 2024-03-31 -> d1=28, d2=31 (since d1<30) -> 30 + 3 = 33
    assert s.day_count(date(2024, 2, 28), date(2024, 3, 31)) == 33


def test_act_360_and_act_365_reference_cases() -> None:
    s360 = get_day_count_strategy(DayCountConvention.ACT_360)
    s365 = get_day_count_strategy(DayCountConvention.ACT_365)

    assert s360.year_fraction(date(2025, 1, 1), date(2025, 4, 1)) == Decimal("90") / Decimal("360")
    assert s365.year_fraction(date(2025, 1, 1), date(2025, 3, 15)) == Decimal("73") / Decimal("365")


def test_act_act_isda_leap_year_boundary() -> None:
    s = get_day_count_strategy(DayCountConvention.ACT_ACT_ISDA)
    # Full leap year 2024-01-01 to 2025-01-01 -> 366/366 == 1
    assert s.year_fraction(date(2024, 1, 1), date(2025, 1, 1)) == Decimal("1")

    # Cross boundary: 2023-07-01 to 2024-07-01
    # 2023 segment: 184 days / 365; 2024 segment: 182 days / 366
    expected = (Decimal("184") / Decimal("365")) + (Decimal("182") / Decimal("366"))
    actual = s.year_fraction(date(2023, 7, 1), date(2024, 7, 1))
    assert abs(actual - expected) < Decimal("1e-25")


def test_act_act_icma_coupon_period_fractions() -> None:
    s = get_day_count_strategy(DayCountConvention.ACT_ACT_ICMA)
    ref_start = date(2024, 1, 15)
    ref_end = date(2024, 7, 15)  # 182 actual days in 2024 leap half-year
    # Full coupon period at frequency=2 -> 182 / (2 * 182) = 0.5
    assert s.year_fraction(ref_start, ref_end, ref_start=ref_start, ref_end=ref_end, frequency=2) == Decimal("0.5")
    # Halfway at 91 days -> 91 / (2 * 182) = 0.25
    assert s.year_fraction(ref_start, date(2024, 4, 15), ref_start=ref_start, ref_end=ref_end, frequency=2) == Decimal("0.25")


def test_day_count_error_conditions() -> None:
    for conv in DayCountConvention:
        s = get_day_count_strategy(conv)
        assert s.year_fraction(date(2025, 5, 1), date(2025, 5, 1)) == Decimal("0")
        with pytest.raises(DayCountError):
            s.year_fraction(date(2025, 5, 2), date(2025, 5, 1))

    icma = get_day_count_strategy(DayCountConvention.ACT_ACT_ICMA)
    with pytest.raises(DayCountError):
        icma.year_fraction(
            date(2025, 1, 1),
            date(2025, 3, 1),
            ref_start=date(2025, 6, 1),
            ref_end=date(2025, 1, 1),
            frequency=2,
        )
