"""Pluggable Day-Count Convention strategies using high-precision Decimal arithmetic."""

from __future__ import annotations

import calendar as std_calendar
from abc import ABC, abstractmethod
from datetime import date
from decimal import Decimal

from bond_engine.exceptions import DayCountError
from bond_engine.models import DayCountConvention

_D360 = Decimal("360")
_D365 = Decimal("365")
_D366 = Decimal("366")
_D30 = Decimal("30")


class DayCountStrategy(ABC):
    """Abstract base strategy for fixed-income day-count fraction calculations."""

    convention: DayCountConvention

    @abstractmethod
    def day_count(self, start: date, end: date) -> int:
        """Compute the convention-specific day count between start (inclusive) and end (exclusive)."""

    @abstractmethod
    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        """Compute the year fraction between start and end as a high-precision Decimal."""

    @staticmethod
    def _validate_dates(start: date, end: date) -> None:
        if end < start:
            raise DayCountError(f"end date ({end}) cannot precede start date ({start}).")


class Thirty360Strategy(DayCountStrategy):
    """30/360 US (Bond Basis) day-count convention."""

    convention = DayCountConvention.THIRTY_360

    def day_count(self, start: date, end: date) -> int:
        self._validate_dates(start, end)
        d1 = min(start.day, 30)
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        days = self.day_count(start, end)
        return Decimal(days) / _D360


class Act360Strategy(DayCountStrategy):
    """ACT/360 money-market day-count convention."""

    convention = DayCountConvention.ACT_360

    def day_count(self, start: date, end: date) -> int:
        self._validate_dates(start, end)
        return (end - start).days

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        return Decimal(self.day_count(start, end)) / _D360


class Act365Strategy(DayCountStrategy):
    """ACT/365 (Fixed) day-count convention."""

    convention = DayCountConvention.ACT_365

    def day_count(self, start: date, end: date) -> int:
        self._validate_dates(start, end)
        return (end - start).days

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        return Decimal(self.day_count(start, end)) / _D365


class ActActISDAStrategy(DayCountStrategy):
    """ACT/ACT (ISDA) day-count convention splitting across leap and non-leap years."""

    convention = DayCountConvention.ACT_ACT_ISDA

    def day_count(self, start: date, end: date) -> int:
        self._validate_dates(start, end)
        return (end - start).days

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        self._validate_dates(start, end)
        if start == end:
            return Decimal("0")

        total = Decimal("0")
        for year in range(start.year, end.year + 1):
            seg_start = start if year == start.year else date(year, 1, 1)
            seg_end = end if year == end.year else date(year + 1, 1, 1)
            seg_days = (seg_end - seg_start).days
            denom = _D366 if std_calendar.isleap(year) else _D365
            total += Decimal(seg_days) / denom
        return total


class ActActICMAStrategy(DayCountStrategy):
    """ACT/ACT (ICMA) bond day-count convention using coupon reference period and frequency."""

    convention = DayCountConvention.ACT_ACT_ICMA

    def day_count(self, start: date, end: date) -> int:
        self._validate_dates(start, end)
        return (end - start).days

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        self._validate_dates(start, end)
        if start == end:
            return Decimal("0")

        if ref_start is None or ref_end is None:
            ref_start, ref_end = start, end

        if ref_end <= ref_start:
            raise DayCountError(
                f"ACT/ACT ICMA requires ref_end ({ref_end}) > ref_start ({ref_start})."
            )

        freq = 1 if (frequency is None or frequency == 0) else frequency
        if freq <= 0:
            raise DayCountError(f"ACT/ACT ICMA requires positive frequency, got {freq}")

        numerator = Decimal((end - start).days)
        denominator = Decimal(freq) * Decimal((ref_end - ref_start).days)
        return numerator / denominator


_STRATEGY_REGISTRY: dict[DayCountConvention, DayCountStrategy] = {
    DayCountConvention.THIRTY_360: Thirty360Strategy(),
    DayCountConvention.ACT_360: Act360Strategy(),
    DayCountConvention.ACT_365: Act365Strategy(),
    DayCountConvention.ACT_ACT_ISDA: ActActISDAStrategy(),
    DayCountConvention.ACT_ACT_ICMA: ActActICMAStrategy(),
}


def get_day_count_strategy(convention: DayCountConvention) -> DayCountStrategy:
    """Resolve the singleton DayCountStrategy for a given convention."""
    strategy = _STRATEGY_REGISTRY.get(convention)
    if strategy is None:
        raise DayCountError(f"Unsupported day-count convention: {convention}")
    return strategy
