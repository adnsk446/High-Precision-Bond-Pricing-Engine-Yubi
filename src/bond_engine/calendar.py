"""Holiday calendar management and business-day date adjustment rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from bond_engine.models import BusinessDayConvention


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Immutable business-day calendar supporting weekends and custom market holidays."""

    name: str = "DEFAULT"
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def is_business_day(self, target_date: date) -> bool:
        """Return True when target_date is neither a weekend nor a registered holiday."""
        return target_date.weekday() not in self.weekend_days and target_date not in self.holidays

    def adjust(self, target_date: date, convention: BusinessDayConvention) -> date:
        """Adjust target_date according to the specified BusinessDayConvention."""
        if convention == BusinessDayConvention.UNADJUSTED:
            return target_date

        if self.is_business_day(target_date):
            return target_date

        if convention == BusinessDayConvention.FOLLOWING:
            return self._shift_forward(target_date)

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            forward = self._shift_forward(target_date)
            if forward.month != target_date.month:
                return self._shift_backward(target_date)
            return forward

        raise ValueError(f"Unsupported business day convention: {convention}")

    def _shift_forward(self, target_date: date) -> date:
        cursor = target_date
        while not self.is_business_day(cursor):
            cursor += timedelta(days=1)
        return cursor

    def _shift_backward(self, target_date: date) -> date:
        cursor = target_date
        while not self.is_business_day(cursor):
            cursor -= timedelta(days=1)
        return cursor

    @classmethod
    def sample_india_calendar(cls) -> HolidayCalendar:
        """Construct a representative calendar with fixed annual Indian market holidays (2024-2035)."""
        fixed_holidays: set[date] = set()
        for year in range(2020, 2041):
            fixed_holidays.add(date(year, 1, 26))   # Republic Day
            fixed_holidays.add(date(year, 5, 1))    # Maharashtra Day
            fixed_holidays.add(date(year, 8, 15))   # Independence Day
            fixed_holidays.add(date(year, 10, 2))   # Gandhi Jayanti
            fixed_holidays.add(date(year, 12, 25))  # Christmas
        return cls(name="IN_FIXED_SAMPLE", holidays=frozenset(fixed_holidays))
