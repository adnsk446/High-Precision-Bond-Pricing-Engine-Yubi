"""Coupon and principal cash-flow schedule generation with business-day and stub handling."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import Decimal

from bond_engine.calendar import HolidayCalendar
from bond_engine.day_count import get_day_count_strategy
from bond_engine.exceptions import ScheduleError
from bond_engine.models import BondSpec, CashFlow, StubType


def _add_months(anchor: date, months: int, preserve_eom: bool = False) -> date:
    """Shift anchor date by an integer number of months without day-of-month drift."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_day = std_calendar.monthrange(target_year, target_month)[1]
    if preserve_eom and anchor.day == std_calendar.monthrange(anchor.year, anchor.month)[1]:
        target_day = last_day
    else:
        target_day = min(anchor.day, last_day)
    return date(target_year, target_month, target_day)


def _is_eom(d: date) -> bool:
    return d.day == std_calendar.monthrange(d.year, d.month)[1]


def _generate_unadjusted_boundaries(bond: BondSpec) -> list[tuple[date, date, bool]]:
    """Build unadjusted (accrual_start, accrual_end, is_stub) periods for a coupon bond."""
    step = 12 // bond.frequency
    issue = bond.issue_date
    maturity = bond.maturity_date

    # Explicit first/penultimate coupon dates take precedence when supplied
    if bond.first_coupon_date is not None or bond.penultimate_coupon_date is not None:
        return _build_explicit_boundaries(bond, step)

    forward_stubs = bond.stub_type in (StubType.SHORT_LAST, StubType.LONG_LAST)
    boundaries: list[tuple[date, date, bool]] = []

    if forward_stubs:
        preserve_eom = _is_eom(issue)
        dates: list[date] = [issue]
        k = 1
        while True:
            nxt = _add_months(issue, k * step, preserve_eom=preserve_eom)
            if nxt >= maturity:
                break
            dates.append(nxt)
            k += 1

        if bond.stub_type == StubType.LONG_LAST and len(dates) >= 2 and dates[-1] != maturity:
            # Merge the last regular period with the final stub into one long last period
            dates.pop()

        if dates[-1] != maturity:
            dates.append(maturity)

        for idx in range(len(dates) - 1):
            s, e = dates[idx], dates[idx + 1]
            expected_end = _add_months(s, step, preserve_eom=preserve_eom)
            is_stub = (idx == len(dates) - 2) and (e != expected_end)
            boundaries.append((s, e, is_stub))
    else:
        preserve_eom = _is_eom(maturity)
        rev_dates: list[date] = [maturity]
        k = 1
        while True:
            prev = _add_months(maturity, -k * step, preserve_eom=preserve_eom)
            if prev <= issue:
                break
            rev_dates.append(prev)
            k += 1

        if bond.stub_type == StubType.LONG_FIRST and len(rev_dates) >= 2 and rev_dates[-1] != issue:
            # Merge the initial stub with the adjacent regular period into one long first period
            rev_dates.pop()

        if rev_dates[-1] != issue:
            rev_dates.append(issue)

        dates = list(reversed(rev_dates))
        for idx in range(len(dates) - 1):
            s, e = dates[idx], dates[idx + 1]
            expected_start = _add_months(e, -step, preserve_eom=preserve_eom)
            is_stub = (idx == 0) and (s != expected_start)
            boundaries.append((s, e, is_stub))

    if bond.stub_type == StubType.NONE and any(stub for _, _, stub in boundaries):
        raise ScheduleError(
            f"Bond {bond.bond_id} has non-aligned dates ({issue} -> {maturity}, freq={bond.frequency}) "
            "but stub_type=NONE."
        )
    return boundaries


def _build_explicit_boundaries(bond: BondSpec, step: int) -> list[tuple[date, date, bool]]:
    """Construct schedule boundaries honoring explicit first_coupon_date / penultimate_coupon_date."""
    issue = bond.issue_date
    maturity = bond.maturity_date
    first_cpn = bond.first_coupon_date
    penult_cpn = bond.penultimate_coupon_date

    dates: list[date] = [issue]
    anchor_start = first_cpn if first_cpn is not None else issue
    anchor_end = penult_cpn if penult_cpn is not None else maturity
    preserve_eom = _is_eom(anchor_end)

    if first_cpn is not None and first_cpn > issue:
        dates.append(first_cpn)

    k = 1
    while True:
        nxt = _add_months(anchor_start, k * step, preserve_eom=preserve_eom)
        if nxt >= anchor_end:
            break
        dates.append(nxt)
        k += 1

    if anchor_end > dates[-1]:
        dates.append(anchor_end)
    if maturity > dates[-1]:
        dates.append(maturity)

    boundaries: list[tuple[date, date, bool]] = []
    for idx in range(len(dates) - 1):
        s, e = dates[idx], dates[idx + 1]
        is_stub = _add_months(s, step, preserve_eom=preserve_eom) != e
        boundaries.append((s, e, is_stub))
    return boundaries


def generate_cash_flows(
    bond: BondSpec,
    calendar: HolidayCalendar | None = None,
) -> tuple[CashFlow, ...]:
    """Generate the complete deterministic CashFlow schedule for a BondSpec."""
    cal = calendar or HolidayCalendar()

    if bond.frequency == 0:
        pay_date = cal.adjust(bond.maturity_date, bond.business_day_convention)
        return (
            CashFlow(
                period_index=1,
                accrual_start=bond.issue_date,
                accrual_end=bond.maturity_date,
                payment_date=pay_date,
                coupon_amount=Decimal("0"),
                principal_amount=bond.face_value,
                total_amount=bond.face_value,
                is_stub=False,
                unadjusted_start=bond.issue_date,
                unadjusted_end=bond.maturity_date,
            ),
        )

    boundaries = _generate_unadjusted_boundaries(bond)
    if not boundaries:
        raise ScheduleError(f"Empty cash-flow schedule generated for bond {bond.bond_id}.")

    step = 12 // bond.frequency
    strategy = get_day_count_strategy(bond.day_count)
    regular_coupon = (bond.face_value * bond.coupon_rate) / Decimal(bond.frequency)

    cash_flows: list[CashFlow] = []
    n_periods = len(boundaries)

    for idx, (u_start, u_end, is_stub) in enumerate(boundaries):
        if not is_stub:
            coupon = regular_coupon
        else:
            # Compute notional reference period for stub day-count scaling
            if idx == 0:
                ref_start = _add_months(u_end, -step, preserve_eom=_is_eom(u_end))
                ref_end = u_end
            else:
                ref_start = u_start
                ref_end = _add_months(u_start, step, preserve_eom=_is_eom(u_start))

            if ref_start <= u_start:
                # Short stub: fraction of a single coupon period
                yf = strategy.year_fraction(
                    u_start,
                    u_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    frequency=bond.frequency,
                )
                coupon = bond.face_value * bond.coupon_rate * yf
            else:
                # Long stub: split into notional regular period + residual stub
                if idx == 0:
                    mid = ref_start
                    yf_stub = strategy.year_fraction(
                        u_start,
                        mid,
                        ref_start=_add_months(mid, -step, preserve_eom=_is_eom(mid)),
                        ref_end=mid,
                        frequency=bond.frequency,
                    )
                    coupon = regular_coupon + (bond.face_value * bond.coupon_rate * yf_stub)
                else:
                    mid = ref_end
                    yf_stub = strategy.year_fraction(
                        mid,
                        u_end,
                        ref_start=mid,
                        ref_end=_add_months(mid, step, preserve_eom=_is_eom(mid)),
                        frequency=bond.frequency,
                    )
                    coupon = regular_coupon + (bond.face_value * bond.coupon_rate * yf_stub)

        principal = bond.face_value if idx == n_periods - 1 else Decimal("0")
        pay_date = cal.adjust(u_end, bond.business_day_convention)
        cash_flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=u_start,
                accrual_end=u_end,
                payment_date=pay_date,
                coupon_amount=coupon,
                principal_amount=principal,
                total_amount=coupon + principal,
                is_stub=is_stub,
                unadjusted_start=u_start,
                unadjusted_end=u_end,
            )
        )

    return tuple(cash_flows)
