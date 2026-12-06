"""High-precision Decimal bond pricing, accrued interest, and risk analytics core."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bond_engine.calendar import HolidayCalendar
from bond_engine.day_count import get_day_count_strategy
from bond_engine.exceptions import ValidationError
from bond_engine.models import BondSpec, CashFlow, ValuationResult
from bond_engine.schedule import generate_cash_flows

DECIMAL_PRECISION = 34
ZERO = Decimal("0")
ONE = Decimal("1")
BPS_SCALE = Decimal("0.0001")


def _validate_settlement(bond: BondSpec, settlement_date: date) -> None:
    if settlement_date < bond.issue_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) cannot precede issue_date ({bond.issue_date})."
        )
    if settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) must precede maturity_date ({bond.maturity_date})."
        )


def _remaining_cash_flows(
    cash_flows: tuple[CashFlow, ...],
    settlement_date: date,
) -> tuple[CashFlow, ...]:
    remaining = tuple(cf for cf in cash_flows if cf.accrual_end > settlement_date)
    if not remaining:
        raise ValidationError(f"No remaining cash flows after settlement_date={settlement_date}.")
    return remaining


def _period_elapsed_fraction(
    bond: BondSpec,
    current_cf: CashFlow,
    settlement_date: date,
) -> Decimal:
    """Fraction of current coupon period elapsed between accrual_start and settlement_date."""
    if settlement_date <= current_cf.accrual_start:
        return ZERO

    strategy = get_day_count_strategy(bond.day_count)
    freq = bond.frequency if bond.frequency > 0 else 1

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        dcf_elapsed = strategy.year_fraction(
            current_cf.accrual_start,
            settlement_date,
            ref_start=current_cf.accrual_start,
            ref_end=current_cf.accrual_end,
            frequency=freq,
        )
        dcf_period = strategy.year_fraction(
            current_cf.accrual_start,
            current_cf.accrual_end,
            ref_start=current_cf.accrual_start,
            ref_end=current_cf.accrual_end,
            frequency=freq,
        )
        if dcf_period <= ZERO:
            raise ValidationError("Coupon accrual period has zero day-count length.")
        return dcf_elapsed / dcf_period


def calculate_accrued_interest(
    bond: BondSpec,
    settlement_date: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute exact accrued interest at settlement_date in currency units."""
    _validate_settlement(bond, settlement_date)
    if bond.frequency == 0 or bond.coupon_rate == ZERO:
        return ZERO

    cfs = cash_flows if cash_flows is not None else generate_cash_flows(bond, calendar)
    remaining = _remaining_cash_flows(cfs, settlement_date)
    current_cf = remaining[0]
    elapsed_frac = _period_elapsed_fraction(bond, current_cf, settlement_date)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return current_cf.coupon_amount * elapsed_frac


def _cash_flow_exponents(
    bond: BondSpec,
    remaining: tuple[CashFlow, ...],
    settlement_date: date,
) -> tuple[Decimal, ...]:
    """Compute compounding period exponents k_i (in periods of length 1/f) from settlement_date."""
    strategy = get_day_count_strategy(bond.day_count)
    freq = bond.frequency if bond.frequency > 0 else 1
    freq_dec = Decimal(freq)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        if bond.frequency == 0:
            # Zero-coupon bond: annual compounding using day-count year fraction
            t_years = strategy.year_fraction(
                settlement_date,
                remaining[0].accrual_end,
                ref_start=remaining[0].accrual_start,
                ref_end=remaining[0].accrual_end,
                frequency=1,
            )
            return (t_years,)

        exponents: list[Decimal] = []
        current_cf = remaining[0]
        elapsed_frac = _period_elapsed_fraction(bond, current_cf, settlement_date)

        # Length of first period in standard coupon periods (1 for regular, !=1 for stub)
        if current_cf.is_stub:
            first_period_len = (
                strategy.year_fraction(
                    current_cf.accrual_start,
                    current_cf.accrual_end,
                    ref_start=current_cf.accrual_start,
                    ref_end=current_cf.accrual_end,
                    frequency=freq,
                )
                * freq_dec
            )
        else:
            first_period_len = ONE

        k_cursor = first_period_len * (ONE - elapsed_frac)
        exponents.append(k_cursor)

        for cf in remaining[1:]:
            if cf.is_stub:
                period_len = (
                    strategy.year_fraction(
                        cf.accrual_start,
                        cf.accrual_end,
                        ref_start=cf.accrual_start,
                        ref_end=cf.accrual_end,
                        frequency=freq,
                    )
                    * freq_dec
                )
            else:
                period_len = ONE
            k_cursor = k_cursor + period_len
            exponents.append(k_cursor)

        return tuple(exponents)


def discount_factor(periodic_rate: Decimal, period_exponent: Decimal) -> Decimal:
    """Compute (1 + periodic_rate)^(-period_exponent) with 34-digit Decimal precision."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        base = ONE + periodic_rate
        if base <= ZERO:
            raise ValidationError(
                f"Yield results in non-positive compounding base (1 + y/f = {base})."
            )
        if period_exponent == ZERO:
            return ONE
        return (-period_exponent * base.ln()).exp()


def price_bond_decimal(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal,
    calendar: HolidayCalendar | None = None,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> ValuationResult:
    """Value a bond and compute Clean/Dirty Price, Accrued Interest, Duration, Convexity, and DV01."""
    if not isinstance(ytm, Decimal):
        raise ValidationError("ytm must be passed as Decimal to preserve financial precision.")
    if not ytm.is_finite():
        raise ValidationError(f"ytm must be finite, got {ytm}")

    _validate_settlement(bond, settlement_date)
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(bond, calendar)
    remaining = _remaining_cash_flows(cfs, settlement_date)

    freq = bond.frequency if bond.frequency > 0 else 1
    freq_dec = Decimal(freq)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        periodic_yield = ytm / freq_dec
        if ONE + periodic_yield <= ZERO:
            raise ValidationError(
                f"ytm ({ytm}) violates compounding domain y > -{freq_dec}."
            )

        exponents = _cash_flow_exponents(bond, remaining, settlement_date)
        accrued = calculate_accrued_interest(bond, settlement_date, cfs, calendar)

        dirty_price = ZERO
        weighted_time_pv = ZERO
        convexity_sum = ZERO

        ln_base = (ONE + periodic_yield).ln()
        for cf, k_i in zip(remaining, exponents, strict=True):
            df = (-k_i * ln_base).exp()
            pv = cf.total_amount * df
            t_years = k_i / freq_dec

            dirty_price += pv
            weighted_time_pv += t_years * pv
            convexity_sum += pv * t_years * (t_years + (ONE / freq_dec))

        if dirty_price <= ZERO:
            raise ValidationError("Computed dirty price is non-positive.")

        clean_price = dirty_price - accrued
        mac_duration = weighted_time_pv / dirty_price
        one_plus_r = ONE + periodic_yield
        mod_duration = mac_duration / one_plus_r
        convexity = convexity_sum / (dirty_price * one_plus_r * one_plus_r)
        dv01 = dirty_price * mod_duration * BPS_SCALE

    return ValuationResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        ytm=ytm,
        dirty_price=dirty_price,
        clean_price=clean_price,
        accrued_interest=accrued,
        macaulay_duration=mac_duration,
        modified_duration=mod_duration,
        convexity=convexity,
        dv01=dv01,
        cash_flows=remaining,
    )


def dirty_price_and_derivative(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal,
    remaining: tuple[CashFlow, ...],
    exponents: tuple[Decimal, ...],
) -> tuple[Decimal, Decimal]:
    """Fast internal helper returning (dirty_price, dP/dy) for YTM root-finding."""
    freq = bond.frequency if bond.frequency > 0 else 1
    freq_dec = Decimal(freq)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        periodic_yield = ytm / freq_dec
        one_plus_r = ONE + periodic_yield
        if one_plus_r <= ZERO:
            raise ValidationError(f"ytm ({ytm}) violates compounding domain y > -{freq_dec}.")

        ln_base = one_plus_r.ln()
        dirty = ZERO
        weighted_t_pv = ZERO

        for cf, k_i in zip(remaining, exponents, strict=True):
            df = (-k_i * ln_base).exp()
            pv = cf.total_amount * df
            dirty += pv
            weighted_t_pv += (k_i / freq_dec) * pv

        dp_dy = -weighted_t_pv / one_plus_r
        return dirty, dp_dy
