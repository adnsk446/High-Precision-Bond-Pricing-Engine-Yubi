"""High-precision Yield-to-Maturity (YTM) solver: Newton-Raphson with Brent fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.calendar import HolidayCalendar
from bond_engine.exceptions import SolverConvergenceError, ValidationError
from bond_engine.models import BondSpec, CashFlow
from bond_engine.pricing_decimal import (
    DECIMAL_PRECISION,
    ONE,
    ZERO,
    _cash_flow_exponents,
    _remaining_cash_flows,
    _validate_settlement,
    calculate_accrued_interest,
    dirty_price_and_derivative,
)
from bond_engine.schedule import generate_cash_flows

DEFAULT_TOLERANCE = Decimal("1e-12")
DEFAULT_MAX_ITERATIONS = 100
MIN_DERIVATIVE_MAGNITUDE = Decimal("1e-14")


@dataclass(frozen=True, slots=True)
class YTMSolution:
    """Result metadata from YTM root-finding."""

    ytm: Decimal
    solver_used: str
    iterations: int
    price_residual: Decimal


def solve_ytm(
    bond: BondSpec,
    settlement_date: date,
    target_price: Decimal,
    *,
    is_clean_price: bool = True,
    initial_guess: Decimal | None = None,
    tolerance: Decimal = DEFAULT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    calendar: HolidayCalendar | None = None,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> YTMSolution:
    """Solve for Yield-to-Maturity given a clean or dirty target price.

    Uses Newton-Raphson as primary solver and automatically falls back to
    bracketed Brent's method on invalid guesses, near-zero derivatives, or
    non-convergence. Raises SolverConvergenceError if no valid root exists.
    """
    if not isinstance(target_price, Decimal) or not target_price.is_finite():
        raise ValidationError("target_price must be a finite Decimal.")
    if tolerance <= ZERO:
        raise ValidationError("tolerance must be positive.")
    if max_iterations <= 0:
        raise ValidationError("max_iterations must be positive.")

    _validate_settlement(bond, settlement_date)
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(bond, calendar)
    remaining = _remaining_cash_flows(cfs, settlement_date)
    exponents = _cash_flow_exponents(bond, remaining, settlement_date)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        accrued = (
            calculate_accrued_interest(bond, settlement_date, cfs, calendar)
            if is_clean_price
            else ZERO
        )
        target_dirty = target_price + accrued

        if target_dirty <= ZERO:
            raise SolverConvergenceError(
                f"Target dirty price ({target_dirty}) must be strictly positive to solve YTM."
            )

        freq = bond.frequency if bond.frequency > 0 else 1
        freq_dec = Decimal(freq)
        domain_floor = -freq_dec + Decimal("1e-6")

        def objective(y: Decimal) -> Decimal:
            price_y, _ = dirty_price_and_derivative(bond, settlement_date, y, remaining, exponents)
            return price_y - target_dirty

        # Determine initial guess
        guess = initial_guess if initial_guess is not None else (
            bond.coupon_rate if bond.coupon_rate > ZERO else Decimal("0.05")
        )

        # Primary: Newton-Raphson (only if initial guess is inside valid domain and finite)
        if guess.is_finite() and guess > domain_floor and guess <= Decimal("50"):
            nr_result = _newton_raphson(
                bond=bond,
                settlement_date=settlement_date,
                remaining=remaining,
                exponents=exponents,
                target_dirty=target_dirty,
                initial_guess=guess,
                domain_floor=domain_floor,
                tolerance=tolerance,
                max_iterations=max_iterations,
            )
            if nr_result is not None:
                return nr_result

        # Fallback: Bracketed Brent's method
        return _brent_fallback(
            objective=objective,
            guess=guess if (guess.is_finite() and guess > domain_floor) else Decimal("0.05"),
            domain_floor=domain_floor,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )


def _newton_raphson(
    *,
    bond: BondSpec,
    settlement_date: date,
    remaining: tuple[CashFlow, ...],
    exponents: tuple[Decimal, ...],
    target_dirty: Decimal,
    initial_guess: Decimal,
    domain_floor: Decimal,
    tolerance: Decimal,
    max_iterations: int,
) -> YTMSolution | None:
    y = initial_guess
    for iteration in range(1, max_iterations + 1):
        try:
            price_y, dp_dy = dirty_price_and_derivative(
                bond, settlement_date, y, remaining, exponents
            )
        except ValidationError:
            return None

        diff = price_y - target_dirty
        if abs(diff) <= tolerance:
            return YTMSolution(
                ytm=y,
                solver_used="newton_raphson",
                iterations=iteration,
                price_residual=diff,
            )

        if abs(dp_dy) < MIN_DERIVATIVE_MAGNITUDE:
            return None

        step = diff / dp_dy
        next_y = y - step

        # Guard against stepping outside compounding domain or exploding
        if next_y <= domain_floor or next_y > Decimal("100"):
            # One damped step attempt; if still invalid, yield to Brent fallback
            next_y = y - step * Decimal("0.5")
            if next_y <= domain_floor or next_y > Decimal("100"):
                return None

        if abs(next_y - y) <= tolerance and abs(diff) <= tolerance * Decimal("100"):
            price_next, _ = dirty_price_and_derivative(
                bond, settlement_date, next_y, remaining, exponents
            )
            res = price_next - target_dirty
            if abs(res) <= tolerance:
                return YTMSolution(
                    ytm=next_y,
                    solver_used="newton_raphson",
                    iterations=iteration,
                    price_residual=res,
                )
        y = next_y

    return None


def _find_bracket(
    objective,
    anchor: Decimal,
    domain_floor: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Expand bracket around anchor to locate a sign change f(a) * f(b) <= 0."""
    low = max(domain_floor, anchor - Decimal("0.05"))
    high = min(Decimal("10.0"), anchor + Decimal("0.05"))

    f_low = objective(low)
    f_high = objective(high)

    for _ in range(30):
        if f_low == ZERO:
            return low, low, f_low, f_low
        if f_high == ZERO:
            return high, high, f_high, f_high
        if (f_low > ZERO and f_high < ZERO) or (f_low < ZERO and f_high > ZERO):
            return low, high, f_low, f_high

        if f_low < ZERO and f_high < ZERO:
            # Price too low at low yield -> push low closer to domain_floor
            if low <= domain_floor + Decimal("1e-5"):
                break
            low = domain_floor + (low - domain_floor) * Decimal("0.25")
            f_low = objective(low)
        else:
            # Price still above target at high yield -> expand high
            if high >= Decimal("500"):
                break
            high = high * Decimal("2") + Decimal("0.5")
            f_high = objective(high)

    raise SolverConvergenceError(
        "Unable to bracket YTM root within domain; target price may be unattainable."
    )


def _brent_fallback(
    *,
    objective,
    guess: Decimal,
    domain_floor: Decimal,
    tolerance: Decimal,
    max_iterations: int,
) -> YTMSolution:
    """Standard Brent-Dekker root finder in pure Decimal."""
    a, b, fa, fb = _find_bracket(objective, guess, domain_floor)
    if fa == ZERO:
        return YTMSolution(ytm=a, solver_used="brent", iterations=0, price_residual=ZERO)
    if fb == ZERO:
        return YTMSolution(ytm=b, solver_used="brent", iterations=0, price_residual=ZERO)

    c = a
    fc = fa
    d = b - a
    e = d
    two = Decimal("2")
    three = Decimal("3")
    half = Decimal("0.5")
    eps = Decimal("1e-28")

    for iteration in range(1, max_iterations + 1):
        if (fb > ZERO and fc > ZERO) or (fb < ZERO and fc < ZERO):
            c = a
            fc = fa
            d = b - a
            e = d

        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = two * eps * abs(b) + half * tolerance
        xm = half * (c - b)

        if abs(xm) <= tol1 or abs(fb) <= tolerance:
            return YTMSolution(
                ytm=b,
                solver_used="brent",
                iterations=iteration,
                price_residual=fb,
            )

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = two * xm * s
                q = ONE - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (two * xm * q * (q - r) - (b - a) * (r - ONE))
                q = (q - ONE) * (r - ONE) * (s - ONE)

            if p > ZERO:
                q = -q
            p = abs(p)
            min1 = three * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if two * p < min(min1, min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b = b + d
        else:
            b = b + (tol1 if xm >= ZERO else -tol1)
        fb = objective(b)

    raise SolverConvergenceError(
        f"Brent fallback failed to converge within {max_iterations} iterations (residual={fb})."
    )
