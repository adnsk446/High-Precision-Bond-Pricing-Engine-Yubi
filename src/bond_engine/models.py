"""Core immutable domain models and enums for fixed-income valuation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from bond_engine.exceptions import ValidationError

VALID_FREQUENCIES = frozenset({0, 1, 2, 4, 12})


class BusinessDayConvention(str, Enum):
    """Business-day adjustment conventions for coupon and settlement dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count fraction conventions."""

    THIRTY_360 = "30/360"
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


class StubType(str, Enum):
    """Coupon schedule stub-period alignment."""

    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


def _to_decimal(value: Decimal | int | float | str, field_name: str) -> Decimal:
    """Convert scalar input to Decimal without accidental binary float artifacts."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValidationError(f"{field_name} must be finite, got {value}")
        return value
    if isinstance(value, float):
        raise ValidationError(
            f"{field_name} must be passed as Decimal, int, or str to prevent float rounding"
        )
    try:
        dec = Decimal(value)
    except Exception as exc:
        raise ValidationError(f"Invalid Decimal value for {field_name}: {value}") from exc
    if not dec.is_finite():
        raise ValidationError(f"{field_name} must be finite, got {value}")
    return dec


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Validated term-sheet specification for a fixed-rate or zero-coupon bond."""

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    frequency: int
    issue_date: date
    maturity_date: date
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.SHORT_FIRST
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    currency: str = "INR"

    def __post_init__(self) -> None:
        if not self.bond_id or not self.bond_id.strip():
            raise ValidationError("bond_id must be a non-empty string.")
        fv = _to_decimal(self.face_value, "face_value")
        cr = _to_decimal(self.coupon_rate, "coupon_rate")
        object.__setattr__(self, "face_value", fv)
        object.__setattr__(self, "coupon_rate", cr)

        if fv <= Decimal("0"):
            raise ValidationError(f"face_value must be positive, got {fv}")
        if cr < Decimal("0"):
            raise ValidationError(f"coupon_rate cannot be negative, got {cr}")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValidationError(
                f"frequency must be one of {sorted(VALID_FREQUENCIES)}, got {self.frequency}"
            )
        if self.frequency == 0 and cr != Decimal("0"):
            raise ValidationError("Zero-coupon bond (frequency=0) must have coupon_rate=0.")
        if self.maturity_date <= self.issue_date:
            raise ValidationError(
                f"maturity_date ({self.maturity_date}) must be strictly after issue_date ({self.issue_date})."
            )
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValidationError(
                    "first_coupon_date must lie strictly after issue_date and on or before maturity_date."
                )
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValidationError(
                    "penultimate_coupon_date must lie on or after issue_date and strictly before maturity_date."
                )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValidationError("first_coupon_date cannot exceed penultimate_coupon_date.")


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single contractual coupon and/or principal cash flow."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool = False
    unadjusted_start: date | None = None
    unadjusted_end: date | None = None


@dataclass(frozen=True, slots=True)
class ValuationResult:
    """Complete deterministic valuation and risk analytics output for a single bond."""

    bond_id: str
    settlement_date: date
    ytm: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    cash_flows: tuple[CashFlow, ...]
