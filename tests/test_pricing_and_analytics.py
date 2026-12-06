"""Reference valuation and analytic sensitivity verification tests."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.exceptions import ValidationError
from bond_engine.models import BondSpec, BusinessDayConvention, DayCountConvention
from bond_engine.pricing_decimal import price_bond_decimal


def test_independent_2y_annual_dcf_reference() -> None:
    bond = BondSpec(
        bond_id="REF-2Y",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.10"),
        frequency=1,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond_decimal(bond, date(2025, 1, 1), Decimal("0.08"))
    expected_price = Decimal("100") / Decimal("1.08") + Decimal("1100") / (Decimal("1.08") ** 2)
    assert abs(res.dirty_price - expected_price) < Decimal("1e-24")
    assert res.clean_price == res.dirty_price
    assert res.accrued_interest == Decimal("0")


def test_zero_coupon_bond_reference() -> None:
    zcb = BondSpec(
        bond_id="ZCB-5Y",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        frequency=0,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        day_count=DayCountConvention.THIRTY_360,
    )
    res = price_bond_decimal(zcb, date(2025, 1, 1), Decimal("0.07"))
    expected = Decimal("1000") / (Decimal("1.07") ** 5)
    assert abs(res.dirty_price - expected) < Decimal("1e-24")
    assert abs(res.macaulay_duration - Decimal("5")) < Decimal("1e-24")
    assert res.accrued_interest == Decimal("0")


def test_duration_convexity_dv01_against_finite_differences() -> None:
    bond = BondSpec(
        bond_id="FD-CHECK",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 4, 10)
    y = Decimal("0.0700")
    h = Decimal("0.00005")  # 0.5 bps

    res = price_bond_decimal(bond, settle, y)
    p_up = price_bond_decimal(bond, settle, y + h).dirty_price
    p_dn = price_bond_decimal(bond, settle, y - h).dirty_price

    fd_dv01 = (p_dn - p_up) / (Decimal("2") * h) * Decimal("0.0001")
    fd_mod_dur = (p_dn - p_up) / (Decimal("2") * h * res.dirty_price)
    fd_conv = (p_up - Decimal("2") * res.dirty_price + p_dn) / (res.dirty_price * h * h)

    assert abs(res.dv01 - fd_dv01) < Decimal("1e-6")
    assert abs(res.modified_duration - fd_mod_dur) < Decimal("1e-6")
    assert abs(res.convexity - fd_conv) < Decimal("1e-3")


def test_invalid_pricing_inputs_raise_explicitly() -> None:
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="BAD-FLOAT",
            face_value=1000.0,  # type: ignore[arg-type]
            coupon_rate=Decimal("0.05"),
            frequency=2,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
        )

    bond = BondSpec(
        bond_id="VALID",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
    )
    with pytest.raises(ValidationError):
        price_bond_decimal(bond, date(2027, 1, 1), Decimal("0.05"))
    with pytest.raises(ValidationError):
        price_bond_decimal(bond, date(2024, 12, 31), Decimal("0.05"))
    with pytest.raises(ValidationError):
        price_bond_decimal(bond, date(2025, 6, 1), Decimal("-2.0"))  # violates y > -f
    with pytest.raises(ValidationError):
        price_bond_decimal(bond, date(2025, 6, 1), 0.05)  # type: ignore[arg-type]
