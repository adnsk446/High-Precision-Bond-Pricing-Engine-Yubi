"""Vectorized NumPy batch bond pricing and risk analytics engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from bond_engine.calendar import HolidayCalendar
from bond_engine.day_count import get_day_count_strategy
from bond_engine.exceptions import ValidationError
from bond_engine.models import BondSpec
from bond_engine.schedule import generate_cash_flows


@dataclass(frozen=True, slots=True)
class BatchBondInputs:
    """Contiguous NumPy arrays representing a batch of regular fixed-rate or zero-coupon bonds."""

    face_values: NDArray[np.float64]
    coupon_rates: NDArray[np.float64]
    frequencies: NDArray[np.int64]
    ytms: NDArray[np.float64]
    n_periods: NDArray[np.int64]
    elapsed_fractions: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = self.face_values.shape[0]
        arrays = (
            self.face_values,
            self.coupon_rates,
            self.frequencies,
            self.ytms,
            self.n_periods,
            self.elapsed_fractions,
        )
        if any(arr.ndim != 1 or arr.shape[0] != n for arr in arrays):
            raise ValidationError("All BatchBondInputs arrays must be 1D with identical length.")
        if n == 0:
            raise ValidationError("BatchBondInputs cannot be empty.")
        if np.any(self.face_values <= 0):
            raise ValidationError("All face_values must be positive.")
        if np.any(self.n_periods <= 0):
            raise ValidationError("All n_periods must be positive.")
        if np.any((self.elapsed_fractions < 0) | (self.elapsed_fractions >= 1)):
            raise ValidationError("elapsed_fractions must lie in [0, 1).")


@dataclass(frozen=True, slots=True)
class BatchValuationResult:
    """Vectorized valuation and risk output arrays aligned with BatchBondInputs."""

    dirty_prices: NDArray[np.float64]
    clean_prices: NDArray[np.float64]
    accrued_interest: NDArray[np.float64]
    macaulay_durations: NDArray[np.float64]
    modified_durations: NDArray[np.float64]
    convexities: NDArray[np.float64]
    dv01s: NDArray[np.float64]


def price_batch_kernel_numpy(inputs: BatchBondInputs) -> BatchValuationResult:
    """O(1)-per-bond closed-form vectorized DCF valuation and analytics in float64 NumPy.

    Handles coupon bonds (f in {1, 2, 4, 12}) and zero-coupon bonds (f == 0,
    where n_periods == 1 and elapsed_fractions encodes 1 - t_years so k_0 = t_years).
    """
    fv = np.asarray(inputs.face_values, dtype=np.float64)
    cr = np.asarray(inputs.coupon_rates, dtype=np.float64)
    freq_raw = np.asarray(inputs.frequencies, dtype=np.int64)
    ytm = np.asarray(inputs.ytms, dtype=np.float64)
    n_per = np.asarray(inputs.n_periods, dtype=np.float64)
    alpha = np.asarray(inputs.elapsed_fractions, dtype=np.float64)

    is_zero = freq_raw == 0
    freq = np.where(is_zero, 1.0, freq_raw.astype(np.float64))
    r = ytm / freq
    one_plus_r = 1.0 + r

    if np.any(one_plus_r <= 0.0):
        raise ValidationError("Batch contains ytm violating compounding domain 1 + y/f > 0.")

    coupon = np.where(is_zero, 0.0, fv * cr / freq)
    accrued = coupon * alpha

    v = 1.0 / one_plus_r
    near_zero_r = np.abs(r) < 1e-10
    r_safe = np.where(near_zero_r, 1.0, r)
    one_minus_v = 1.0 - v
    one_minus_v_safe = np.where(near_zero_r, 1.0, one_minus_v)

    v_n = np.power(v, n_per)
    v_n1 = v_n * v
    v_n2 = v_n1 * v

    # S0 = sum_{m=1..N} v^m, S1 = sum_{m=1..N} m v^m, S2 = sum_{m=1..N} m^2 v^m
    s0_reg = (1.0 - v_n) / r_safe
    s0_zero = n_per
    s0 = np.where(near_zero_r, s0_zero, s0_reg)

    s1_reg = v * (1.0 - (n_per + 1.0) * v_n + n_per * v_n1) / (one_minus_v_safe * one_minus_v_safe)
    s1_zero = 0.5 * n_per * (n_per + 1.0)
    s1 = np.where(near_zero_r, s1_zero, s1_reg)

    s2_reg = (
        v
        * (
            1.0
            + v
            - (n_per + 1.0) * (n_per + 1.0) * v_n
            + (2.0 * n_per * n_per + 2.0 * n_per - 1.0) * v_n1
            - (n_per * n_per) * v_n2
        )
        / (one_minus_v_safe * one_minus_v_safe * one_minus_v_safe)
    )
    s2_zero = n_per * (n_per + 1.0) * (2.0 * n_per + 1.0) / 6.0
    s2 = np.where(near_zero_r, s2_zero, s2_reg)

    shift = np.power(one_plus_r, alpha)

    # Dirty price: shift * (coupon * S0 + fv * v^N)
    dirty_prices = shift * (coupon * s0 + fv * v_n)
    clean_prices = dirty_prices - accrued

    # Sum_{m=1..N} k_m * PV_m where k_m = m - alpha (in coupon periods)
    weighted_k_pv = shift * (
        coupon * (s1 - alpha * s0) + fv * (n_per - alpha) * v_n
    )
    macaulay_durations = (weighted_k_pv / freq) / dirty_prices
    modified_durations = macaulay_durations / one_plus_r

    # Sum_{m=1..N} k_m * (k_m + 1) * PV_m
    sum_k_k1_s = s2 + (1.0 - 2.0 * alpha) * s1 - alpha * (1.0 - alpha) * s0
    k_n = n_per - alpha
    weighted_k_k1_pv = shift * (
        coupon * sum_k_k1_s + fv * k_n * (k_n + 1.0) * v_n
    )
    convexities = (weighted_k_k1_pv / (freq * freq)) / (dirty_prices * one_plus_r * one_plus_r)
    dv01s = dirty_prices * modified_durations * 1e-4

    return BatchValuationResult(
        dirty_prices=dirty_prices,
        clean_prices=clean_prices,
        accrued_interest=accrued,
        macaulay_durations=macaulay_durations,
        modified_durations=modified_durations,
        convexities=convexities,
        dv01s=dv01s,
    )


def price_cashflow_matrix_numpy(
    cash_flows: NDArray[np.float64],
    exponents: NDArray[np.float64],
    frequencies: NDArray[np.int64],
    ytms: NDArray[np.float64],
    accrued_interest: NDArray[np.float64],
) -> BatchValuationResult:
    """General 2D-padded vectorized pricing kernel supporting irregular/stub schedules.

    cash_flows: shape (B, M)
    exponents:  shape (B, M) in periodic units k_i = t_i * f
    """
    cf = np.asarray(cash_flows, dtype=np.float64)
    k = np.asarray(exponents, dtype=np.float64)
    freq = np.where(frequencies == 0, 1.0, np.asarray(frequencies, dtype=np.float64))[:, None]
    r = np.asarray(ytms, dtype=np.float64)[:, None] / freq
    one_plus_r = 1.0 + r
    if np.any(one_plus_r <= 0.0):
        raise ValidationError("Batch contains ytm violating compounding domain 1 + y/f > 0.")

    df = np.exp(-k * np.log(one_plus_r))
    pv = cf * df
    dirty = np.sum(pv, axis=1)
    clean = dirty - np.asarray(accrued_interest, dtype=np.float64)

    t_years = k / freq
    mac_dur = np.sum(t_years * pv, axis=1) / dirty
    one_plus_r_1d = one_plus_r[:, 0]
    mod_dur = mac_dur / one_plus_r_1d
    conv = np.sum(pv * t_years * (t_years + (1.0 / freq)), axis=1) / (
        dirty * one_plus_r_1d * one_plus_r_1d
    )
    dv01 = dirty * mod_dur * 1e-4

    return BatchValuationResult(
        dirty_prices=dirty,
        clean_prices=clean,
        accrued_interest=np.asarray(accrued_interest, dtype=np.float64),
        macaulay_durations=mac_dur,
        modified_durations=mod_dur,
        convexities=conv,
        dv01s=dv01,
    )


def build_batch_inputs_from_specs(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    ytms: Sequence[float],
    calendar: HolidayCalendar | None = None,
) -> tuple[BatchBondInputs, bool]:
    """Convert BondSpec objects to BatchBondInputs when all schedules are regular.

    Returns (BatchBondInputs, all_regular_flag). If any bond has stubs, callers
    should route through price_bonds_batch() which automatically uses the matrix kernel.
    """
    if not (len(bonds) == len(settlement_dates) == len(ytms)):
        raise ValidationError("bonds, settlement_dates, and ytms must have identical lengths.")
    n = len(bonds)
    if n == 0:
        raise ValidationError("Cannot build batch inputs from empty sequence.")

    cal = calendar or HolidayCalendar()
    fvs = np.empty(n, dtype=np.float64)
    crs = np.empty(n, dtype=np.float64)
    freqs = np.empty(n, dtype=np.int64)
    ytm_arr = np.asarray(ytms, dtype=np.float64)
    n_pers = np.empty(n, dtype=np.int64)
    alphas = np.empty(n, dtype=np.float64)
    all_regular = True

    for idx, (bond, settle) in enumerate(zip(bonds, settlement_dates, strict=True)):
        if settle < bond.issue_date or settle >= bond.maturity_date:
            raise ValidationError(f"Invalid settlement_date {settle} for bond {bond.bond_id}.")
        cfs = generate_cash_flows(bond, cal)
        rem = [cf for cf in cfs if cf.accrual_end > settle]
        if any(cf.is_stub for cf in rem):
            all_regular = False

        fvs[idx] = float(bond.face_value)
        crs[idx] = float(bond.coupon_rate)
        freqs[idx] = bond.frequency
        n_pers[idx] = len(rem)

        strategy = get_day_count_strategy(bond.day_count)
        if bond.frequency == 0:
            t_years = float(
                strategy.year_fraction(
                    settle,
                    rem[0].accrual_end,
                    ref_start=rem[0].accrual_start,
                    ref_end=rem[0].accrual_end,
                    frequency=1,
                )
            )
            n_z = max(1, math.ceil(t_years))
            n_pers[idx] = n_z
            alphas[idx] = n_z - t_years
        else:
            cf0 = rem[0]
            if settle <= cf0.accrual_start:
                alphas[idx] = 0.0
            else:
                d_el = float(
                    strategy.year_fraction(
                        cf0.accrual_start,
                        settle,
                        ref_start=cf0.accrual_start,
                        ref_end=cf0.accrual_end,
                        frequency=bond.frequency,
                    )
                )
                d_tot = float(
                    strategy.year_fraction(
                        cf0.accrual_start,
                        cf0.accrual_end,
                        ref_start=cf0.accrual_start,
                        ref_end=cf0.accrual_end,
                        frequency=bond.frequency,
                    )
                )
                alphas[idx] = d_el / d_tot

    return (
        BatchBondInputs(
            face_values=fvs,
            coupon_rates=crs,
            frequencies=freqs,
            ytms=ytm_arr,
            n_periods=n_pers,
            elapsed_fractions=alphas,
        ),
        all_regular,
    )


def price_bonds_batch(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    ytms: Sequence[float],
    calendar: HolidayCalendar | None = None,
) -> BatchValuationResult:
    """Full-pipeline batch valuation supporting both regular and stub-period BondSpecs."""
    if not (len(bonds) == len(settlement_dates) == len(ytms)):
        raise ValidationError("bonds, settlement_dates, and ytms must have identical lengths.")
    if not bonds:
        raise ValidationError("bonds sequence cannot be empty.")

    cal = calendar or HolidayCalendar()
    # Fast check: try regular path; if stubs exist or zero-coupon > 1y (alpha < 0), use matrix kernel
    inputs, all_regular = build_batch_inputs_from_specs(bonds, settlement_dates, ytms, cal)
    if all_regular and np.all((inputs.elapsed_fractions >= 0.0) & (inputs.elapsed_fractions < 1.0)):
        return price_batch_kernel_numpy(inputs)

    # General matrix fallback for stub periods or multi-year zero-coupon bonds
    n = len(bonds)
    schedules: list[list[tuple[float, float]]] = []
    accrued = np.zeros(n, dtype=np.float64)
    freqs = np.empty(n, dtype=np.int64)
    max_len = 0

    for idx, (bond, settle) in enumerate(zip(bonds, settlement_dates, strict=True)):
        cfs = generate_cash_flows(bond, cal)
        rem = [cf for cf in cfs if cf.accrual_end > settle]
        freqs[idx] = bond.frequency
        strategy = get_day_count_strategy(bond.day_count)
        freq_val = bond.frequency if bond.frequency > 0 else 1

        if bond.frequency == 0:
            t_years = float(
                strategy.year_fraction(
                    settle,
                    rem[0].accrual_end,
                    ref_start=rem[0].accrual_start,
                    ref_end=rem[0].accrual_end,
                    frequency=1,
                )
            )
            schedules.append([(float(rem[0].total_amount), t_years)])
            accrued[idx] = 0.0
            max_len = max(max_len, 1)
            continue

        cf0 = rem[0]
        if settle <= cf0.accrual_start:
            el_frac = 0.0
        else:
            d_el = float(
                strategy.year_fraction(
                    cf0.accrual_start, settle,
                    ref_start=cf0.accrual_start, ref_end=cf0.accrual_end, frequency=freq_val
                )
            )
            d_tot = float(
                strategy.year_fraction(
                    cf0.accrual_start, cf0.accrual_end,
                    ref_start=cf0.accrual_start, ref_end=cf0.accrual_end, frequency=freq_val
                )
            )
            el_frac = d_el / d_tot
        accrued[idx] = float(cf0.coupon_amount) * el_frac

        bond_rows: list[tuple[float, float]] = []
        first_len = (
            float(
                strategy.year_fraction(
                    cf0.accrual_start, cf0.accrual_end,
                    ref_start=cf0.accrual_start, ref_end=cf0.accrual_end, frequency=freq_val
                )
            ) * freq_val
            if cf0.is_stub
            else 1.0
        )
        k_cur = first_len * (1.0 - el_frac)
        bond_rows.append((float(cf0.total_amount), k_cur))
        for cf in rem[1:]:
            p_len = (
                float(
                    strategy.year_fraction(
                        cf.accrual_start, cf.accrual_end,
                        ref_start=cf.accrual_start, ref_end=cf.accrual_end, frequency=freq_val
                    )
                ) * freq_val
                if cf.is_stub
                else 1.0
            )
            k_cur += p_len
            bond_rows.append((float(cf.total_amount), k_cur))

        schedules.append(bond_rows)
        max_len = max(max_len, len(bond_rows))

    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    k_mat = np.zeros((n, max_len), dtype=np.float64)
    for idx, rows in enumerate(schedules):
        for j, (amt, k_val) in enumerate(rows):
            cf_mat[idx, j] = amt
            k_mat[idx, j] = k_val

    return price_cashflow_matrix_numpy(
        cf_mat,
        k_mat,
        freqs,
        np.asarray(ytms, dtype=np.float64),
        accrued,
    )
