"""Investor demand elasticity, yield-spread sensitivity, and issuance pricing model."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bond_engine.exceptions import ElasticityError, SolverConvergenceError
from bond_engine.models import BondSpec
from bond_engine.pricing_decimal import price_bond_decimal
from bond_engine.ytm_solver import solve_ytm


@dataclass(frozen=True, slots=True)
class DemandMetrics:
    """Demand and elasticity snapshot at a candidate price and benchmark spread."""

    price: Decimal
    ytm: Decimal
    spread_bps: Decimal
    quantity_demanded: Decimal
    point_elasticity: Decimal
    proceeds: Decimal


@dataclass(frozen=True, slots=True)
class IssuanceOptimizationResult:
    """Optimal issuance and market-clearing price metrics for a primary bond offering."""

    supply_quantity: Decimal
    market_clearing_price: Decimal
    market_clearing_ytm: Decimal
    market_clearing_spread_bps: Decimal
    optimal_revenue_price: Decimal
    optimal_revenue_quantity: Decimal
    max_proceeds: Decimal


class DemandCurve(ABC):
    """Configurable economic model mapping bond price/spread to investor demand."""

    @abstractmethod
    def quantity_at_price(self, price: float, spread_bps: float) -> float:
        """Return investor quantity demanded at given clean/dirty price and spread (bps)."""

    @abstractmethod
    def point_elasticity(self, price: float, spread_bps: float) -> float:
        """Compute price elasticity of demand epsilon_d = (dQ/dP) * (P/Q)."""


@dataclass(frozen=True, slots=True)
class ConstantElasticityDemand(DemandCurve):
    """Isoelastic demand curve: Q(P) = base_demand * (P / ref_price)^elasticity * exp(alpha * spread_bps)."""

    base_demand: float
    reference_price: float
    elasticity: float
    spread_sensitivity: float = 0.002

    def __post_init__(self) -> None:
        if self.base_demand <= 0 or self.reference_price <= 0:
            raise ElasticityError("base_demand and reference_price must be positive.")
        if self.elasticity >= 0:
            raise ElasticityError(
                f"Normal bond demand requires negative price elasticity, got {self.elasticity}."
            )
        if self.spread_sensitivity < 0:
            raise ElasticityError("spread_sensitivity cannot be negative.")

    def quantity_at_price(self, price: float, spread_bps: float) -> float:
        if price <= 0:
            raise ElasticityError(f"price must be positive, got {price}")
        price_term = (price / self.reference_price) ** self.elasticity
        spread_term = math.exp(self.spread_sensitivity * spread_bps)
        return self.base_demand * price_term * spread_term

    def point_elasticity(self, price: float, spread_bps: float) -> float:
        if price <= 0:
            raise ElasticityError(f"price must be positive, got {price}")
        return self.elasticity


@dataclass(frozen=True, slots=True)
class LogisticSpreadDemand(DemandCurve):
    """Spread-driven logistic institutional demand curve (configurable simulation model).

    Q(spread_bps) = max_demand / (1 + exp(-steepness * (spread_bps - midpoint_spread_bps))).
    Higher yields/wider spreads (lower prices) attract greater institutional demand.
    """

    max_demand: float
    midpoint_spread_bps: float
    steepness: float = 0.04

    def __post_init__(self) -> None:
        if self.max_demand <= 0:
            raise ElasticityError("max_demand must be positive.")
        if self.steepness <= 0:
            raise ElasticityError("steepness must be positive.")

    def quantity_at_price(self, price: float, spread_bps: float) -> float:
        if price <= 0:
            raise ElasticityError(f"price must be positive, got {price}")
        exponent = -self.steepness * (spread_bps - self.midpoint_spread_bps)
        # Clamp exponent for numerical stability
        exponent = max(min(exponent, 60.0), -60.0)
        return self.max_demand / (1.0 + math.exp(exponent))

    def point_elasticity(self, price: float, spread_bps: float) -> float:
        # Numerical local elasticity; exact analytical derivative with respect to P
        # is computed via bond duration in evaluate_demand_at_price.
        raise NotImplementedError("Use DemandElasticityEngine for bond-coupled elasticity.")


def arc_elasticity(
    price_1: Decimal,
    qty_1: Decimal,
    price_2: Decimal,
    qty_2: Decimal,
) -> Decimal:
    """Compute midpoint arc elasticity (% change in Q / % change in P)."""
    if price_1 <= 0 or price_2 <= 0 or qty_1 <= 0 or qty_2 <= 0:
        raise ElasticityError("Prices and quantities must be positive for arc elasticity.")
    if price_1 == price_2:
        raise ElasticityError("price_1 and price_2 must differ to compute arc elasticity.")

    pct_q = (qty_2 - qty_1) / ((qty_1 + qty_2) / Decimal("2"))
    pct_p = (price_2 - price_1) / ((price_1 + price_2) / Decimal("2"))
    return pct_q / pct_p


class DemandElasticityEngine:
    """Couples deterministic bond valuation with configurable investor demand curves."""

    def __init__(self, bond: BondSpec, settlement_date: date, benchmark_yield: Decimal) -> None:
        if not isinstance(benchmark_yield, Decimal) or not benchmark_yield.is_finite():
            raise ElasticityError("benchmark_yield must be a finite Decimal.")
        self.bond = bond
        self.settlement_date = settlement_date
        self.benchmark_yield = benchmark_yield

    def evaluate_at_price(self, clean_price: Decimal, curve: DemandCurve) -> DemandMetrics:
        """Compute YTM, spread, quantity demanded, point elasticity, and proceeds at clean_price."""
        if clean_price <= Decimal("0"):
            raise ElasticityError(f"clean_price must be positive, got {clean_price}")

        ytm_sol = solve_ytm(
            self.bond,
            self.settlement_date,
            clean_price,
            is_clean_price=True,
        )
        spread_bps = (ytm_sol.ytm - self.benchmark_yield) * Decimal("10000")
        p_float = float(clean_price)
        s_float = float(spread_bps)
        qty = curve.quantity_at_price(p_float, s_float)

        # Central finite-difference elasticity with exact bond YTM coupling
        dp = clean_price * Decimal("0.0001")
        p_up = clean_price + dp
        p_dn = clean_price - dp
        y_up = solve_ytm(self.bond, self.settlement_date, p_up, is_clean_price=True).ytm
        y_dn = solve_ytm(self.bond, self.settlement_date, p_dn, is_clean_price=True).ytm
        q_up = curve.quantity_at_price(float(p_up), float((y_up - self.benchmark_yield) * Decimal("10000")))
        q_dn = curve.quantity_at_price(float(p_dn), float((y_dn - self.benchmark_yield) * Decimal("10000")))
        dq_dp = (q_up - q_dn) / (2.0 * float(dp))
        elasticity = dq_dp * (p_float / qty) if qty > 0 else 0.0

        qty_dec = Decimal(f"{qty:.10f}")
        return DemandMetrics(
            price=clean_price,
            ytm=ytm_sol.ytm,
            spread_bps=spread_bps,
            quantity_demanded=qty_dec,
            point_elasticity=Decimal(f"{elasticity:.10f}"),
            proceeds=clean_price * qty_dec,
        )

    def spread_sensitivity_grid(
        self,
        spreads_bps: list[Decimal],
        curve: DemandCurve,
    ) -> list[DemandMetrics]:
        """Evaluate clean price, demand, elasticity, and proceeds across a grid of yield spreads."""
        results: list[DemandMetrics] = []
        for spread in spreads_bps:
            ytm = self.benchmark_yield + (spread / Decimal("10000"))
            val = price_bond_decimal(self.bond, self.settlement_date, ytm)
            metrics = self.evaluate_at_price(val.clean_price, curve)
            results.append(metrics)
        return results

    def optimize_issuance(
        self,
        supply_quantity: Decimal,
        curve: DemandCurve,
        *,
        min_spread_bps: Decimal = Decimal("-100"),
        max_spread_bps: Decimal = Decimal("500"),
        grid_points: int = 121,
    ) -> IssuanceOptimizationResult:
        """Find market-clearing price (Q(P) = supply) and revenue-maximizing price."""
        if supply_quantity <= Decimal("0"):
            raise ElasticityError("supply_quantity must be positive.")
        if max_spread_bps <= min_spread_bps:
            raise ElasticityError("max_spread_bps must exceed min_spread_bps.")

        # Build clean price bounds from spread bounds (higher spread -> lower price)
        y_low = self.benchmark_yield + (min_spread_bps / Decimal("10000"))
        y_high = self.benchmark_yield + (max_spread_bps / Decimal("10000"))
        p_high = float(price_bond_decimal(self.bond, self.settlement_date, y_low).clean_price)
        p_low = float(price_bond_decimal(self.bond, self.settlement_date, y_high).clean_price)

        target_q = float(supply_quantity)

        def q_minus_supply(p: float) -> float:
            y = float(
                solve_ytm(
                    self.bond,
                    self.settlement_date,
                    Decimal(f"{p:.12f}"),
                    is_clean_price=True,
                ).ytm
            )
            spread = (y - float(self.benchmark_yield)) * 10000.0
            return curve.quantity_at_price(p, spread) - target_q

        f_low = q_minus_supply(p_low)
        f_high = q_minus_supply(p_high)
        if f_low * f_high > 0:
            raise SolverConvergenceError(
                f"Supply ({supply_quantity}) is outside demand range "
                f"[{curve.quantity_at_price(p_high, float(min_spread_bps)):.2f}, "
                f"{curve.quantity_at_price(p_low, float(max_spread_bps)):.2f}] within spread bounds."
            )

        # Bisection on strictly decreasing Q(P) to 1e-10 price precision
        lo, hi = p_low, p_high
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if hi - lo < 1e-10:
                break
            f_mid = q_minus_supply(mid)
            if f_mid == 0.0:
                lo = hi = mid
                break
            if (f_low > 0 and f_mid > 0) or (f_low < 0 and f_mid < 0):
                lo = mid
                f_low = f_mid
            else:
                hi = mid

        clearing_p = Decimal(f"{0.5 * (lo + hi):.12f}")
        clearing_metrics = self.evaluate_at_price(clearing_p, curve)

        # Optimal revenue price: evaluate spread grid then refine around best candidate
        step = (max_spread_bps - min_spread_bps) / Decimal(grid_points - 1)
        best_idx = -1
        best_p = clearing_p
        best_q = min(clearing_metrics.quantity_demanded, supply_quantity)
        best_rev = clearing_p * best_q

        grid_spreads: list[Decimal] = []
        for i in range(grid_points):
            spread = min_spread_bps + step * Decimal(i)
            grid_spreads.append(spread)
            ytm = self.benchmark_yield + (spread / Decimal("10000"))
            p_cand = price_bond_decimal(self.bond, self.settlement_date, ytm).clean_price
            q_cand = Decimal(f"{curve.quantity_at_price(float(p_cand), float(spread)):.10f}")
            filled = min(q_cand, supply_quantity)
            rev = p_cand * filled
            if rev > best_rev:
                best_rev = rev
                best_p = p_cand
                best_q = filled
                best_idx = i

        # Golden-section refinement on each side of the supply-cap kink
        s_clear = float(clearing_metrics.spread_bps)
        sub_intervals: list[tuple[float, float]] = []
        if best_idx != -1:
            s_lo = float(grid_spreads[max(0, best_idx - 1)])
            s_hi = float(grid_spreads[min(grid_points - 1, best_idx + 1)])
            if s_lo < s_clear < s_hi:
                sub_intervals.extend([(s_lo, s_clear), (s_clear, s_hi)])
            else:
                sub_intervals.append((s_lo, s_hi))
        else:
            sub_intervals.append((s_clear, min(float(max_spread_bps), s_clear + float(step))))
            sub_intervals.append((max(float(min_spread_bps), s_clear - float(step)), s_clear))

        def revenue_at_spread(s_bps: float) -> tuple[Decimal, Decimal, Decimal]:
            ytm_val = self.benchmark_yield + (Decimal(f"{s_bps:.12f}") / Decimal("10000"))
            p_val = price_bond_decimal(self.bond, self.settlement_date, ytm_val).clean_price
            q_val = Decimal(f"{curve.quantity_at_price(float(p_val), s_bps):.10f}")
            filled_val = min(q_val, supply_quantity)
            return p_val, filled_val, p_val * filled_val

        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for a_init, b_init in sub_intervals:
            if b_init <= a_init:
                continue
            a, b = a_init, b_init
            c = b - phi * (b - a)
            d = a + phi * (b - a)
            _, _, fc = revenue_at_spread(c)
            _, _, fd = revenue_at_spread(d)
            for _ in range(35):
                if abs(b - a) < 1e-8:
                    break
                if fc > fd:
                    b, d, fd = d, c, fc
                    c = b - phi * (b - a)
                    _, _, fc = revenue_at_spread(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + phi * (b - a)
                    _, _, fd = revenue_at_spread(d)

            p_ref, q_ref, rev_ref = revenue_at_spread(0.5 * (a + b))
            if rev_ref > best_rev:
                best_p, best_q, best_rev = p_ref, q_ref, rev_ref

        return IssuanceOptimizationResult(
            supply_quantity=supply_quantity,
            market_clearing_price=clearing_metrics.price,
            market_clearing_ytm=clearing_metrics.ytm,
            market_clearing_spread_bps=clearing_metrics.spread_bps,
            optimal_revenue_price=best_p,
            optimal_revenue_quantity=best_q,
            max_proceeds=best_rev,
        )
