"""High-Precision Bond Pricing Engine public API."""

from bond_engine.batch_numpy import (
    BatchBondInputs,
    BatchValuationResult,
    price_batch_kernel_numpy,
    price_bonds_batch,
    price_cashflow_matrix_numpy,
)
from bond_engine.calendar import HolidayCalendar
from bond_engine.day_count import DayCountStrategy, get_day_count_strategy
from bond_engine.elasticity import (
    ConstantElasticityDemand,
    DemandCurve,
    DemandElasticityEngine,
    DemandMetrics,
    IssuanceOptimizationResult,
    LogisticSpreadDemand,
    arc_elasticity,
)
from bond_engine.exceptions import (
    BondEngineError,
    DayCountError,
    ElasticityError,
    ScheduleError,
    SolverConvergenceError,
    ValidationError,
)
from bond_engine.models import (
    BondSpec,
    BusinessDayConvention,
    CashFlow,
    DayCountConvention,
    StubType,
    ValuationResult,
)
from bond_engine.pricing_decimal import (
    calculate_accrued_interest,
    discount_factor,
    price_bond_decimal,
)
from bond_engine.schedule import generate_cash_flows
from bond_engine.ytm_solver import YTMSolution, solve_ytm

__all__ = [
    "BatchBondInputs",
    "BatchValuationResult",
    "BondEngineError",
    "BondSpec",
    "BusinessDayConvention",
    "CashFlow",
    "ConstantElasticityDemand",
    "DayCountConvention",
    "DayCountError",
    "DayCountStrategy",
    "DemandCurve",
    "DemandElasticityEngine",
    "DemandMetrics",
    "ElasticityError",
    "HolidayCalendar",
    "IssuanceOptimizationResult",
    "LogisticSpreadDemand",
    "ScheduleError",
    "SolverConvergenceError",
    "StubType",
    "ValidationError",
    "ValuationResult",
    "YTMSolution",
    "arc_elasticity",
    "calculate_accrued_interest",
    "discount_factor",
    "generate_cash_flows",
    "get_day_count_strategy",
    "price_batch_kernel_numpy",
    "price_bond_decimal",
    "price_bonds_batch",
    "price_cashflow_matrix_numpy",
    "solve_ytm",
]
