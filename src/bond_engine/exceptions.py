"""Domain and engine exceptions for the High-Precision Bond Pricing Engine."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondEngineError):
    """Raised when term-sheet or input parameters fail financial validation."""


class DayCountError(BondEngineError):
    """Raised when day-count calculation inputs are invalid or unsupported."""


class ScheduleError(BondEngineError):
    """Raised when a valid cash-flow schedule cannot be constructed."""


class SolverConvergenceError(BondEngineError):
    """Raised when a numerical solver (YTM or clearing price) fails to converge."""


class ElasticityError(BondEngineError):
    """Raised when demand elasticity inputs or economic constraints are invalid."""
