"""Fast Monte Carlo Value-at-Risk and Expected Shortfall, powered by Rust."""

from importlib.metadata import version

from mcrisk.portfolio import Portfolio
from mcrisk.risk import RiskEstimate, simulate_losses, var_es

__version__ = version("mcrisk")
__all__ = ["Portfolio", "RiskEstimate", "__version__", "simulate_losses", "var_es"]
