"""Fast Monte Carlo Value-at-Risk and Expected Shortfall, powered by Rust.

The public API is the names in ``mcrisk.__all__`` and in the ``__all__`` of the
public submodules ``mcrisk.models`` and ``mcrisk.portfolios``. Modules and names
starting with an underscore are private and may change in any release.
"""

from importlib.metadata import version

from mcrisk import models, portfolios
from mcrisk._estimators import Estimate, es, var, var_es
from mcrisk._exact import exact_es, exact_var
from mcrisk._horizon import sqrt_time
from mcrisk._simulation import simulate_losses
from mcrisk._tails import TailRiskWarning

__version__ = version("mcrisk")
__all__ = [
    "Estimate",
    "TailRiskWarning",
    "__version__",
    "es",
    "exact_es",
    "exact_var",
    "models",
    "portfolios",
    "simulate_losses",
    "sqrt_time",
    "var",
    "var_es",
]
