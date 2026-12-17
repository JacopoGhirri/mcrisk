"""Monte Carlo simulation and VaR / ES estimation, dispatched to a backend.

Every backend module exposes the same two functions:

- ``simulate_losses(weights, mu, chol, df, n, seed, threads) -> ndarray``
- ``tail_stats(losses, k_lo, k, k_hi) -> (q_lo, q, q_hi, excess_mean, excess_var)``

Validation and statistics live here, so backends only do the heavy lifting.
"""

import importlib
import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np

from mcrisk._validation import finite, integer, probability, real_array
from mcrisk.portfolio import Portfolio

Backend = Literal["rust", "numpy", "numba"]
_MODULES = {"rust": "mcrisk._core", "numpy": "mcrisk._numpy", "numba": "mcrisk._numba"}

# Expected number of losses beyond the VaR below which var_es warns.
MIN_TAIL = 100


def _ceil(x: float) -> int:
    """``ceil(x)``, reading ``x`` within float error of an integer as that integer.

    ``n * alpha`` can land just above the integer it stands for
    (``10000 * 0.56 == 5600.000000000001``); a plain ceil is then one too high.
    """
    nearest = round(x)
    return nearest if abs(x - nearest) <= 4 * math.ulp(x) else math.ceil(x)


def _backend(name: Backend):
    if not isinstance(name, str) or name not in _MODULES:
        raise ValueError(f"unknown backend {name!r}; choose from {list(_MODULES)}")
    try:
        return importlib.import_module(_MODULES[name])
    except ModuleNotFoundError as e:
        if e.name == "numba":
            raise ImportError("the 'numba' backend needs numba: pip install 'mcrisk[numba]'") from e
        raise


@dataclass(frozen=True)
class RiskEstimate:
    """Monte Carlo VaR and ES at level ``alpha``, with ``level`` confidence intervals."""

    alpha: float
    level: float
    var: float
    var_ci: tuple[float, float]
    es: float
    es_ci: tuple[float, float]


def simulate_losses(
    portfolio: Portfolio,
    n: int,
    *,
    seed: int = 0,
    threads: int | None = None,
    backend: Backend = "rust",
) -> np.ndarray:
    """Simulate ``n`` portfolio losses.

    ``threads=None`` uses all cores. The Rust and Numba backends give identical
    results for a given seed whatever the thread count; Numba caps ``threads``
    at its maximum (one per core by default). NumPy ignores ``threads``.

    Raises:
        TypeError: ``portfolio`` is not a ``Portfolio``, or ``n``, ``seed`` or
            ``threads`` is not an integer.
        ValueError: ``n < 2``, ``seed`` outside ``[0, 2**32)``, ``threads < 1``,
            or an unknown backend.
        ImportError: the ``"numba"`` backend without numba installed.
    """
    if not isinstance(portfolio, Portfolio):
        raise TypeError(f"portfolio must be a Portfolio, got {type(portfolio).__name__}")
    n = integer("n", n, low=2)
    seed = integer("seed", seed, low=0, high=2**32 - 1)
    if threads is not None:
        threads = integer("threads", threads, low=1)
    module = _backend(backend)
    p = portfolio
    return module.simulate_losses(p.weights, p.mu, p.chol, p.df, n, seed, threads)


def var_es(
    losses: np.ndarray,
    alpha: float = 0.99,
    level: float = 0.95,
    *,
    backend: Backend = "rust",
) -> RiskEstimate:
    """Estimate VaR and ES of ``losses`` at ``alpha``, with ``level`` confidence intervals.

    - VaR is the empirical quantile ``L_(ceil(n alpha))``. Its interval is the
      distribution-free order-statistic interval: the number of losses below the
      true VaR is Binomial(n, alpha), here in its normal approximation.
    - ES is ``VaR + mean(max(L - VaR, 0)) / (1 - alpha)`` (Rockafellar-Uryasev).
      Its interval is a CLT interval on that mean: the error in VaR has no
      first-order effect on ES. Requires a finite tail variance (Student-t: df > 2).

    Both intervals are asymptotic: keep ``n * (1 - alpha)`` in the hundreds or more.
    Below 100 a ``RuntimeWarning`` is issued.

    Raises:
        TypeError: ``losses`` holds non-real values, or ``alpha`` or ``level`` is
            not a real number.
        ValueError: ``losses`` is not 1-D, has fewer than 2 values or a NaN or
            infinite value; ``alpha`` or ``level`` is outside (0, 1); no loss lies
            beyond the VaR (``n * (1 - alpha) < 1``); or the estimate overflows.
    """
    module = _backend(backend)
    losses = real_array("losses", losses, 1, copy=False)
    alpha = probability("alpha", alpha)
    level = probability("level", level)
    n = losses.size
    if n < 2:
        raise ValueError(f"losses must have at least 2 values, got {n}")
    k = _ceil(n * alpha) - 1  # 0-based ranks
    expected_tail = n * (1 - alpha)
    if k == n - 1:
        raise ValueError(
            f"no loss lies beyond the VaR: n * (1 - alpha) = {expected_tail:.3g} must be "
            "at least 1; use more losses or a lower alpha"
        )
    if expected_tail < MIN_TAIL:
        warnings.warn(
            f"n * (1 - alpha) = {expected_tail:.3g} losses expected beyond the VaR; "
            f"the confidence intervals are unreliable below {MIN_TAIL}",
            RuntimeWarning,
            stacklevel=2,
        )
    z = NormalDist().inv_cdf((1 + level) / 2)
    half_width = z * math.sqrt(n * alpha * (1 - alpha))
    k_lo = max(math.floor(n * alpha - half_width) - 1, 0)
    k_hi = min(math.ceil(n * alpha + half_width) - 1, n - 1)

    q_lo, q, q_hi, excess_mean, excess_var = module.tail_stats(losses, k_lo, k, k_hi)
    es = q + excess_mean / (1 - alpha)
    es_half_width = z * math.sqrt(excess_var / n) / (1 - alpha)
    finite("the ES estimate", es - es_half_width, es + es_half_width)
    return RiskEstimate(
        alpha=alpha,
        level=level,
        var=q,
        var_ci=(q_lo, q_hi),
        es=es,
        es_ci=(es - es_half_width, es + es_half_width),
    )
