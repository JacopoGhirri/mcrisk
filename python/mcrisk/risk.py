"""Monte Carlo simulation and VaR / ES estimation, dispatched to a backend.

Every backend module exposes the same two functions:

- ``simulate_losses(weights, mu, chol, df, n, seed, threads) -> ndarray``
- ``tail_stats(losses, k_lo, k, k_hi) -> (q_lo, q, q_hi, excess_mean, excess_var)``

Validation and statistics live here, so backends only do the heavy lifting.
"""

import importlib
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np

from mcrisk.portfolio import Portfolio

Backend = Literal["rust", "numpy", "numba"]
_MODULES = {"rust": "mcrisk._core", "numpy": "mcrisk._numpy", "numba": "mcrisk._numba"}


def _backend(name: Backend):
    if name not in _MODULES:
        raise ValueError(f"unknown backend {name!r}; choose from {list(_MODULES)}")
    return importlib.import_module(_MODULES[name])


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
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    if threads is not None and threads < 1:
        raise ValueError("threads must be positive")
    p = portfolio
    return _backend(backend).simulate_losses(p.weights, p.mu, p.chol, p.df, n, seed, threads)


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
    """
    losses = np.ascontiguousarray(losses, dtype=np.float64)
    if losses.ndim != 1 or losses.size < 2:
        raise ValueError("losses must be a 1-D array with at least 2 values")
    if not (0 < alpha < 1 and 0 < level < 1):
        raise ValueError("alpha and level must be in (0, 1)")

    n = losses.size
    z = NormalDist().inv_cdf((1 + level) / 2)
    half_width = z * math.sqrt(n * alpha * (1 - alpha))
    k = math.ceil(n * alpha) - 1  # 0-based ranks
    k_lo = max(math.floor(n * alpha - half_width) - 1, 0)
    k_hi = min(math.ceil(n * alpha + half_width) - 1, n - 1)

    q_lo, q, q_hi, excess_mean, excess_var = _backend(backend).tail_stats(losses, k_lo, k, k_hi)
    es = q + excess_mean / (1 - alpha)
    es_half_width = z * math.sqrt(excess_var / n) / (1 - alpha)
    return RiskEstimate(
        alpha=alpha,
        level=level,
        var=q,
        var_ci=(q_lo, q_hi),
        es=es,
        es_ci=(es - es_half_width, es + es_half_width),
    )
