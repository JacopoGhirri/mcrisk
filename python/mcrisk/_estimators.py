"""VaR and ES estimates from a sample of losses, with confidence intervals.

The statistics live here; the heavy lifting (selection and the excess moments)
is done by a ``tail_stats(losses, k_lo, k, k_hi)`` function, the Rust core's
by default, returning ``(q_lo, q, q_hi, excess_mean, excess_var)``.
"""

import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from mcrisk import _core
from mcrisk._validation import finite, probability, real_array

# Expected number of losses beyond the VaR below which a warning is issued.
_MIN_TAIL = 100


@dataclass(frozen=True)
class Estimate:
    """A risk measure estimated from a sample of losses.

    Attributes:
        value: The point estimate.
        ci: ``(low, high)`` confidence interval at level ``ci_level``.
        alpha: Level of the risk measure, e.g. 0.99 for 99% VaR.
        ci_level: Confidence level of ``ci``.
        n: Number of losses the estimate is based on.

    ``float(estimate)`` gives ``value``.
    """

    value: float
    ci: tuple[float, float]
    alpha: float
    ci_level: float
    n: int

    def __float__(self) -> float:
        return self.value


def _snap(x: float) -> float:
    """``x``, or the nearest integer if ``x`` is within float error of it.

    ``n * alpha`` can land just above the integer it stands for
    (``10000 * 0.56 == 5600.000000000001``); a plain ceil is then one too high.
    """
    nearest = round(x)
    return nearest if abs(x - nearest) <= 4 * math.ulp(x) else x


@dataclass(frozen=True)
class _Tail:
    """Tail statistics of a loss sample, from which VaR and ES estimates are built."""

    n: int
    alpha: float
    ci_level: float
    z: float
    q_lo: float
    q: float
    q_hi: float
    excess_mean: float
    excess_var: float

    def var(self) -> Estimate:
        return Estimate(self.q, (self.q_lo, self.q_hi), self.alpha, self.ci_level, self.n)

    def es(self) -> Estimate:
        es = self.q + self.excess_mean / (1 - self.alpha)
        half_width = self.z * math.sqrt(self.excess_var / self.n) / (1 - self.alpha)
        finite("the ES estimate", es - half_width, es + half_width)
        ci = (es - half_width, es + half_width)
        return Estimate(es, ci, self.alpha, self.ci_level, self.n)


def _tail(losses, alpha, ci_level, *, tail_stats=_core.tail_stats, stacklevel=3) -> _Tail:
    """Validate the arguments and compute the tail statistics of ``losses``."""
    losses = real_array("losses", losses, 1, copy=False)
    alpha = probability("alpha", alpha)
    ci_level = probability("ci_level", ci_level)
    n = losses.size
    if n < 2:
        raise ValueError(f"losses must have at least 2 values, got {n}")
    expected_below = _snap(n * alpha)
    k = math.ceil(expected_below) - 1  # 0-based ranks
    # Not n * (1 - alpha), which rounds to 99.99999999999997 for n = 1000, alpha = 0.9.
    expected_tail = n - expected_below
    if k == n - 1:
        raise ValueError(
            f"no loss lies beyond the VaR: n * (1 - alpha) = {expected_tail:.3g} must be "
            "at least 1; use more losses or a lower alpha"
        )
    if expected_tail < _MIN_TAIL:
        warnings.warn(
            f"n * (1 - alpha) = {expected_tail:.3g} losses expected beyond the VaR; "
            f"the confidence intervals are unreliable below {_MIN_TAIL}",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    # VaR interval: the number of losses below the true VaR is Binomial(n, alpha).
    z = NormalDist().inv_cdf((1 + ci_level) / 2)
    half_width = z * math.sqrt(n * alpha * (1 - alpha))
    k_lo = max(math.floor(n * alpha - half_width) - 1, 0)
    k_hi = min(math.ceil(n * alpha + half_width) - 1, n - 1)
    stats = tail_stats(losses, k_lo, k, k_hi)
    return _Tail(n, alpha, ci_level, z, *(float(x) for x in stats))


def var(losses: np.ndarray, alpha: float, *, ci_level: float = 0.95) -> Estimate:
    """Estimate the Value-at-Risk of ``losses`` at level ``alpha``.

    VaR is the empirical quantile ``L_(ceil(n alpha))``. Its interval is the
    distribution-free order-statistic interval: the number of losses below the
    true VaR is Binomial(n, alpha), here in its normal approximation. Runs in
    O(n), by selection rather than a full sort.

    Args:
        losses: 1-D array of at least 2 losses (positive values are losses).
        alpha: Level in (0, 1), e.g. 0.99.
        ci_level: Confidence level of the interval, in (0, 1).

    The interval is asymptotic: keep ``n * (1 - alpha)`` in the hundreds or
    more. Below 100 a ``RuntimeWarning`` is issued.

    Raises:
        TypeError: ``losses`` holds non-real values, or ``alpha`` or ``ci_level``
            is not a real number.
        ValueError: ``losses`` is not 1-D, has fewer than 2 values or a NaN or
            infinite value; ``alpha`` or ``ci_level`` is outside (0, 1); or no
            loss lies beyond the VaR (``n * (1 - alpha) < 1``).
    """
    return _tail(losses, alpha, ci_level).var()


def es(losses: np.ndarray, alpha: float, *, ci_level: float = 0.95) -> Estimate:
    """Estimate the Expected Shortfall of ``losses`` at level ``alpha``.

    ES is ``VaR + mean(max(L - VaR, 0)) / (1 - alpha)`` (Rockafellar-Uryasev).
    Its interval is a CLT interval on that mean: the error in VaR has no
    first-order effect on ES. Requires a finite tail variance (Student-t:
    df > 2). Runs in O(n).

    Arguments, warnings and errors are as for :func:`var`; in addition a
    ``ValueError`` is raised if the estimate overflows.
    """
    return _tail(losses, alpha, ci_level).es()


def var_es(
    losses: np.ndarray, alpha: float, *, ci_level: float = 0.95
) -> tuple[Estimate, Estimate]:
    """Estimate VaR and ES of ``losses`` at the same level ``alpha``, in one pass.

    Returns ``(var(losses, alpha), es(losses, alpha))``, computed with a single
    selection pass. Arguments, warnings and errors are as for :func:`es`.
    """
    tail = _tail(losses, alpha, ci_level)
    return tail.var(), tail.es()
