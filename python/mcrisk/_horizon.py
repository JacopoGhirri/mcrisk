"""Square-root-of-time scaling: an approximation to multi-period risk."""

import dataclasses
import math
import numbers

import numpy as np

from mcrisk._estimators import Estimate
from mcrisk._validation import finite
from mcrisk._validation import horizon as _horizon


def sqrt_time(risk: float | Estimate, horizon: int) -> float | Estimate:
    """Scale a one-period risk figure to ``horizon`` periods by ``sqrt(horizon)``.

    This is the square-root-of-time rule, an approximation. It is exact only
    when the one-period losses are i.i.d. Gaussian with zero mean, as P&L
    summed over ``horizon`` periods with fixed positions. A non-zero mean
    scales with ``horizon``, not ``sqrt(horizon)``, and heavy tails (such as a
    ``StudentT`` model) thin out as periods add up, so the rule then misstates
    the multi-period VaR and ES. For those, simulate the multi-period loss with
    :func:`mcrisk.simulate_losses` and ``horizon=...``, or use
    :func:`mcrisk.exact_var` and :func:`mcrisk.exact_es` where they apply.

    Args:
        risk: A one-period VaR or ES, as a real number or an :class:`Estimate`.
        horizon: Number of periods, an integer in ``[1, 2**53]``.

    Returns:
        ``sqrt(horizon) * risk`` as a float, or for an :class:`Estimate`, a new
        one with ``value`` and ``ci`` scaled and the other fields unchanged.
        The scaled interval covers only the Monte Carlo error of the
        one-period estimate, not the error of the approximation.

    Raises:
        TypeError: ``risk`` is neither a real number nor an ``Estimate``, or
            ``horizon`` is not an integer.
        ValueError: ``risk`` is NaN or infinite, ``horizon`` is outside
            ``[1, 2**53]``, or the result overflows.
    """
    horizon = _horizon(horizon)
    factor = math.sqrt(horizon)
    if isinstance(risk, Estimate):
        value, (low, high) = factor * risk.value, risk.ci
        finite("the scaled estimate", value, factor * low, factor * high)
        return dataclasses.replace(risk, value=value, ci=(factor * low, factor * high))
    if isinstance(risk, (bool, np.bool_)) or not isinstance(risk, numbers.Real):
        raise TypeError(f"risk must be a real number or an Estimate, got {risk!r}")
    if not math.isfinite(risk):
        raise ValueError(f"risk must be finite, got {risk!r}")
    result = factor * float(risk)
    finite("the scaled risk", result)
    return result
