"""Closed-form VaR and ES, where one exists."""

import math

from scipy import stats

from mcrisk._dispatch import EllipticalLinear, check_pair, elliptical_linear
from mcrisk._validation import finite, probability
from mcrisk._validation import horizon as _horizon
from mcrisk.models import Model
from mcrisk.portfolios import Portfolio


def _loss(model, portfolio, alpha, horizon, caller: str) -> tuple[EllipticalLinear, float, int]:
    """Validated ``(p, alpha, horizon)`` for a closed form over ``horizon`` periods."""
    check_pair(model, portfolio)
    horizon = _horizon(horizon)
    alpha = probability("alpha", alpha)
    p = elliptical_linear(model, portfolio, caller)
    if p.df is not None and horizon > 1:
        raise NotImplementedError(
            f"{caller} does not support horizon > 1 for a StudentT model; "
            f"estimate it with simulate_losses(..., horizon={horizon})"
        )
    finite("the loss scale", horizon * p.m, math.sqrt(horizon) * p.s)
    return p, alpha, horizon


def exact_var(model: Model, portfolio: Portfolio, alpha: float, *, horizon: int = 1) -> float:
    """Closed-form Value-at-Risk of ``portfolio`` under ``model`` at level ``alpha``.

    A closed form exists only for some pairs of model and portfolio; for the
    others use :func:`mcrisk.simulate_losses` and :func:`mcrisk.var`. Today the
    supported pairs are a ``Normal`` or ``StudentT`` model with a ``Linear``
    portfolio. The loss is then ``m + s X`` with ``m = -weights . loc``,
    ``s = sqrt(weights' matrix weights)`` and ``X`` standard normal or Student-t,
    so VaR is ``m + s q`` with ``q`` the ``alpha`` quantile of ``X``.

    With ``horizon=h > 1`` the loss is summed over ``h`` independent periods,
    as in :func:`mcrisk.simulate_losses`. For a ``Normal`` model it is then
    Gaussian with ``m`` replaced by ``h m`` and ``s`` by ``sqrt(h) s``. For a
    ``StudentT`` model the sum is not Student-t, and ``NotImplementedError``
    is raised: use :func:`mcrisk.simulate_losses` with ``horizon=h``.

    Raises:
        TypeError: ``model`` or ``portfolio`` is not an mcrisk model or
            portfolio, ``alpha`` is not a real number, or ``horizon`` is not an
            integer.
        ValueError: the dimensions differ, ``alpha`` is outside (0, 1),
            ``horizon`` is outside ``[1, 2**53]``, or the loss scale overflows.
        NotImplementedError: no closed form is implemented for this pair and
            horizon.
    """
    p, alpha, h = _loss(model, portfolio, alpha, horizon, "exact_var")
    q = stats.norm.ppf(alpha) if p.df is None else stats.t.ppf(alpha, p.df)
    return float(h * p.m + math.sqrt(h) * p.s * q)


def exact_es(model: Model, portfolio: Portfolio, alpha: float, *, horizon: int = 1) -> float:
    """Closed-form Expected Shortfall of ``portfolio`` under ``model`` at level ``alpha``.

    Supported for the same pairs and horizons as :func:`exact_var`. With ``q``
    the ``alpha`` quantile of ``X``, ES is ``m + s phi(q) / (1 - alpha)`` for
    Gaussian returns and ``m + s f(q) (df + q^2) / ((df - 1)(1 - alpha))`` for
    Student-t, with ``phi`` and ``f`` the densities.

    Raises:
        TypeError, ValueError, NotImplementedError: as for :func:`exact_var`.
    """
    p, alpha, h = _loss(model, portfolio, alpha, horizon, "exact_es")
    if p.df is None:
        q = stats.norm.ppf(alpha)
        tail_mean = stats.norm.pdf(q) / (1 - alpha)
    else:
        q = stats.t.ppf(alpha, p.df)
        tail_mean = stats.t.pdf(q, p.df) * (p.df + q**2) / ((p.df - 1) * (1 - alpha))
    return float(h * p.m + math.sqrt(h) * p.s * tail_mean)
