"""Closed-form VaR and ES, where one exists."""

from scipy import stats

from mcrisk._dispatch import elliptical_linear
from mcrisk._validation import probability
from mcrisk.models import Model
from mcrisk.portfolios import Portfolio


def exact_var(model: Model, portfolio: Portfolio, alpha: float) -> float:
    """Closed-form Value-at-Risk of ``portfolio`` under ``model`` at level ``alpha``.

    A closed form exists only for some pairs of model and portfolio; for the
    others use :func:`mcrisk.simulate_losses` and :func:`mcrisk.var`. Today the
    supported pairs are a ``Normal`` or ``StudentT`` model with a ``Linear``
    portfolio. The loss is then ``m + s X`` with ``m = -weights . loc``,
    ``s = sqrt(weights' matrix weights)`` and ``X`` standard normal or Student-t,
    so VaR is ``m + s q`` with ``q`` the ``alpha`` quantile of ``X``.

    Raises:
        TypeError: ``model`` or ``portfolio`` is not an mcrisk model or
            portfolio, or ``alpha`` is not a real number.
        ValueError: the dimensions differ, ``alpha`` is outside (0, 1), or the
            loss scale overflows.
        NotImplementedError: no closed form is known for this pair.
    """
    p = elliptical_linear(model, portfolio, "exact_var")
    alpha = probability("alpha", alpha)
    q = stats.norm.ppf(alpha) if p.df is None else stats.t.ppf(alpha, p.df)
    return float(p.m + p.s * q)


def exact_es(model: Model, portfolio: Portfolio, alpha: float) -> float:
    """Closed-form Expected Shortfall of ``portfolio`` under ``model`` at level ``alpha``.

    Supported for the same pairs as :func:`exact_var`. With ``q`` the ``alpha``
    quantile of ``X``, ES is ``m + s phi(q) / (1 - alpha)`` for Gaussian
    returns and ``m + s f(q) (df + q^2) / ((df - 1)(1 - alpha))`` for Student-t,
    with ``phi`` and ``f`` the densities.

    Raises:
        TypeError, ValueError, NotImplementedError: as for :func:`exact_var`.
    """
    p = elliptical_linear(model, portfolio, "exact_es")
    alpha = probability("alpha", alpha)
    if p.df is None:
        q = stats.norm.ppf(alpha)
        tail_mean = stats.norm.pdf(q) / (1 - alpha)
    else:
        q = stats.t.ppf(alpha, p.df)
        tail_mean = stats.t.pdf(q, p.df) * (p.df + q**2) / ((p.df - 1) * (1 - alpha))
    return float(p.m + p.s * tail_mean)
