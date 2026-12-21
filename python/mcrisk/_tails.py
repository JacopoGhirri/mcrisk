"""Tail behaviour of simulated losses: when the Expected Shortfall estimate cannot be trusted.

Under a ``StudentT`` model with ``df = nu`` the returns have tail index ``nu``
(``P(|R| > x) ~ x**-nu``), and so does any sum of independent periods. The loss
tail index ``kappa`` follows from how fast the loss grows with ``R``:

- linear growth (a ``Linear`` book, options on ``"simple"`` or ``"absolute"``
  returns, intrinsic payoffs): ``kappa = nu``;
- quadratic growth (a ``Quadratic`` book with a negative eigenvalue of ``gamma``):
  ``kappa = nu / 2``;
- exponential growth (a short call on ``"log"`` returns, where the spot is
  ``exp(R)``): ``kappa = 0``, an infinite mean for every ``nu``;
- loss bounded above: no heavy tail, ``kappa = inf``.

The mean of the tail (ES) is finite iff ``kappa > 1``, and its sampling error
is finite iff ``kappa > 2``. VaR is a quantile and is fine for any ``kappa``.
"""

import math
import warnings

import numpy as np

from mcrisk.models import StudentT
from mcrisk.portfolios import BlackScholes, Linear, Payoffs, Quadratic

__all__ = ["TailRiskWarning", "loss_tail_index", "warn_if_heavy_tailed"]

_TOL = 1e-12


class TailRiskWarning(UserWarning):
    """The simulated losses have a tail too heavy for a reliable Expected Shortfall."""


def _net_short(portfolio, mask, exposure) -> bool:
    """Whether the ``exposure`` of the positions selected by ``mask`` is net short on
    some risk factor, beyond rounding of the sum."""
    net = np.zeros(portfolio.dim)
    gross = np.zeros(portfolio.dim)
    np.add.at(net, portfolio.factor[mask], exposure[mask])
    np.add.at(gross, portfolio.factor[mask], np.abs(exposure[mask]))
    return bool(np.any(net < -_TOL * gross))


def _loss_growth(portfolio) -> str | None:
    """``"bounded"``, ``"linear"``, ``"quadratic"`` or ``"exponential"``, or ``None`` if unknown."""
    if isinstance(portfolio, Linear):
        return "linear" if np.any(portfolio.weights != 0) else "bounded"
    if isinstance(portfolio, Quadratic):
        values, vectors = np.linalg.eigh(portfolio.gamma)
        scale = max(np.abs(values).max(), _TOL)
        if values.min() < -_TOL * scale:  # P&L falls like -|R|^2 along that eigenvector
            return "quadratic"
        null = vectors[:, np.abs(values) <= _TOL * scale]
        if np.linalg.norm(null.T @ portfolio.delta) > _TOL * max(
            np.abs(portfolio.delta).max(), 1.0
        ):
            return "linear"
        return "bounded"
    if isinstance(portfolio, (BlackScholes, Payoffs)):
        calls = np.array([k == "call" for k in portfolio.kind])
        q = portfolio.quantity
        if isinstance(portfolio, BlackScholes):
            # A call is worth ~ S for large S and a put is bounded: only net short
            # calls lose without limit. S grows like spot * exp(R) or spot * (1 + R),
            # so calls on one factor net by quantity * spot; with absolute returns
            # S = spot + R moves alike for every spot, so they net by quantity.
            exposure = q if portfolio.returns == "absolute" else q * portfolio.spot
            if _net_short(portfolio, calls, exposure):
                return "exponential" if portfolio.returns == "log" else "linear"
            return "bounded"
        short = _net_short(portfolio, calls, q) or _net_short(portfolio, ~calls, q)
        return "linear" if short else "bounded"
    return None  # Custom: nothing is known about the payoff


def loss_tail_index(model, portfolio) -> float | None:
    """Tail index ``kappa`` of the loss; ``inf`` if every moment of the loss is finite.

    That is the case for a ``Normal`` model (even with an exponential payoff,
    ``exp`` of a Gaussian has all moments), for ``Historical`` and ``Bootstrap``
    models (their losses take finitely many values) and for a loss bounded above.
    ``None`` if the payoff is unknown (``Custom``).
    """
    if not isinstance(model, StudentT):
        return math.inf
    growth = _loss_growth(portfolio)
    if growth is None:
        return None
    return {
        "bounded": math.inf,
        "linear": model.df,
        "quadratic": model.df / 2,
        "exponential": 0.0,
    }[growth]


def warn_if_heavy_tailed(model, portfolio, stacklevel: int = 3) -> None:
    """Warn that ES is unreliable if the loss tail index is at most 2."""
    kappa = loss_tail_index(model, portfolio)
    if kappa is None or kappa > 2:
        return
    name = type(portfolio).__name__
    if kappa <= 1:
        what = (
            "has an infinite mean beyond the VaR, so Expected Shortfall is infinite "
            "and its estimates do not converge"
        )
    else:
        what = (
            f"has a tail index of {kappa:g} (infinite variance beyond the VaR), so the "
            "Expected Shortfall estimate converges slowly and its confidence interval "
            "is unreliable"
        )
    warnings.warn(
        f"the loss of this {name} portfolio under a StudentT(df={model.df:g}) model {what}; "
        "VaR is not affected",
        TailRiskWarning,
        stacklevel=stacklevel,
    )
