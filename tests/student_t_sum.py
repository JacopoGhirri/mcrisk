"""Exact distribution of a sum of i.i.d. Student-t variables, for tests only.

``S = X_1 + ... + X_h`` with ``X_i`` i.i.d. standard Student-t with ``df``
degrees of freedom. ``S`` is not Student-t for ``h > 1`` (see
``docs/documentation_notes/multiday.md``), and mcrisk computes multi-period
Student-t risk by Monte Carlo only. This module is the independent reference
those Monte Carlo estimates are tested against.

It inverts the characteristic function of ``S``, ``phi(t)^h``, where

    phi(t) = (sqrt(df) |t|)^(df/2) K_{df/2}(sqrt(df) |t|) / (Gamma(df/2) 2^(df/2 - 1))

is the characteristic function of ``t_df`` (``K`` the modified Bessel function
of the second kind). With ``S`` symmetric and ``phi`` real:

    F(x)       = 1/2 + (1/pi) int_0^inf sin(t x) phi(t)^h / t dt       (Gil-Pelaez)
    E|S - q|   = (2/pi) int_0^inf (1 - cos(t q) phi(t)^h) / t^2 dt
    E(S - q)^+ = (E|S - q| - q) / 2                                    (E S = 0, df > 1)

VaR is the root of ``F(x) = alpha`` and ES is ``q + E(S - q)^+ / (1 - alpha)``.
``phi(t)^h`` decays like ``exp(-h sqrt(df) t)``, so the integrals are cut at
``T`` where it is below ``e^-40`` (the tail of the second contributes ``1/T``)
and computed by composite Gauss-Legendre quadrature.
"""

import math

import numpy as np
from scipy import optimize, special


def log_cf(t: np.ndarray, df: float) -> np.ndarray:
    """``log phi(t)`` of the standard Student-t, for ``t > 0``."""
    x = math.sqrt(df) * np.asarray(t, dtype=float)
    nu = df / 2
    return (
        nu * np.log(x)
        + np.log(special.kve(nu, x))
        - x
        - special.gammaln(nu)
        - (nu - 1) * math.log(2)
    )


class StudentTSum:
    """Distribution of the sum of ``h`` i.i.d. standard Student-t variables."""

    def __init__(self, df: float, h: int, *, panels: int = 400, order: int = 24):
        if not df > 1:
            raise ValueError("the mean must exist: df > 1")
        self.df, self.h = df, h
        cutoff = 1.0
        while h * log_cf(cutoff, df) > -40:
            cutoff *= 2
        nodes, weights = np.polynomial.legendre.leggauss(order)
        edges = np.linspace(0.0, cutoff, panels + 1)
        half = np.diff(edges)[:, None] / 2
        self._t = ((edges[:-1, None] + edges[1:, None]) / 2 + half * nodes).ravel()
        self._w = (half * weights).ravel()
        self._log_cf_h = h * log_cf(self._t, df)
        self._cf_h = np.exp(self._log_cf_h)
        self._cutoff = cutoff

    def cdf(self, x: float) -> float:
        integrand = x * np.sinc(self._t * x / np.pi) * self._cf_h  # sin(t x) / t, smooth at 0
        return 0.5 + float(self._w @ integrand) / np.pi

    def ppf(self, alpha: float) -> float:
        if not 0.5 <= alpha < 1:
            raise ValueError("only upper quantiles are needed here")
        high = 1.0
        while self.cdf(high) < alpha:
            high *= 2
        return optimize.brentq(lambda x: self.cdf(x) - alpha, 0.0, high, xtol=1e-13, rtol=1e-13)

    def abs_mean(self, q: float) -> float:
        """``E|S - q|``."""
        t = self._t
        # 1 - cos(tq) phi^h, written to avoid cancellation for small t.
        numerator = 2 * np.sin(t * q / 2) ** 2 - np.cos(t * q) * np.expm1(self._log_cf_h)
        return 2 / np.pi * (float(self._w @ (numerator / t**2)) + 1 / self._cutoff)

    def es(self, alpha: float) -> float:
        q = self.ppf(alpha)
        return q + (self.abs_mean(q) - q) / 2 / (1 - alpha)
