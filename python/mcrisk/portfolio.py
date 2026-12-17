"""Linear portfolio model and its closed-form VaR / ES."""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from mcrisk._validation import finite, probability, real, real_array

# Largest |sigma - sigma'| accepted, relative to the largest |sigma| entry.
SYMMETRY_TOLERANCE = 1e-8


@dataclass(frozen=True, eq=False)
class Portfolio:
    """Linear portfolio with multivariate Gaussian or Student-t asset returns.

    Asset returns are ``R = mu + sqrt(df / W) * A z`` with ``z ~ N(0, I)``,
    ``A A' = sigma`` and ``W ~ chi2(df)``; the Gaussian model drops the
    ``sqrt(df / W)`` factor. The portfolio loss is ``L = -weights . R``.

    Args:
        weights: Position in each asset, shape ``(d,)``.
        mu: Expected asset returns, shape ``(d,)``.
        sigma: Dispersion matrix, shape ``(d, d)``: the covariance for Gaussian
            returns, the shape matrix for Student-t (covariance ``df/(df-2) sigma``),
            as in ``scipy.stats.multivariate_t``. Stored symmetrized.
        df: Student-t degrees of freedom, finite and > 1 so ES exists;
            ``None`` for Gaussian returns.

    The arrays are stored as read-only float64 copies.

    Raises:
        TypeError: an array holds non-real values (complex, bool, strings), or
            ``df`` is not a real number.
        ValueError: an array has the wrong shape or a NaN or infinite entry;
            ``sigma`` is not symmetric positive definite; ``df`` is not finite
            and > 1; or the loss scale overflows.
    """

    weights: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    df: float | None = None
    chol: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        weights = real_array("weights", self.weights, 1)
        mu = real_array("mu", self.mu, 1)
        sigma = real_array("sigma", self.sigma, 2)
        d = mu.size
        if d == 0:
            raise ValueError("a portfolio needs at least one asset, got empty mu")
        if weights.shape != (d,) or sigma.shape != (d, d):
            raise ValueError(
                "expected weights (d,), mu (d,) and sigma (d, d), got "
                f"{weights.shape}, {mu.shape} and {sigma.shape}"
            )
        asymmetry = np.abs(sigma - sigma.T).max()
        if asymmetry > SYMMETRY_TOLERANCE * np.abs(sigma).max():
            raise ValueError(
                f"sigma must be symmetric, got max |sigma - sigma.T| = {asymmetry:.3g}"
            )
        sigma = (sigma + sigma.T) / 2  # the Cholesky factor reads only one triangle

        df = self.df
        if df is not None:
            df = real("df", df)
            if math.isinf(df):
                raise ValueError("df must be finite; use df=None for Gaussian returns")
            if not df > 1:
                raise ValueError(f"df must be > 1 for Expected Shortfall to exist, got {df!r}")

        try:
            chol = np.linalg.cholesky(sigma)
        except np.linalg.LinAlgError:
            raise ValueError("sigma must be positive definite") from None
        with np.errstate(over="ignore", invalid="ignore"):
            finite("the loss scale", -weights @ mu, weights @ sigma @ weights)

        for array in (sigma, chol):
            array.flags.writeable = False
        values = {"weights": weights, "mu": mu, "sigma": sigma, "df": df, "chol": chol}
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def exact_var_es(self, alpha: float) -> tuple[float, float]:
        """Closed-form (VaR, ES) of the loss at confidence level ``alpha`` in (0, 1).

        The loss is ``m + s X`` with ``m = -weights . mu``, ``s = sqrt(w' sigma w)``
        and ``X`` standard normal or standard Student-t with ``df`` degrees of freedom.
        """
        alpha = probability("alpha", alpha)
        m = -self.weights @ self.mu
        s = np.sqrt(self.weights @ self.sigma @ self.weights)
        if self.df is None:
            q = stats.norm.ppf(alpha)
            tail_mean = stats.norm.pdf(q) / (1 - alpha)
        else:
            q = stats.t.ppf(alpha, self.df)
            tail_mean = stats.t.pdf(q, self.df) * (self.df + q**2) / ((self.df - 1) * (1 - alpha))
        return float(m + s * q), float(m + s * tail_mean)
