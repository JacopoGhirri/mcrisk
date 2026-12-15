"""Linear portfolio model and its closed-form VaR / ES."""

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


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
            as in ``scipy.stats.multivariate_t``.
        df: Student-t degrees of freedom (must be > 1 so ES exists);
            ``None`` for Gaussian returns.
    """

    weights: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    df: float | None = None
    chol: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        weights = np.ascontiguousarray(self.weights, dtype=np.float64)
        mu = np.ascontiguousarray(self.mu, dtype=np.float64)
        sigma = np.ascontiguousarray(self.sigma, dtype=np.float64)
        d = mu.size
        if weights.shape != (d,) or mu.shape != (d,) or sigma.shape != (d, d):
            raise ValueError("expected weights (d,), mu (d,) and sigma (d, d)")
        if not np.allclose(sigma, sigma.T):
            raise ValueError("sigma must be symmetric")
        if self.df is not None and not self.df > 1:
            raise ValueError("df must be > 1 for Expected Shortfall to exist")
        try:
            chol = np.linalg.cholesky(sigma)
        except np.linalg.LinAlgError:
            raise ValueError("sigma must be positive definite") from None
        for name, value in [("weights", weights), ("mu", mu), ("sigma", sigma), ("chol", chol)]:
            object.__setattr__(self, name, value)

    def exact_var_es(self, alpha: float) -> tuple[float, float]:
        """Closed-form (VaR, ES) of the loss at confidence level ``alpha``.

        The loss is ``m + s X`` with ``m = -weights . mu``, ``s = sqrt(w' sigma w)``
        and ``X`` standard normal or standard Student-t with ``df`` degrees of freedom.
        """
        m = -self.weights @ self.mu
        s = np.sqrt(self.weights @ self.sigma @ self.weights)
        if self.df is None:
            q = stats.norm.ppf(alpha)
            tail_mean = stats.norm.pdf(q) / (1 - alpha)
        else:
            q = stats.t.ppf(alpha, self.df)
            tail_mean = stats.t.pdf(q, self.df) * (self.df + q**2) / ((self.df - 1) * (1 - alpha))
        return float(m + s * q), float(m + s * tail_mean)
