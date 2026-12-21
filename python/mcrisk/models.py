"""Models of risk-factor returns.

A model describes the joint distribution of ``d`` risk-factor returns ``R``
over one period; a portfolio (:mod:`mcrisk.portfolios`) turns ``R`` into a loss.
``Normal`` and ``StudentT`` are parametric, with the parameter names of
``scipy.stats.multivariate_normal`` and ``scipy.stats.multivariate_t``.
``Historical`` and ``Bootstrap`` are empirical: they reuse the rows of a history
of returns.

Models are immutable and store read-only float64 copies of their arrays.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from mcrisk._validation import integer, real, real_array

__all__ = ["Bootstrap", "Historical", "Model", "Normal", "StudentT"]

# Largest |matrix - matrix'| accepted, relative to the largest |matrix| entry.
_SYMMETRY_TOLERANCE = 1e-8


class Model(ABC):
    """Base class of the return models, for ``isinstance`` checks and typing.

    Subclassing it outside mcrisk is not supported: the simulation engine only
    knows the models defined here.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def dim(self) -> int:
        """Number of risk factors ``d``."""


def _location_and_matrix(loc_name: str, loc, matrix_name: str, matrix):
    """Validated ``(loc, matrix, chol)``: ``matrix`` symmetrized, ``chol`` its Cholesky factor."""
    loc = real_array(loc_name, loc, 1)
    matrix = real_array(matrix_name, matrix, 2)
    d = loc.size
    if d == 0:
        raise ValueError(f"a model needs at least one risk factor, got empty {loc_name}")
    if matrix.shape != (d, d):
        raise ValueError(
            f"expected {loc_name} (d,) and {matrix_name} (d, d), got {loc.shape} and {matrix.shape}"
        )
    asymmetry = np.abs(matrix - matrix.T).max()
    if asymmetry > _SYMMETRY_TOLERANCE * np.abs(matrix).max():
        raise ValueError(
            f"{matrix_name} must be symmetric, got max |{matrix_name} - {matrix_name}.T| "
            f"= {asymmetry:.3g}"
        )
    matrix = (matrix + matrix.T) / 2  # the Cholesky factor reads only one triangle
    try:
        chol = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError(f"{matrix_name} must be positive definite") from None
    for array in (matrix, chol):
        array.flags.writeable = False
    return loc, matrix, chol


def _assign(obj, **values) -> None:
    for name, value in values.items():
        object.__setattr__(obj, name, value)


@dataclass(frozen=True, eq=False)
class Normal(Model):
    """Multivariate Gaussian returns ``R ~ N(mean, cov)``.

    Args:
        mean: Expected returns, shape ``(d,)``.
        cov: Covariance matrix, shape ``(d, d)``, symmetric positive definite.
            Stored symmetrized.

    Attributes:
        chol: Lower Cholesky factor of ``cov``.

    Raises:
        TypeError: an array holds non-real values (complex, bool, strings).
        ValueError: an array has the wrong shape or a NaN or infinite entry, or
            ``cov`` is not symmetric positive definite.
    """

    mean: np.ndarray
    cov: np.ndarray
    chol: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mean, cov, chol = _location_and_matrix("mean", self.mean, "cov", self.cov)
        _assign(self, mean=mean, cov=cov, chol=chol)

    @property
    def dim(self) -> int:
        return self.mean.size


@dataclass(frozen=True, eq=False)
class StudentT(Model):
    """Multivariate Student-t returns ``R = loc + sqrt(df / W) A z``.

    Here ``z ~ N(0, I)``, ``A A' = shape`` and ``W ~ chi2(df)``, as in
    ``scipy.stats.multivariate_t``. The covariance is ``df / (df - 2) * shape``
    for ``df > 2``.

    Args:
        loc: Location (the mean, for ``df > 1``), shape ``(d,)``.
        shape: Shape matrix, shape ``(d, d)``, symmetric positive definite.
            Stored symmetrized.
        df: Degrees of freedom, finite and > 1 so that Expected Shortfall exists.
            Stored as a float.

    Attributes:
        chol: Lower Cholesky factor of ``shape``.

    Raises:
        TypeError: an array holds non-real values, or ``df`` is not a real number.
        ValueError: an array has the wrong shape or a NaN or infinite entry;
            ``shape`` is not symmetric positive definite; or ``df`` is not finite
            and > 1.
    """

    loc: np.ndarray
    shape: np.ndarray
    df: float
    chol: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        loc, shape, chol = _location_and_matrix("loc", self.loc, "shape", self.shape)
        df = real("df", self.df)
        if df == math.inf:
            raise ValueError("df must be finite; use models.Normal for Gaussian returns")
        if not df > 1:
            raise ValueError(f"df must be > 1 for Expected Shortfall to exist, got {df!r}")
        _assign(self, loc=loc, shape=shape, df=df, chol=chol)

    @property
    def dim(self) -> int:
        return self.loc.size


def _history(returns) -> np.ndarray:
    """Validated ``returns``: at least two periods (rows) of at least one risk factor."""
    returns = real_array("returns", returns, 2)
    periods, d = returns.shape
    if periods < 2 or d < 1:
        raise ValueError(
            "returns must have at least 2 periods (rows) and 1 risk factor (column), "
            f"got shape {returns.shape}"
        )
    return returns


@dataclass(frozen=True, eq=False)
class Historical(Model):
    """Historical simulation: each observed return is one scenario.

    :func:`mcrisk.simulate_losses` replays the history in time order, without any
    randomness: ``T`` rows give ``T`` one-period losses. Over ``horizon=h``
    periods the scenarios are the ``T - h + 1`` overlapping windows of ``h``
    consecutive rows, each with its accumulated return ``R_t + ... + R_{t+h-1}``.
    Overlapping windows share rows, so their losses are dependent and the
    confidence intervals of ``var`` and ``es``, which assume independent losses,
    are usually too narrow.

    The scenarios are those of the data and nothing else: a one-period loss is
    never worse than the worst one in the history, and a high quantile rests on
    few observations.

    The returns must follow the convention of the portfolio, e.g. log returns for
    ``BlackScholes(returns="log")`` and P&L per unit of weight for ``Linear``.

    Args:
        returns: Observed returns, shape ``(T, d)``: one row per period, oldest
            first, and one column per risk factor, with ``T >= 2``.

    Raises:
        TypeError: ``returns`` holds non-real values (complex, bool, strings).
        ValueError: ``returns`` is not 2-D, has fewer than two rows or no column,
            or has a NaN or infinite entry.
    """

    returns: np.ndarray

    def __post_init__(self) -> None:
        _assign(self, returns=_history(self.returns))

    @property
    def dim(self) -> int:
        return self.returns.shape[1]


@dataclass(frozen=True, eq=False)
class Bootstrap(Model):
    """Circular block bootstrap: random scenarios made of rows of a history.

    A scenario of ``h`` periods draws a start row uniformly, takes ``block``
    consecutive rows, and repeats with a new start until it has ``h`` rows (the
    last block is cut short). Rows are kept whole, which preserves the dependence
    between risk factors.

    ``block=1`` draws the periods independently, which destroys any serial
    dependence such as volatility clustering; longer blocks keep it within a
    block. After the last row comes the first one, so that every row is equally
    likely; such a block joins two periods that were not consecutive. Any
    ``block >= horizon`` gives the same losses: a path is then a single block.

    A one-period loss is never worse than the worst one in the history. The
    confidence intervals of ``var`` and ``es`` cover the Monte Carlo error only,
    not the uncertainty that comes from a short history. The losses take finitely
    many values: when ``alpha`` falls exactly on a step of their distribution
    (e.g. ``horizon=1`` and ``alpha * T`` an integer), the VaR estimate switches
    between two neighbouring losses however large ``n`` is.

    The returns must follow the convention of the portfolio, e.g. log returns for
    ``BlackScholes(returns="log")`` and P&L per unit of weight for ``Linear``.

    Args:
        returns: Observed returns, shape ``(T, d)``: one row per period, oldest
            first, and one column per risk factor, with ``T >= 2``.
        block: Number of consecutive rows per block, an integer in ``[1, T]``.

    Raises:
        TypeError: ``returns`` holds non-real values (complex, bool, strings), or
            ``block`` is not an integer.
        ValueError: ``returns`` is not 2-D, has fewer than two rows or no column,
            or has a NaN or infinite entry; or ``block`` is outside ``[1, T]``.
    """

    returns: np.ndarray
    block: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        returns = _history(self.returns)
        block = integer("block", self.block, low=1, high=len(returns))
        _assign(self, returns=returns, block=block)

    @property
    def dim(self) -> int:
        return self.returns.shape[1]
