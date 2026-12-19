"""Models of risk-factor returns.

A model describes the joint distribution of ``d`` risk-factor returns ``R``
over one period; a portfolio (:mod:`mcrisk.portfolios`) turns ``R`` into a loss.
Parameter names follow ``scipy.stats.multivariate_normal`` and
``scipy.stats.multivariate_t``.

Models are immutable and store read-only float64 copies of their arrays.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from mcrisk._validation import real, real_array

__all__ = ["Model", "Normal", "StudentT"]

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
