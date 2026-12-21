import sys
from pathlib import Path

import numpy as np

from mcrisk import models, portfolios

# The NumPy and Numba reference implementations live outside the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from reference import numpy_impl

# Three correlated assets with a long-short book.
WEIGHTS = np.array([1.0, -0.5, 2.0])
MU = np.array([0.01, 0.02, -0.005])
VOLS = np.array([0.2, 0.1, 0.3])
CORR = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.5], [-0.2, 0.5, 1.0]])
SIGMA = CORR * np.outer(VOLS, VOLS)

BOOK = portfolios.Linear(WEIGHTS)


def make_model(df: float | None = None) -> models.Model:
    return models.Normal(MU, SIGMA) if df is None else models.StudentT(MU, SIGMA, df)


def with_entry(array, index, value):
    array = np.array(array, dtype=float)
    array[index] = value
    return array


class DummyModel(models.Model):
    @property
    def dim(self) -> int:
        return 3


class DummyPortfolio(portfolios.Portfolio):
    @property
    def dim(self) -> int:
        return 3


# Daily-sized returns of three factors, oldest first: the data of the Historical and
# Bootstrap tests. The columns are independent, so a mix-up of rows or columns shows.
HISTORY = np.random.default_rng(0).standard_t(4, size=(60, 3)) * [0.02, 0.01, 0.03]

# One book of each kind on three factors, with a payoff that is far from linear on HISTORY.
BOOKS = {
    "Linear": BOOK,
    "Quadratic": portfolios.Quadratic(
        WEIGHTS, 20.0 * np.array([[4.0, 1.0, -2.0], [1.0, -3.0, 0.5], [-2.0, 0.5, 6.0]])
    ),
    # Four options, two of them on factor 2; the second one expires after 2.5 days.
    "BlackScholes": portfolios.BlackScholes(
        spot=[80.0, 100.0, 50.0, 80.0],
        strike=[80.0, 98.0, 52.0, 75.0],
        vol=[0.4, 0.3, 0.25, 0.4],
        rate=[0.0, 0.03, 0.01, 0.0],
        expiry=[0.1, 2.5 / 252, 0.25, 0.5],
        kind=["call", "call", "put", "put"],
        quantity=[-150.0, 200.0, 300.0, 50.0],
        factor=[2, 0, 1, 2],
        dim=3,
    ),
    "Payoffs": portfolios.Payoffs(
        [0.01, -0.005, 0.0], ["call", "put", "call"], [5.0, -3.0, 2.0], 0.001, [2, 1, 0], dim=3
    ),
    "Custom": portfolios.Custom(lambda r: np.abs(r[:, 0] - r[:, 1]) * r[:, 2], 3),
}


def numpy_losses(book: portfolios.Portfolio, total: np.ndarray, horizon: int) -> np.ndarray:
    """Losses of ``book`` on accumulated returns ``total`` ``(n, d)``, without the engine."""
    if isinstance(book, portfolios.Linear):
        return -(total @ book.weights)
    if isinstance(book, portfolios.Quadratic):
        return -(total @ book.delta + 0.5 * np.einsum("ni,ij,nj->n", total, book.gamma, total))
    if isinstance(book, portfolios.BlackScholes):
        return numpy_impl.black_scholes_losses(book, total, horizon)
    if isinstance(book, portfolios.Payoffs):
        return numpy_impl.terminal_losses(book, total)
    return -book.fn(total)
