import sys
from pathlib import Path

import numpy as np

from mcrisk import models, portfolios

# The NumPy and Numba reference implementations live outside the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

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
