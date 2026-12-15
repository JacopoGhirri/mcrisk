import numpy as np

from mcrisk import Portfolio

# Three correlated assets with a long-short book.
WEIGHTS = np.array([1.0, -0.5, 2.0])
MU = np.array([0.01, 0.02, -0.005])
VOLS = np.array([0.2, 0.1, 0.3])
CORR = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.5], [-0.2, 0.5, 1.0]])
SIGMA = CORR * np.outer(VOLS, VOLS)


def make_portfolio(df: float | None = None) -> Portfolio:
    return Portfolio(weights=WEIGHTS, mu=MU, sigma=SIGMA, df=df)
