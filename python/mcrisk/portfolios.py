"""Portfolios: maps from risk-factor returns to a loss.

A portfolio turns the ``d`` risk-factor returns ``R`` of a model
(:mod:`mcrisk.models`) into a profit and loss. mcrisk reports losses: the loss
is minus the P&L, so positive values are losses.

Portfolios are immutable and store read-only float64 copies of their arrays.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from mcrisk._validation import real_array

__all__ = ["Linear", "Portfolio", "Quadratic"]


class Portfolio(ABC):
    """Base class of the portfolios, for ``isinstance`` checks and typing.

    Subclassing it outside mcrisk is not supported: the simulation engine only
    knows the portfolios defined here.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def dim(self) -> int:
        """Number of risk factors ``d`` the portfolio depends on."""


@dataclass(frozen=True, eq=False)
class Linear(Portfolio):
    """Linear portfolio: P&L ``weights . R``, loss ``L = -weights . R``.

    Args:
        weights: Position in each risk factor, shape ``(d,)``: the P&L of a
            unit return. Negative entries are short positions.

    Raises:
        TypeError: ``weights`` holds non-real values (complex, bool, strings).
        ValueError: ``weights`` is not 1-D, is empty, or has a NaN or infinite entry.
    """

    weights: np.ndarray

    def __post_init__(self) -> None:
        weights = real_array("weights", self.weights, 1)
        if weights.size == 0:
            raise ValueError("a portfolio needs at least one position, got empty weights")
        object.__setattr__(self, "weights", weights)

    @property
    def dim(self) -> int:
        return self.weights.size


@dataclass(frozen=True, eq=False)
class Quadratic(Portfolio):
    """Delta-gamma portfolio: P&L ``delta . R + R' gamma R / 2``, loss minus that.

    The second-order Taylor expansion of a book of non-linear positions in the
    risk-factor returns. Over ``horizon > 1`` periods the payoff is evaluated on
    the accumulated return ``R_1 + ... + R_h``, not summed per period.

    Args:
        delta: First-order sensitivity to each risk factor, shape ``(d,)``.
        gamma: Second-order sensitivities (the Hessian of the P&L), shape
            ``(d, d)``. It must be symmetric up to rounding (relative
            tolerance ``1e-8``); it is stored exactly symmetrized.

    Raises:
        TypeError: ``delta`` or ``gamma`` holds non-real values.
        ValueError: ``delta`` is not 1-D or is empty, ``gamma`` is not a
            ``(d, d)`` matrix, an entry is NaN or infinite, or ``gamma`` is
            not symmetric.
    """

    delta: np.ndarray
    gamma: np.ndarray

    def __post_init__(self) -> None:
        delta = real_array("delta", self.delta, 1)
        if delta.size == 0:
            raise ValueError("a portfolio needs at least one position, got empty delta")
        gamma = real_array("gamma", self.gamma, 2)
        d = delta.size
        if gamma.shape != (d, d):
            raise ValueError(f"gamma must have shape ({d}, {d}) to match delta, got {gamma.shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            asymmetry = np.abs(gamma - gamma.T).max()
            scale = np.abs(gamma).max()
            if not asymmetry <= 1e-8 * scale:
                raise ValueError(
                    f"gamma must be symmetric, got max |gamma - gamma.T| = {asymmetry:g}"
                )
            gamma = np.array((gamma + gamma.T) / 2, order="C")
        if not np.isfinite(gamma).all():
            raise ValueError("gamma must be finite after symmetrization")
        gamma.flags.writeable = False
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "gamma", gamma)

    @property
    def dim(self) -> int:
        return self.delta.size
