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

__all__ = ["Linear", "Portfolio"]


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
