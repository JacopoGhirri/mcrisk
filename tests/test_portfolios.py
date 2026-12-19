import dataclasses

import numpy as np
import pytest
from conftest import WEIGHTS, with_entry

from mcrisk import portfolios


@pytest.mark.parametrize(
    "weights, message",
    [
        (WEIGHTS[:, None], "weights must be 1-D"),
        (2.0, "weights must be 1-D"),
        ([], "a portfolio needs at least one position"),
        (with_entry(WEIGHTS, 1, np.nan), r"weights\[1\] = nan"),
        (with_entry(WEIGHTS, 2, -np.inf), r"weights\[2\] = -inf"),
    ],
)
def test_invalid_linear(weights, message):
    with pytest.raises(ValueError, match=message):
        portfolios.Linear(weights)


@pytest.mark.parametrize("weights", [WEIGHTS + 1j, [True, False, True], WEIGHTS.astype(str)])
def test_wrong_types(weights):
    with pytest.raises(TypeError, match="weights must hold real numbers"):
        portfolios.Linear(weights)


def test_linear_is_isolated_from_its_inputs():
    weights = WEIGHTS.copy()
    book = portfolios.Linear(weights)
    weights[0] = 100.0
    np.testing.assert_array_equal(book.weights, WEIGHTS)
    with pytest.raises(ValueError, match="read-only"):
        book.weights[0] = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        book.weights = WEIGHTS


def test_integer_weights_are_stored_as_floats():
    book = portfolios.Linear([1, -2])
    assert book.weights.dtype == np.float64
    assert book.dim == 2
    assert isinstance(book, portfolios.Portfolio)


def test_portfolio_base_class_is_abstract():
    with pytest.raises(TypeError):
        portfolios.Portfolio()
