"""Argument checks shared by the public API.

Wrong kinds of argument raise ``TypeError``, bad values raise ``ValueError``;
every message names the argument and what was received.
"""

import math
import numbers
import operator

import numpy as np


def real_array(name: str, value, ndim: int, *, copy: bool = True) -> np.ndarray:
    """``value`` as a C-contiguous float64 array of finite real numbers.

    With ``copy=True`` the result is a read-only copy, so later changes to
    ``value`` cannot reach it; otherwise it may share memory with ``value``.
    """
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must hold real numbers, got dtype {array.dtype}")
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {array.shape}")
    if copy:
        array = np.array(array, dtype=np.float64, order="C")
        array.flags.writeable = False
    else:
        array = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        bad = ~np.isfinite(array)
        index = ", ".join(str(int(i)) for i in np.argwhere(bad)[0])
        raise ValueError(
            f"{name} must be finite, got {int(bad.sum())} NaN or infinite value(s), "
            f"first {name}[{index}] = {array[bad][0]}"
        )
    return array


def real(name: str, value) -> float:
    """``value`` as a float, for a real (non-bool) scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


def probability(name: str, value) -> float:
    """``value`` as a float in the open interval (0, 1)."""
    result = real(name, value)
    if not 0 < result < 1:
        raise ValueError(f"{name} must be in (0, 1), got {result!r}")
    return result


def integer(name: str, value, *, low: int, high: int | None = None) -> int:
    """``value`` as an int in ``[low, high]``; floats are rejected, even integral ones."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        result = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if high is None and result < low:
        raise ValueError(f"{name} must be at least {low}, got {result}")
    if high is not None and not low <= result <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {result}")
    return result


# Largest horizon: every integer up to 2**53 is exact as a float.
MAX_HORIZON = 2**53


def horizon(value) -> int:
    """``value`` as a number of periods, an int in ``[1, MAX_HORIZON]``."""
    return integer("horizon", value, low=1, high=MAX_HORIZON)


def finite(name: str, *values: float) -> None:
    """Raise if any of ``values`` overflowed to infinity or NaN."""
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} overflowed: the inputs are too large in magnitude")
