"""Bounds on the payoff of a scenario, to catch an overflow before the engine runs."""

import math

import numpy as np

from mcrisk import _core
from mcrisk._dispatch import EngineSpec, PayoffSpec
from mcrisk._validation import finite

# A bound on |z| for standard normal draws: P(|z| > 40) is below 1e-340.
MAX_NORMAL = 40.0


def payoff_bound(payoff: PayoffSpec, terms: np.ndarray) -> float:
    """A bound on |loss|, given bounds ``terms`` on |R_j|; inf or NaN if it overflows."""
    q = payoff.payload
    if payoff.kind == "linear":
        return np.abs(q["weights"]) @ terms
    if payoff.kind == "quadratic":
        # |delta . R + R' gamma R / 2| <= |delta| . t + t' |gamma| t / 2.
        return np.abs(q["delta"]) @ terms + 0.5 * terms @ np.abs(q["gamma"]) @ terms
    t = terms[q["factor"].astype(np.intp)]
    qty = np.abs(q["quantity"])
    if payoff.kind == "terminal":
        return float(qty @ (t + np.abs(q["strike"]) + np.abs(q["premium"])))
    # Black-Scholes: a call is worth at most S and a put at most K exp(|r| T), up to
    # 2 K exp(|r| T) in all; S is bounded by the largest spot the convention allows,
    # and the engine never moves it above max(SPOT_MAX, spot).
    code = float(q["returns"][0])
    if code == 0.0:
        spot_max = q["spot"] * np.exp(t)  # inf on overflow, capped below
    elif code == 1.0:
        spot_max = q["spot"] * (1.0 + t)
    else:
        spot_max = q["spot"] + t
    spot_max = np.minimum(spot_max, np.maximum(_core.SPOT_MAX, q["spot"]))
    carry = q["strike"] * np.exp(np.abs(q["rate"]) * q["expiry"])
    return float(qty @ (spot_max + q["spot"] + 2.0 * carry))


def max_abs(array: np.ndarray) -> np.ndarray:
    """Largest absolute value of each column; NaN if the column has one."""
    return np.maximum(array.max(axis=0), -array.min(axis=0))


def elliptical_bound(
    spec: EngineSpec, horizon: int, loc_h: np.ndarray, chol_h: np.ndarray
) -> float:
    """Bound on |loss| for Gaussian draws of the ``horizon``-scaled ``loc_h`` and ``chol_h``.

    The engine evaluates the payoff on terms |R_j| <= |loc_h_j| + MAX_NORMAL *
    sum|chol_h row j| for Gaussian draws (MAX_NORMAL: see above). A linear book whose
    bound overflows (the summed terms can, though the loss scale is finite) is
    returned as a non-finite bound; for a non-linear one the bound is the loss scale,
    and its overflow is an error.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        terms = np.abs(loc_h) + MAX_NORMAL * np.abs(chol_h).sum(axis=1)
        p = spec.linear
        if p is not None:
            # Linear: the closed-form scale; the bound is on the summed terms.
            finite("the loss scale", horizon * p.m, math.sqrt(horizon) * p.s)
        bound = payoff_bound(spec.payoff, terms)
        if p is None:
            finite("the loss scale", bound)
    return bound


def bootstrap_terms(history: np.ndarray, horizon: int) -> np.ndarray:
    """Bounds on the accumulated returns of paths of ``horizon`` rows of ``history``."""
    # A row can fill the whole path. The last factor covers the rounding of the sum.
    with np.errstate(over="ignore"):
        terms = horizon * max_abs(history) * (1 + (horizon - 1) * np.finfo(np.float64).eps)
    finite("the accumulated return", *terms)
    return terms


def window_terms(total: np.ndarray) -> np.ndarray:
    """Bounds on the accumulated returns ``total``, the sums over the windows."""
    terms = max_abs(total)
    finite("the accumulated return", *terms)
    return terms


def check_payoff(payoff: PayoffSpec, terms: np.ndarray) -> None:
    """``ValueError`` if ``payoff`` can overflow for ``|R_j| <= terms[j]``."""
    with np.errstate(over="ignore", invalid="ignore"):
        bound = payoff_bound(payoff, terms)
    finite("the loss scale", bound)


def finite_losses(losses: np.ndarray) -> np.ndarray:
    """``losses``, or ``ValueError`` if one overflowed.

    The bound on the payoff is attained by the data, so close to the largest float
    rounding and the intermediate results of the engine can still overflow.
    """
    finite("the loss scale", losses.min(), losses.max())
    return losses
