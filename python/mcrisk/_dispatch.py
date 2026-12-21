"""Pairing of models with portfolios, shared by the simulation and the closed forms.

It turns a model and a portfolio into arguments of the engine and rejects the pairs
that are not supported. ``simulate_losses`` picks the engine function by model.
"""

from dataclasses import dataclass

import numpy as np

from mcrisk._validation import finite
from mcrisk.models import Model, Normal, StudentT
from mcrisk.portfolios import BlackScholes, Linear, Payoffs, Portfolio, Quadratic


def check_pair(model, portfolio) -> None:
    """Raise unless ``model`` and ``portfolio`` are mcrisk objects of the same dimension."""
    if not isinstance(model, Model):
        raise TypeError(f"model must be a mcrisk.models.Model, got {type(model).__name__}")
    if not isinstance(portfolio, Portfolio):
        raise TypeError(
            f"portfolio must be a mcrisk.portfolios.Portfolio, got {type(portfolio).__name__}"
        )
    if model.dim != portfolio.dim:
        raise ValueError(
            f"model has {model.dim} risk factor(s) but portfolio has {portfolio.dim} position(s)"
        )


def _unsupported(model, portfolio, caller: str) -> NotImplementedError:
    return NotImplementedError(
        f"{caller} does not support a {type(model).__name__} model "
        f"with a {type(portfolio).__name__} portfolio"
    )


def elliptical_model(model, portfolio, caller: str) -> tuple[np.ndarray, np.ndarray, float | None]:
    """``(loc, chol, df)`` of a one-period Gaussian (``df is None``) or Student-t ``model``.

    Raises ``NotImplementedError`` naming ``caller`` and the pair for any other model.
    """
    if isinstance(model, Normal):
        return model.mean, model.chol, None
    if isinstance(model, StudentT):
        return model.loc, model.chol, model.df
    raise _unsupported(model, portfolio, caller)


@dataclass(frozen=True)
class EllipticalLinear:
    """A linear portfolio on a Gaussian or Student-t model.

    The loss is ``m + s X``, with ``X`` standard normal (``df is None``) or
    standard Student-t with ``df`` degrees of freedom.
    """

    weights: np.ndarray
    loc: np.ndarray
    chol: np.ndarray
    df: float | None
    m: float
    s: float


def elliptical_linear(model, portfolio, caller: str) -> EllipticalLinear:
    """``model`` and ``portfolio`` as an :class:`EllipticalLinear`.

    Raises ``NotImplementedError`` naming ``caller`` for any other pair.
    """
    check_pair(model, portfolio)
    loc, chol, df = elliptical_model(model, portfolio, caller)
    if not isinstance(portfolio, Linear):
        raise _unsupported(model, portfolio, caller)
    w = portfolio.weights
    with np.errstate(over="ignore", invalid="ignore"):
        m = -w @ loc
        # s = sqrt(w' matrix w), as |chol' w|: never negative, unlike the
        # rounded quadratic form when the matrix is close to singular.
        s = np.linalg.norm(chol.T @ w)
    finite("the loss scale", m, s)
    return EllipticalLinear(w, loc, chol, df, float(m), float(s))


@dataclass(frozen=True)
class PayoffSpec:
    """A payoff for the Rust engine: ``kind`` and the arrays of ``payload``
    (see ``_core.simulate_losses``)."""

    kind: str
    payload: dict[str, np.ndarray]


@dataclass(frozen=True)
class EngineSpec:
    """What the Rust engine needs to simulate a portfolio on a Gaussian or Student-t model.

    ``loc``, ``chol`` and ``df`` describe the one-period return model. ``linear``
    carries the closed-form scale of a linear portfolio, else ``None``.
    """

    payoff: PayoffSpec
    loc: np.ndarray
    chol: np.ndarray
    df: float | None
    linear: EllipticalLinear | None


def _flags(kind: tuple[str, ...]) -> np.ndarray:
    return np.array([k == "call" for k in kind], dtype=np.float64)


def _scalar(value: float) -> np.ndarray:
    return np.array([value], dtype=np.float64)


_RETURNS_CODE = {"log": 0.0, "simple": 1.0, "absolute": 2.0}


def payoff_spec(model, portfolio, caller: str, horizon: int = 1) -> PayoffSpec:
    """The payoff of ``portfolio`` on the return accumulated over ``horizon`` periods.

    It is the same for every model: ``model`` and ``caller`` only name the pair in
    the ``NotImplementedError`` raised for a portfolio the engine does not know.
    """
    if isinstance(portfolio, Linear):
        return PayoffSpec("linear", {"weights": portfolio.weights})
    if isinstance(portfolio, Quadratic):
        return PayoffSpec("quadratic", {"delta": portfolio.delta, "gamma": portfolio.gamma})
    if isinstance(portfolio, BlackScholes):
        payload = {
            "factor": portfolio.factor.astype(np.float64),
            "spot": portfolio.spot,
            "strike": portfolio.strike,
            "vol": portfolio.vol,
            "rate": portfolio.rate,
            "expiry": portfolio.expiry,
            "quantity": portfolio.quantity,
            "call": _flags(portfolio.kind),
            "returns": _scalar(_RETURNS_CODE[portfolio.returns]),
            "elapsed": _scalar(horizon * portfolio.period),
        }
        return PayoffSpec("black_scholes", payload)
    if isinstance(portfolio, Payoffs):
        payload = {
            "factor": portfolio.factor.astype(np.float64),
            "strike": portfolio.strike,
            "quantity": portfolio.quantity,
            "premium": portfolio.premium,
            "call": _flags(portfolio.kind),
        }
        return PayoffSpec("terminal", payload)
    raise _unsupported(model, portfolio, caller)


def engine_spec(model, portfolio, caller: str, horizon: int = 1) -> EngineSpec:
    """``model`` and ``portfolio`` as an :class:`EngineSpec` for a ``horizon``-period loss.

    Raises ``NotImplementedError`` naming ``caller`` for an unsupported pair.
    """
    check_pair(model, portfolio)
    loc, chol, df = elliptical_model(model, portfolio, caller)
    payoff = payoff_spec(model, portfolio, caller, horizon)
    linear = elliptical_linear(model, portfolio, caller) if payoff.kind == "linear" else None
    return EngineSpec(payoff, loc, chol, df, linear)
