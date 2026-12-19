"""Pairing of models with portfolios, shared by the simulation and the closed forms.

This is the one place that knows which (model, portfolio) pairs are supported.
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
    if isinstance(model, Normal):
        loc, df = model.mean, None
    elif isinstance(model, StudentT):
        loc, df = model.loc, model.df
    else:
        loc = None
    if loc is None or not isinstance(portfolio, Linear):
        raise NotImplementedError(
            f"{caller} does not support a {type(model).__name__} model "
            f"with a {type(portfolio).__name__} portfolio"
        )
    w = portfolio.weights
    with np.errstate(over="ignore", invalid="ignore"):
        m = -w @ loc
        # s = sqrt(w' matrix w), as |chol' w|: never negative, unlike the
        # rounded quadratic form when the matrix is close to singular.
        s = np.linalg.norm(model.chol.T @ w)
    finite("the loss scale", m, s)
    return EllipticalLinear(w, loc, model.chol, df, float(m), float(s))


@dataclass(frozen=True)
class EngineSpec:
    """What the Rust engine needs to simulate a (model, portfolio) pair.

    ``kind`` and ``payload`` tag the payoff (see ``_core.simulate_losses``);
    ``loc``, ``chol`` and ``df`` describe the one-period return model.
    ``linear`` carries the closed-form scale of a linear portfolio, else ``None``.
    """

    kind: str
    payload: dict[str, np.ndarray]
    loc: np.ndarray
    chol: np.ndarray
    df: float | None
    linear: EllipticalLinear | None = None


def _flags(kind: tuple[str, ...]) -> np.ndarray:
    return np.array([k == "call" for k in kind], dtype=np.float64)


def _scalar(value: float) -> np.ndarray:
    return np.array([value], dtype=np.float64)


_RETURNS_CODE = {"log": 0.0, "simple": 1.0, "absolute": 2.0}


def engine_spec(model, portfolio, caller: str, horizon: int = 1) -> EngineSpec:
    """``model`` and ``portfolio`` as an :class:`EngineSpec` for a ``horizon``-period loss.

    Raises ``NotImplementedError`` naming ``caller`` for an unsupported pair.
    """
    if isinstance(portfolio, (Quadratic, BlackScholes, Payoffs)):
        check_pair(model, portfolio)
        if isinstance(model, Normal):
            loc, df = model.mean, None
        elif isinstance(model, StudentT):
            loc, df = model.loc, model.df
        else:
            raise NotImplementedError(
                f"{caller} does not support a {type(model).__name__} model "
                f"with a {type(portfolio).__name__} portfolio"
            )
        if isinstance(portfolio, Quadratic):
            payload = {"delta": portfolio.delta, "gamma": portfolio.gamma}
            return EngineSpec("quadratic", payload, loc, model.chol, df)
        factor = portfolio.factor.astype(np.float64)
        call = _flags(portfolio.kind)
        if isinstance(portfolio, BlackScholes):
            payload = {
                "factor": factor,
                "spot": portfolio.spot,
                "strike": portfolio.strike,
                "vol": portfolio.vol,
                "rate": portfolio.rate,
                "expiry": portfolio.expiry,
                "quantity": portfolio.quantity,
                "call": call,
                "returns": _scalar(_RETURNS_CODE[portfolio.returns]),
                "elapsed": _scalar(horizon * portfolio.period),
            }
            return EngineSpec("black_scholes", payload, loc, model.chol, df)
        payload = {
            "factor": factor,
            "strike": portfolio.strike,
            "quantity": portfolio.quantity,
            "premium": portfolio.premium,
            "call": call,
        }
        return EngineSpec("terminal", payload, loc, model.chol, df)
    p = elliptical_linear(model, portfolio, caller)
    return EngineSpec("linear", {"weights": p.weights}, p.loc, p.chol, p.df, p)
