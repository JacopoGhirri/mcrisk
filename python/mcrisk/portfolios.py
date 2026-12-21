"""Portfolios: maps from risk-factor returns to a loss.

A portfolio turns the ``d`` risk-factor returns ``R`` of a model
(:mod:`mcrisk.models`) into a profit and loss. mcrisk reports losses: the loss
is minus the P&L, so positive values are losses.

Portfolios are immutable and store read-only float64 copies of their arrays.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from mcrisk._validation import integer, real, real_array

__all__ = ["BlackScholes", "Custom", "Linear", "Payoffs", "Portfolio", "Quadratic"]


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


_RETURNS = ("log", "simple", "absolute")


def _positions(name: str, value, n: int, *, scalar_ok: bool = False) -> np.ndarray:
    """``value`` as a read-only float vector of ``n`` positions."""
    if scalar_ok and np.ndim(value) == 0:
        value = np.full(n, value) if np.asarray(value).dtype.kind in "iuf" else value
    array = real_array(name, value, 1)
    if array.size != n:
        raise ValueError(f"{name} must have one entry per position ({n}), got {array.size}")
    return array


def _positive(name: str, array: np.ndarray) -> None:
    if not (array > 0).all():
        index = int(np.argmin(array > 0))
        raise ValueError(f"{name} must be positive, got {name}[{index}] = {array[index]:g}")


def _kinds(kind, n: int) -> tuple[str, ...]:
    """``kind`` as a tuple of ``n`` strings, each ``"call"`` or ``"put"``."""
    kinds = (kind,) * n if isinstance(kind, str) else kind
    try:
        kinds = tuple(kinds)
    except TypeError:
        raise TypeError(f"kind must be 'call', 'put' or a sequence of them, got {kind!r}") from None
    if len(kinds) != n:
        raise ValueError(f"kind must have one entry per position ({n}), got {len(kinds)}")
    for i, k in enumerate(kinds):
        if not isinstance(k, str):
            raise TypeError(f"kind[{i}] must be 'call' or 'put', got {k!r}")
        if k not in ("call", "put"):
            raise ValueError(f"kind[{i}] must be 'call' or 'put', got {k!r}")
    return kinds


def _factors(factor, n: int, dim: int | None) -> tuple[np.ndarray, int]:
    """Read-only int64 ``factor`` map of ``n`` positions and the resulting ``dim``."""
    if factor is None:
        if dim is not None and integer("dim", dim, low=1) != n:
            raise ValueError(f"without factor, dim must equal the number of positions ({n})")
        out = np.arange(n, dtype=np.int64)
        out.flags.writeable = False
        return out, n
    if dim is None:
        raise ValueError("dim (the number of risk factors) is required when factor is given")
    dim = integer("dim", dim, low=1)
    array = np.asarray(factor)
    if array.dtype.kind not in "iu":
        raise TypeError(f"factor must hold integers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"factor must be 1-D, got shape {array.shape}")
    if array.size != n:
        raise ValueError(f"factor must have one entry per position ({n}), got {array.size}")
    out = np.array(array, dtype=np.int64)
    bad = (out < 0) | (out >= dim)
    if bad.any():
        index = int(np.argmax(bad))
        raise ValueError(f"factor[{index}] = {out[index]} is not a risk factor in [0, {dim})")
    out.flags.writeable = False
    return out, dim


@dataclass(frozen=True, eq=False)
class BlackScholes(Portfolio):
    """A book of European options, revalued with Black-Scholes at the horizon.

    Position ``i`` is ``quantity[i]`` options of type ``kind[i]`` (``"call"`` or
    ``"put"``) on risk factor ``factor[i]``, with current spot ``spot[i]``. The
    loss is ``-sum_i quantity[i] (V_h,i - V_0,i)``, where ``V_0`` is the
    Black-Scholes price now, with ``expiry`` years to maturity, and ``V_h`` the
    price at the horizon, with the remaining expiry ``max(expiry - h * period, 0)``
    (so the time decay, theta, is included) at the spot implied by the return
    accumulated over the horizon ``R = R_1 + ... + R_h``:

    - ``returns="log"``: ``R`` is a log return, ``S = spot * exp(R)``.
    - ``returns="simple"``: ``S = spot * (1 + R)``, floored at 0.
    - ``returns="absolute"``: ``S = spot + R``, floored at 0.

    In every convention ``S`` is capped at ``max(1e250, spot)``, so that far-tail
    draws (e.g. under a heavy-tailed ``StudentT``) give finite losses.

    With no time left, a position is worth its intrinsic value. Volatility and
    the rate are constants (no volatility risk), and positions are held fixed
    over the horizon. Simulation only: ``exact_var`` and ``exact_es`` raise
    ``NotImplementedError``.

    The portfolio's ``dim`` is the number of risk factors, and must equal the
    model's. By default position ``i`` is on factor ``i`` and ``dim`` is the
    number of positions. With ``factor``, several positions can share a factor
    and factors can be unused; ``dim`` is then required.

    Args:
        spot: Current price of each underlying, shape ``(n,)``, positive.
        strike: Strike of each position, shape ``(n,)``, positive.
        vol: Annualized volatility, shape ``(n,)`` or a scalar, positive.
        rate: Continuously compounded risk-free rate, shape ``(n,)`` or a scalar.
        expiry: Years to maturity now, shape ``(n,)`` or a scalar, positive.
        kind: ``"call"`` or ``"put"``, or a sequence of them, one per position.
        quantity: Number of options held, shape ``(n,)``; negative is short.
        factor: Risk factor (index into the model's returns) of each position,
            integers of shape ``(n,)``. Default: position ``i`` on factor ``i``.
        returns: How the model's returns move the spot: ``"log"``, ``"simple"``
            or ``"absolute"``.
        period: Length of one model period in years (default one trading day,
            ``1/252``); the horizon is ``horizon * period`` years.
        dim: Number of risk factors; required with ``factor``, otherwise it
            must equal ``n`` if given.

    Raises:
        TypeError: an array holds non-real values, ``kind`` or ``factor`` has
            the wrong type.
        ValueError: shapes differ, an entry is NaN or infinite, ``spot``,
            ``strike``, ``vol``, ``expiry`` or ``period`` is not positive,
            ``kind`` or ``returns`` is not a valid choice, or ``factor`` and
            ``dim`` are inconsistent.
    """

    spot: np.ndarray
    strike: np.ndarray
    vol: np.ndarray
    rate: np.ndarray
    expiry: np.ndarray
    kind: tuple[str, ...]
    quantity: np.ndarray
    factor: np.ndarray | None = None
    returns: str = field(default="log", kw_only=True)
    period: float = field(default=1 / 252, kw_only=True)
    dim: int | None = field(
        default=None, kw_only=True
    )  # the number of risk factors, once validated

    def __post_init__(self) -> None:
        spot = real_array("spot", self.spot, 1)
        n = spot.size
        if n == 0:
            raise ValueError("a portfolio needs at least one position, got empty spot")
        strike = _positions("strike", self.strike, n)
        vol = _positions("vol", self.vol, n, scalar_ok=True)
        rate = _positions("rate", self.rate, n, scalar_ok=True)
        expiry = _positions("expiry", self.expiry, n, scalar_ok=True)
        quantity = _positions("quantity", self.quantity, n)
        for name, array in (("spot", spot), ("strike", strike), ("vol", vol), ("expiry", expiry)):
            _positive(name, array)
        kind = _kinds(self.kind, n)
        if self.returns not in _RETURNS:
            raise ValueError(f"returns must be one of {_RETURNS}, got {self.returns!r}")
        period = real("period", self.period)
        if not 0 < period < float("inf"):
            raise ValueError(f"period must be positive and finite, got {period!r}")
        factor, dim = _factors(self.factor, n, self.dim)
        for name, value in (
            ("spot", spot),
            ("strike", strike),
            ("vol", vol),
            ("rate", rate),
            ("expiry", expiry),
            ("quantity", quantity),
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "dim", dim)


@dataclass(frozen=True, eq=False)
class Payoffs(Portfolio):
    """A book of terminal call/put payoffs on the accumulated return.

    Position ``i`` pays ``quantity[i] * (max(+-(R - strike[i]), 0) - premium[i])``
    where ``R`` is the return of risk factor ``factor[i]`` accumulated over the
    horizon (``R_1 + ... + R_h``), ``+`` for a ``"call"`` and ``-`` for a
    ``"put"``. The loss is minus the sum of the P&Ls. There is no pricing model:
    ``strike`` is a level of the return, and ``premium`` the cost paid per unit.
    Simulation only: ``exact_var`` and ``exact_es`` raise ``NotImplementedError``.

    ``dim`` follows the same rule as :class:`BlackScholes`: by default position
    ``i`` is on factor ``i``; with ``factor``, ``dim`` is required.

    Args:
        strike: Strike of each position on the return, shape ``(n,)``.
        kind: ``"call"`` or ``"put"``, or a sequence of them, one per position.
        quantity: Units held, shape ``(n,)``; negative is short.
        premium: Premium per unit, shape ``(n,)`` or a scalar (default 0).
        factor: Risk factor of each position, integers of shape ``(n,)``.
        dim: Number of risk factors; required with ``factor``.

    Raises:
        TypeError: an array holds non-real values, ``kind`` or ``factor`` has
            the wrong type.
        ValueError: shapes differ, an entry is NaN or infinite, ``kind`` is not
            ``"call"`` or ``"put"``, or ``factor`` and ``dim`` are inconsistent.
    """

    strike: np.ndarray
    kind: tuple[str, ...]
    quantity: np.ndarray
    premium: np.ndarray | float = 0.0
    factor: np.ndarray | None = None
    dim: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        strike = real_array("strike", self.strike, 1)
        n = strike.size
        if n == 0:
            raise ValueError("a portfolio needs at least one position, got empty strike")
        quantity = _positions("quantity", self.quantity, n)
        premium = _positions("premium", self.premium, n, scalar_ok=True)
        kind = _kinds(self.kind, n)
        factor, dim = _factors(self.factor, n, self.dim)
        object.__setattr__(self, "strike", strike)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "premium", premium)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "dim", dim)


@dataclass(frozen=True, eq=False)
class Custom(Portfolio):
    """A portfolio defined by a vectorized Python function of the returns.

    ``fn(R)`` receives a read-only float64 array ``R`` of shape ``(m, d)``, one
    row per scenario, holding the returns accumulated over the horizon
    (``R_1 + ... + R_h``, as for the other non-linear portfolios), and returns
    the **P&L** of each scenario as an array of shape ``(m,)``. mcrisk reports
    the loss, which is minus the P&L, so positive values are losses.

    The scenarios are passed in blocks (at most about ``2**16`` scenarios, fewer
    when ``d`` is large, so memory is ``block x d`` floats). The block size is
    an implementation detail: ``fn`` must treat the rows independently, as a
    NumPy expression does, and then the result does not depend on it, nor on the
    thread count. Results are reproducible for a given ``seed`` provided ``fn``
    is deterministic. ``fn`` must not mutate its input (it is read-only) or rely
    on state shared between calls.

    ``fn`` runs in Python and holds the GIL: only the sampling uses ``threads``,
    so the speed is that of ``fn``. Vectorize it with NumPy (no loop over the
    rows). Each output is checked: it must convert to a float64 array of shape
    ``(m,)`` with finite entries, otherwise ``ValueError`` is raised. An
    exception raised by ``fn`` propagates unchanged.

    With a ``Normal`` model and ``horizon > 1`` the accumulated return is drawn
    in one step, ``N(h mean, h cov)``, so the same seed gives different returns
    than stepping through the periods; for ``StudentT`` the periods are drawn
    one by one. Simulation only: ``exact_var`` and ``exact_es`` raise
    ``NotImplementedError``.

    Args:
        fn: Callable mapping returns of shape ``(m, d)`` to P&L of shape ``(m,)``.
        dim: Number of risk factors ``d``; must equal the model's.

    Raises:
        TypeError: ``fn`` is not callable or ``dim`` is not an integer.
        ValueError: ``dim < 1``.
    """

    fn: Callable[[np.ndarray], np.ndarray]
    # A default (None, rejected below) makes ``dim`` a class attribute, which
    # overrides the abstract property of Portfolio; it is still required.
    dim: int = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"fn must be callable, got {type(self.fn).__name__}")
        object.__setattr__(self, "dim", integer("dim", self.dim, low=1))
