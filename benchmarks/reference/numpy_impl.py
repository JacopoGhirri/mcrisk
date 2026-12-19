"""Vectorized NumPy reference implementation: the baseline for benchmarks."""

import numpy as np
from scipy.special import ndtr


def simulate_losses(weights, mu, chol, df, n, seed, threads=None, horizon=1):
    """``threads`` is ignored: NumPy's generator is single-threaded (BLAS may not be).

    Over ``horizon`` periods, the losses of independent periods are summed.
    """
    rng = np.random.default_rng(seed)
    losses = np.zeros(n)
    for _ in range(horizon):
        returns = rng.standard_normal((n, mu.size)) @ chol.T
        if df is not None:
            returns *= np.sqrt(df / rng.chisquare(df, n))[:, None]
        returns += mu
        losses -= returns @ weights
    return losses


def simulate_quadratic_losses(delta, gamma, mu, chol, df, n, seed, threads=None, horizon=1):
    """Delta-gamma losses ``-(delta . R + R' gamma R / 2)`` on the accumulated return.

    The ``horizon`` independent periods are summed into ``R`` before the payoff.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros((n, mu.size))
    for _ in range(horizon):
        returns = rng.standard_normal((n, mu.size)) @ chol.T
        if df is not None:
            returns *= np.sqrt(df / rng.chisquare(df, n))[:, None]
        returns += mu
        total += returns
    return -(total @ delta + 0.5 * np.einsum("ni,ij,nj->n", total, gamma, total))


def _accumulated_returns(mu, chol, df, n, seed, horizon):
    rng = np.random.default_rng(seed)
    total = np.zeros((n, mu.size))
    for _ in range(horizon):
        returns = rng.standard_normal((n, mu.size)) @ chol.T
        if df is not None:
            returns *= np.sqrt(df / rng.chisquare(df, n))[:, None]
        returns += mu
        total += returns
    return total


def bs_price(is_call, spot, strike, vol, rate, tau):
    """Black-Scholes prices, elementwise; intrinsic value where ``tau <= 0``."""
    spot, strike, vol, rate, tau = np.broadcast_arrays(spot, strike, vol, rate, tau)
    sign = np.where(is_call, 1.0, -1.0)
    intrinsic = np.maximum(sign * (spot - strike), 0.0)
    live = tau > 0
    t = np.where(live, tau, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = vol * np.sqrt(t)
        d1 = (np.log(spot / strike) + (rate + 0.5 * vol**2) * t) / sd
        d2 = d1 - sd
        disc = strike * np.exp(-rate * t)
        value = sign * (spot * ndtr(sign * d1) - disc * ndtr(sign * d2))
    return np.where(live, value, intrinsic)


def black_scholes_losses(book, total, horizon):
    """Losses ``-sum q (V_h - V_0)`` of a ``portfolios.BlackScholes`` book.

    ``total`` is the accumulated return, shape ``(n, d)``; the spot follows the
    book's ``returns`` convention and the option has ``expiry - horizon * period`` left.
    """
    total = total[:, book.factor]
    if book.returns == "log":
        spot = book.spot * np.exp(total)
    elif book.returns == "simple":
        spot = np.maximum(book.spot * (1.0 + total), 0.0)
    else:
        spot = np.maximum(book.spot + total, 0.0)
    is_call = np.array([k == "call" for k in book.kind])
    tau = np.maximum(book.expiry - horizon * book.period, 0.0)
    v_h = bs_price(is_call, spot, book.strike, book.vol, book.rate, tau)
    v_0 = bs_price(is_call, book.spot, book.strike, book.vol, book.rate, book.expiry)
    return -((v_h - v_0) @ book.quantity)


def terminal_losses(book, total):
    """Losses ``-sum q (max(+-(R - K), 0) - premium)`` of a ``portfolios.Payoffs`` book."""
    total = total[:, book.factor]
    sign = np.where([k == "call" for k in book.kind], 1.0, -1.0)
    intrinsic = np.maximum(sign * (total - book.strike), 0.0)
    return -((intrinsic - book.premium) @ book.quantity)


def simulate_black_scholes_losses(book, mu, chol, df, n, seed, threads=None, horizon=1):
    """``black_scholes_losses`` on ``horizon`` independent periods summed into ``R``."""
    return black_scholes_losses(book, _accumulated_returns(mu, chol, df, n, seed, horizon), horizon)


def simulate_terminal_losses(book, mu, chol, df, n, seed, threads=None, horizon=1):
    """``terminal_losses`` on ``horizon`` independent periods summed into ``R``."""
    return terminal_losses(book, _accumulated_returns(mu, chol, df, n, seed, horizon))


def tail_stats(losses, k_lo, k, k_hi):
    q_lo, q, q_hi = np.partition(losses, [k_lo, k, k_hi])[[k_lo, k, k_hi]]
    excess = np.maximum(losses - q, 0.0)
    return float(q_lo), float(q), float(q_hi), float(excess.mean()), float(excess.var(ddof=1))
