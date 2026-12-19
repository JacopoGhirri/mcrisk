"""The tail-risk warning: when Expected Shortfall of simulated losses cannot be trusted."""

import math
import warnings

import numpy as np
import pytest

import mcrisk as mr
from mcrisk import models, portfolios
from mcrisk._tails import loss_tail_index

EYE = np.eye(2)


def t(df):
    return models.StudentT([0.0, 0.0], 1e-4 * EYE, df)


def bs(quantity, kind=("call", "call"), returns="log"):
    return portfolios.BlackScholes(
        spot=[100.0, 100.0], strike=[100.0, 100.0], vol=0.2, rate=0.01, expiry=0.5,
        kind=kind, quantity=quantity, returns=returns,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("model", "book", "kappa"),
    [
        (t(5), portfolios.Linear([1.0, -1.0]), 5),
        (t(5), portfolios.Linear([0.0, 0.0]), math.inf),
        (models.Normal([0.0, 0.0], EYE), bs([-1.0, 1.0]), math.inf),
        # Quadratic: concave directions give nu/2, a PSD gamma is bounded unless delta
        # points into its null space.
        (t(5), portfolios.Quadratic([0.0, 0.0], [[-1.0, 0.0], [0.0, 1.0]]), 2.5),
        (t(5), portfolios.Quadratic([1.0, 1.0], [[1.0, 0.0], [0.0, 1.0]]), math.inf),
        (t(5), portfolios.Quadratic([0.0, 1.0], [[1.0, 0.0], [0.0, 0.0]]), 5),
        # Options on log returns: only a net short call is unbounded, and then without
        # a finite mean for any df; a long call, short put or a hedged call is bounded.
        (t(5), bs([-1.0, 1.0]), 0.0),
        (t(5), bs([1.0, 1.0]), math.inf),
        (t(5), bs([-1.0, -1.0], kind=("put", "put")), math.inf),
        (t(5), bs([-1.0, 1.0], kind=("put", "call")), math.inf),
        (t(5), bs([-1.0, 1.0], returns="simple"), 5),
        (t(5), portfolios.Payoffs([0.0, 0.0], ["call", "put"], [1.0, -1.0]), 5),
        (t(5), portfolios.Payoffs([0.0, 0.0], ["call", "put"], [1.0, 1.0]), math.inf),
        (t(5), portfolios.Custom(lambda r: r.sum(axis=1), 2), None),
    ],
)
def test_loss_tail_index(model, book, kappa):
    assert loss_tail_index(model, book) == kappa


def test_net_short_call_across_positions_on_one_factor():
    book = portfolios.BlackScholes(
        spot=[100.0, 100.0], strike=[90.0, 110.0], vol=0.2, rate=0.0, expiry=1.0,
        kind="call", quantity=[2.0, -1.0], factor=[0, 0], dim=2,
    )  # fmt: skip
    assert loss_tail_index(t(5), book) == math.inf  # net long one call on factor 0
    book = portfolios.BlackScholes(
        spot=[100.0, 100.0], strike=[90.0, 110.0], vol=0.2, rate=0.0, expiry=1.0,
        kind="call", quantity=[1.0, -2.0], factor=[0, 0], dim=2,
    )  # fmt: skip
    assert loss_tail_index(t(5), book) == 0.0


def one_factor_calls(quantity, spot, returns="log"):
    return portfolios.BlackScholes(
        spot=spot, strike=spot, vol=0.2, rate=0.0, expiry=1.0, kind="call",
        quantity=quantity, factor=[0] * len(spot), dim=1, returns=returns,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("quantity", "spot", "returns", "kappa"),
    [
        # Zero net quantity, but long 100 of spot against short 200: unbounded.
        ([1.0, -1.0], [100.0, 200.0], "log", 0.0),
        ([1.0, -1.0], [100.0, 200.0], "simple", 5),
        # Long 200 of spot against short 100: hedged.
        ([2.0, -1.0], [100.0, 200.0], "log", math.inf),
        # Exactly hedged by spot, and hedged up to rounding of the sum.
        ([2.0, -1.0], [100.0, 200.0], "simple", math.inf),
        ([0.1, 0.2, -0.3], [300.0, 300.0, 300.0], "log", math.inf),
        # Absolute returns move every spot by R: quantities net, whatever the spot.
        ([1.0, -1.0], [100.0, 200.0], "absolute", math.inf),
        ([1.0, -2.0], [200.0, 100.0], "absolute", 5),
    ],
)
def test_calls_on_one_factor_net_by_spot(quantity, spot, returns, kappa):
    book = one_factor_calls(quantity, spot, returns)
    assert loss_tail_index(models.StudentT([0.0], [[1e-4]], 5), book) == kappa


def test_unhedged_by_spot_warns_and_loses_like_the_short_leg():
    # The reviewer's case: the simulated loss really is unbounded.
    book = one_factor_calls([1.0, -1.0], [100.0, 200.0])
    heavy = models.StudentT([0.0], [[1e-4]], 5)
    assert run(heavy, book)
    big = mr.simulate_losses(models.Normal([0.0], [[1.0]]), book, 1000, seed=0).max()
    assert big > 1e3  # 100 * (exp(R) - 1) for the largest draws


def run(model, book):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mr.simulate_losses(model, book, 1000, seed=1)
    return [w for w in caught if issubclass(w.category, mr.TailRiskWarning)]


def test_warns_for_infinite_es_and_points_at_the_caller():
    with pytest.warns(mr.TailRiskWarning, match="infinite") as record:
        mr.simulate_losses(t(5), bs([-1.0, 1.0]), 1000, seed=1)
    assert record[0].filename == __file__
    assert "VaR is not affected" in str(record[0].message)


def test_warns_for_infinite_variance_only():
    (w,) = run(models.StudentT([0.0, 0.0], EYE, 1.5), portfolios.Linear([1.0, 1.0]))
    assert "infinite variance" in str(w.message)
    (w,) = run(t(3), portfolios.Quadratic([0.0, 0.0], [[-1.0, 0.0], [0.0, 1.0]]))
    assert "tail index of 1.5" in str(w.message)


@pytest.mark.parametrize(
    ("model", "book"),
    [
        (t(5), bs([1.0, 1.0])),
        (t(5), portfolios.Linear([1.0, 1.0])),
        (t(5), portfolios.Quadratic([0.0, 0.0], [[-1.0, 0.0], [0.0, 1.0]])),  # kappa = 2.5
        (models.Normal([0.0, 0.0], EYE), bs([-1.0, 1.0])),
        (t(5), portfolios.Custom(lambda r: r.sum(axis=1), 2)),
    ],
)
def test_no_warning_in_the_safe_range(model, book):
    assert run(model, book) == []


def test_warning_is_a_user_warning_and_can_be_silenced():
    assert issubclass(mr.TailRiskWarning, UserWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=mr.TailRiskWarning)
        mr.simulate_losses(t(5), bs([-1.0, 1.0]), 1000, seed=1)
