"""Seeded output pinned bit for bit, captured before the engine was split into Model/Payoff.

Any change to the RNG streams, the draw order or the arithmetic order of the
linear path shows up here. Values are float.hex() strings, compared exactly.
"""

import numpy as np
import pytest
from conftest import MU, SIGMA, WEIGHTS

from mcrisk import models, portfolios, simulate_losses

N = 40_000
SEED = 11

# (model, horizon, first four losses, sum, last loss, 100th largest)
CASES = [
    (
        "normal",
        1,
        [
            "0x1.64c95e02f3922p-1",
            "-0x1.979c5fc5cb7f7p-1",
            "-0x1.6fd7bc9899250p-1",
            "-0x1.650c3d553f1fep-2",
        ],
        "0x1.f6a970a6012eap+7",
        "-0x1.17fbbcf88bbf7p-2",
        "0x1.982cd731e1b6fp+0",
    ),
    (
        "normal",
        5,
        [
            "0x1.95f9a6c8a6527p+0",
            "-0x1.c0a5a88f5d933p+0",
            "-0x1.942f5c1b0e9c2p+0",
            "-0x1.810a4e3b03c70p-1",
        ],
        "0x1.a0e43737d2f50p+10",
        "-0x1.2ae12ba33b8cap-1",
        "0x1.cbe43b8d24906p+1",
    ),
    (
        "t",
        1,
        [
            "0x1.6cf0f8e8af244p-1",
            "0x1.552ff39d21714p-2",
            "-0x1.27b43aad6d006p-1",
            "0x1.d5045abdaca88p-2",
        ],
        "0x1.4786bb034e649p+5",
        "0x1.305c6cb574e14p-4",
        "0x1.612cc943e61cap+1",
    ),
    (
        "t",
        5,
        [
            "0x1.8bbe443e66730p+0",
            "0x1.c1fb9f02cd99ap+0",
            "0x1.ea3d2552f6ea9p-3",
            "-0x1.5b8c3dd5944afp+1",
        ],
        "0x1.c210c0233fdb4p+10",
        "-0x1.cd7fac1e2878dp+0",
        "0x1.45c5112b1aca0p+2",
    ),
]


def _model(name):
    return models.Normal(MU, SIGMA) if name == "normal" else models.StudentT(MU, SIGMA, 5.0)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("name, horizon, first, total, last, hundredth", CASES)
def test_linear_losses_match_pre_refactor_values(
    name, horizon, first, total, last, hundredth, threads
):
    book = portfolios.Linear(WEIGHTS)
    losses = simulate_losses(_model(name), book, N, seed=SEED, threads=threads, horizon=horizon)
    assert [float(x).hex() for x in losses[:4]] == first
    assert float(losses.sum()).hex() == total
    assert float(losses[-1]).hex() == last
    assert float(np.sort(losses)[-100]).hex() == hundredth


def test_two_factor_book_matches_pre_refactor_values():
    first = [
        "-0x1.ded986b85d060p-3",
        "0x1.742bfd055d1a4p-4",
        "-0x1.f17030d3ef500p-9",
        "0x1.e2ea1ed8ff973p-2",
    ]
    model = models.Normal(MU[:2], SIGMA[:2, :2])
    losses = simulate_losses(model, portfolios.Linear(WEIGHTS[:2]), 20_000, seed=3, horizon=3)
    assert [float(x).hex() for x in losses[:4]] == first
    assert float(losses.sum()).hex() == "0x1.3fb432bd32288p+2"
