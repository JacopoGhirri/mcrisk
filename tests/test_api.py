import pytest

import mcrisk
from mcrisk import models, portfolios

PUBLIC = {
    mcrisk: {
        "Estimate",
        "__version__",
        "TailRiskWarning",
        "es",
        "exact_es",
        "exact_var",
        "models",
        "portfolios",
        "simulate_losses",
        "sqrt_time",
        "var",
        "var_es",
    },
    models: {"Bootstrap", "Historical", "Model", "Normal", "StudentT"},
    portfolios: {"BlackScholes", "Custom", "Linear", "Payoffs", "Portfolio", "Quadratic"},
}


@pytest.mark.parametrize("module", PUBLIC, ids=lambda m: m.__name__)
def test_public_names(module):
    assert set(module.__all__) == PUBLIC[module]
    assert len(module.__all__) == len(PUBLIC[module])
    for name in module.__all__:
        assert getattr(module, name) is not None


@pytest.mark.parametrize(
    "name", ["Model", "Normal", "StudentT", "Historical", "Bootstrap", "Linear", "Portfolio"]
)
def test_models_and_portfolios_live_in_their_submodules(name):
    assert not hasattr(mcrisk, name)


def test_version_is_a_string():
    assert isinstance(mcrisk.__version__, str)
