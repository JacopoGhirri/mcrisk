import dataclasses

import numpy as np
import pytest
from conftest import MU, SIGMA, with_entry

from mcrisk import models

# Model class name -> (location name, matrix name, other required arguments).
KINDS = {"Normal": ("mean", "cov", {}), "StudentT": ("loc", "shape", {"df": 5.0})}


def build(kind, loc=MU, matrix=SIGMA, **extra):
    loc_name, matrix_name, defaults = KINDS[kind]
    return getattr(models, kind)(**{loc_name: loc, matrix_name: matrix} | defaults | extra)


def names(kind):
    loc_name, matrix_name, _ = KINDS[kind]
    return {"loc": loc_name, "matrix": matrix_name}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"loc": [1.0, 2.0]}, r"expected {loc} \(d,\) and {matrix} \(d, d\)"),
        ({"loc": MU[:, None]}, "{loc} must be 1-D"),
        ({"matrix": SIGMA[0]}, "{matrix} must be 2-D"),
        ({"loc": [], "matrix": np.zeros((0, 0))}, "a model needs at least one risk factor"),
        ({"loc": with_entry(MU, 0, np.inf)}, r"{loc}\[0\] = inf"),
        ({"matrix": with_entry(SIGMA, (1, 1), np.nan)}, r"{matrix}\[1, 1\] = nan"),
        ({"matrix": np.diag([1.0, -1.0, 1.0])}, "{matrix} must be positive definite"),
        ({"matrix": SIGMA + np.triu(np.ones((3, 3)), 1)}, "{matrix} must be symmetric"),
        ({"matrix": 1e-12 * (SIGMA + np.triu(np.ones((3, 3)), 1))}, "{matrix} must be symmetric"),
    ],
)
def test_invalid_model(kind, kwargs, message):
    with pytest.raises(ValueError, match=message.format(**names(kind))):
        build(kind, **kwargs)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"loc": MU + 1j}, "{loc} must hold real numbers"),
        ({"loc": [True, False, True]}, "{loc} must hold real numbers"),
        ({"matrix": SIGMA.astype(str)}, "{matrix} must hold real numbers"),
    ],
)
def test_wrong_types(kind, kwargs, message):
    with pytest.raises(TypeError, match=message.format(**names(kind))):
        build(kind, **kwargs)


@pytest.mark.parametrize(
    "df, message",
    [
        (1.0, "df must be > 1"),
        (0.5, "df must be > 1"),
        (-3.0, "df must be > 1"),
        (np.nan, "df must be > 1"),
        (np.inf, "use models.Normal"),
    ],
)
def test_invalid_df(df, message):
    with pytest.raises(ValueError, match=message):
        models.StudentT(MU, SIGMA, df)


@pytest.mark.parametrize("df", [True, "5", None, np.array([5.0])])
def test_df_must_be_a_real_number(df):
    with pytest.raises(TypeError, match="df must be a real number"):
        models.StudentT(MU, SIGMA, df)


@pytest.mark.parametrize("kind", KINDS)
def test_model_is_isolated_from_its_inputs(kind):
    loc_name, matrix_name, _ = KINDS[kind]
    loc, matrix = MU.copy(), SIGMA.copy()
    model = build(kind, loc, matrix)
    loc[0] = matrix[0, 0] = 100.0
    np.testing.assert_array_equal(getattr(model, loc_name), MU)
    np.testing.assert_array_equal(getattr(model, matrix_name), SIGMA)
    for array in (getattr(model, loc_name), getattr(model, matrix_name), model.chol):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(model, loc_name, MU)


@pytest.mark.parametrize("kind", KINDS)
def test_integer_inputs_are_stored_as_floats(kind):
    loc_name, matrix_name, _ = KINDS[kind]
    model = build(kind, [0, 1], [[2, 1], [1, 2]])
    for name in (loc_name, matrix_name, "chol"):
        assert getattr(model, name).dtype == np.float64
    assert model.dim == 2


def test_df_is_stored_as_a_float():
    df = models.StudentT(MU, SIGMA, np.int64(4)).df
    assert df == 4.0
    assert type(df) is float


@pytest.mark.parametrize("kind", KINDS)
def test_nearly_symmetric_matrix_is_symmetrized(kind):
    matrix = SIGMA.copy()
    matrix[0, 1] *= 1 + 1e-12
    model = build(kind, matrix=matrix)
    stored = getattr(model, KINDS[kind][1])
    np.testing.assert_array_equal(stored, stored.T)
    np.testing.assert_allclose(model.chol @ model.chol.T, stored, rtol=1e-14)


@pytest.mark.parametrize("kind", KINDS)
def test_chol_is_the_lower_cholesky_factor(kind):
    model = build(kind)
    np.testing.assert_array_equal(model.chol, np.tril(model.chol))
    np.testing.assert_allclose(model.chol @ model.chol.T, SIGMA, rtol=1e-14)
    assert model.dim == 3
    assert isinstance(model, models.Model)


def test_model_base_class_is_abstract():
    with pytest.raises(TypeError):
        models.Model()
