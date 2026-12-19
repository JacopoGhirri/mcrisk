//! Python bindings. Input validation lives in the Python layer (`mcrisk._validation`);
//! the checks here only turn malformed calls into `ValueError` instead of panics.

use crate::{estimate, simulate};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Validated model arguments shared by the simulation entry points.
fn check_model(
    mu: &[f64],
    chol: &PyReadonlyArray2<'_, f64>,
    df: Option<f64>,
    horizon: usize,
) -> PyResult<Vec<f64>> {
    let d = mu.len();
    if chol.shape() != [d, d] {
        return Err(PyValueError::new_err("expected mu (d,) and chol (d, d)"));
    }
    if df.is_some_and(|df| !(df.is_finite() && df > 0.0)) {
        return Err(PyValueError::new_err("df must be finite and positive"));
    }
    if horizon == 0 {
        return Err(PyValueError::new_err("horizon must be at least 1"));
    }
    Ok(chol.as_array().iter().copied().collect()) // row-major copy
}

fn build_pool(threads: Option<usize>) -> PyResult<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.unwrap_or(0)) // 0 = all cores
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// A float vector `key` of length `d` from the payload.
fn payload_vector<'py>(
    payload: &Bound<'py, PyDict>,
    key: &str,
    d: usize,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let item = payload
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("payload is missing {key:?}")))?;
    let array: PyReadonlyArray1<'py, f64> = item.extract().map_err(|_| {
        PyValueError::new_err(format!("payload[{key:?}] must be a float64 1-D array"))
    })?;
    if array.len() != d {
        return Err(PyValueError::new_err(format!(
            "payload[{key:?}] must have length {d}, got {}",
            array.len()
        )));
    }
    Ok(array)
}

/// A float matrix `key` of shape `(d, d)` from the payload, row-major.
fn payload_matrix<'py>(
    payload: &Bound<'py, PyDict>,
    key: &str,
    d: usize,
) -> PyResult<PyReadonlyArray2<'py, f64>> {
    let item = payload
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("payload is missing {key:?}")))?;
    let array: PyReadonlyArray2<'py, f64> = item.extract().map_err(|_| {
        PyValueError::new_err(format!("payload[{key:?}] must be a float64 2-D array"))
    })?;
    if array.shape() != [d, d] {
        return Err(PyValueError::new_err(format!(
            "payload[{key:?}] must have shape ({d}, {d}), got {:?}",
            array.shape()
        )));
    }
    Ok(array)
}

/// Losses of the payoff `kind` (with arrays in `payload`) under the model.
///
/// Kinds: `"linear"` with `payload["weights"]` of shape `(d,)`; `"quadratic"` with
/// `payload["delta"]` of shape `(d,)` and `payload["gamma"]` of shape `(d, d)`.
#[pyfunction]
#[pyo3(signature = (kind, payload, mu, chol, df, n, seed, threads=None, horizon=1))]
#[allow(clippy::too_many_arguments)]
fn simulate_losses<'py>(
    py: Python<'py>,
    kind: &str,
    payload: &Bound<'py, PyDict>,
    mu: PyReadonlyArray1<'py, f64>,
    chol: PyReadonlyArray2<'py, f64>,
    df: Option<f64>,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mu = mu.as_slice()?;
    let chol = check_model(mu, &chol, df, horizon)?;
    let d = mu.len();
    let model = simulate::Model {
        mu,
        chol: &chol,
        df,
    };
    let weights;
    let delta;
    let gamma;
    let gamma_flat: Vec<f64>;
    let payoff = match kind {
        "linear" => {
            weights = payload_vector(payload, "weights", d)?;
            simulate::Payoff::Linear {
                weights: weights.as_slice()?,
            }
        }
        "quadratic" => {
            delta = payload_vector(payload, "delta", d)?;
            gamma = payload_matrix(payload, "gamma", d)?;
            gamma_flat = gamma.as_array().iter().copied().collect(); // row-major copy
            simulate::Payoff::Quadratic {
                delta: delta.as_slice()?,
                gamma: &gamma_flat,
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown payoff kind {kind:?}"
            )));
        }
    };
    let pool = build_pool(threads)?;
    let losses =
        py.detach(|| pool.install(|| simulate::simulate_losses(&model, &payoff, n, horizon, seed)));
    Ok(losses.into_pyarray(py))
}

/// Returns accumulated over `horizon` periods, shape `(n, d)`.
#[pyfunction]
#[pyo3(signature = (mu, chol, df, n, seed, threads=None, horizon=1))]
#[allow(clippy::too_many_arguments)]
fn simulate_returns<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray1<'py, f64>,
    chol: PyReadonlyArray2<'py, f64>,
    df: Option<f64>,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mu = mu.as_slice()?;
    let chol = check_model(mu, &chol, df, horizon)?;
    let d = mu.len();
    let model = simulate::Model {
        mu,
        chol: &chol,
        df,
    };
    let pool = build_pool(threads)?;
    let returns =
        py.detach(|| pool.install(|| simulate::simulate_returns(&model, n, horizon, seed)));
    returns.into_pyarray(py).reshape([n, d])
}

#[pyfunction]
fn tail_stats(
    py: Python<'_>,
    losses: PyReadonlyArray1<'_, f64>,
    k_lo: usize,
    k: usize,
    k_hi: usize,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let losses = losses.as_slice()?;
    if losses.len() < 2 || !(k_lo <= k && k <= k_hi && k_hi < losses.len()) {
        return Err(PyValueError::new_err(
            "need at least 2 losses and ranks k_lo <= k <= k_hi < len(losses)",
        ));
    }
    Ok(py.detach(|| estimate::tail_stats(losses, k_lo, k, k_hi)))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate_losses, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_returns, m)?)?;
    m.add_function(wrap_pyfunction!(tail_stats, m)?)?;
    Ok(())
}
