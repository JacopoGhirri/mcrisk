//! Python bindings. Input validation lives in the Python layer (`mcrisk._validation`);
//! the checks here only turn malformed calls into `ValueError` instead of panics.

use crate::{estimate, simulate};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (weights, mu, chol, df, n, seed, threads=None, horizon=1))]
#[allow(clippy::too_many_arguments)]
fn simulate_losses<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray1<'py, f64>,
    mu: PyReadonlyArray1<'py, f64>,
    chol: PyReadonlyArray2<'py, f64>,
    df: Option<f64>,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (weights, mu) = (weights.as_slice()?, mu.as_slice()?);
    let d = mu.len();
    if weights.len() != d || chol.shape() != [d, d] {
        return Err(PyValueError::new_err(
            "expected weights (d,), mu (d,) and chol (d, d)",
        ));
    }
    if df.is_some_and(|df| !(df.is_finite() && df > 0.0)) {
        return Err(PyValueError::new_err("df must be finite and positive"));
    }
    if horizon == 0 {
        return Err(PyValueError::new_err("horizon must be at least 1"));
    }
    let chol = chol.as_array().iter().copied().collect::<Vec<_>>(); // row-major copy
    let portfolio = simulate::Portfolio {
        weights,
        mu,
        chol: &chol,
        df,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.unwrap_or(0)) // 0 = all cores
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let losses =
        py.detach(|| pool.install(|| simulate::simulate_losses(&portfolio, n, horizon, seed)));
    Ok(losses.into_pyarray(py))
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
    m.add_function(wrap_pyfunction!(tail_stats, m)?)?;
    Ok(())
}
