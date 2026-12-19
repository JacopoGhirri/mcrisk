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

/// A single float `key` (a length-1 array) from the payload.
fn payload_scalar(payload: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    Ok(payload_vector(payload, key, 1)?.as_slice()?[0])
}

/// A float vector `key` of any length from the payload.
fn payload_any<'py>(
    payload: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let item = payload
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("payload is missing {key:?}")))?;
    item.extract()
        .map_err(|_| PyValueError::new_err(format!("payload[{key:?}] must be a float64 1-D array")))
}

/// Per-position arrays of a payload, as owned vectors: `keys` of length `n`,
/// where `n` is the length of `keys[0]`.
fn position_arrays(payload: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Vec<Vec<f64>>> {
    let n = payload_any(payload, keys[0])?.len();
    keys.iter()
        .map(|key| Ok(payload_vector(payload, key, n)?.as_slice()?.to_vec()))
        .collect()
}

/// Factor indices (stored as floats in the payload), each below `d`.
fn factor_indices(payload: &Bound<'_, PyDict>, d: usize) -> PyResult<Vec<usize>> {
    payload_any(payload, "factor")?
        .as_slice()?
        .iter()
        .map(|&f| {
            if f.fract() == 0.0 && f >= 0.0 && f < d as f64 {
                Ok(f as usize)
            } else {
                Err(PyValueError::new_err(format!(
                    "payload[\"factor\"] entries must be integers in [0, {d}), got {f}"
                )))
            }
        })
        .collect()
}

/// Flags (`1.0` for true) of the payload array `key`.
fn call_flags(payload: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<bool>> {
    Ok(payload_any(payload, key)?
        .as_slice()?
        .iter()
        .map(|&v| v != 0.0)
        .collect())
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
/// `payload["delta"]` of shape `(d,)` and `payload["gamma"]` of shape `(d, d)`;
/// `"black_scholes"` with per-position `factor` (indices), `spot`, `strike`,
/// `vol`, `rate`, `expiry`, `quantity`, `call` (1.0 for a call, else a put),
/// plus scalars `returns` (0 log, 1 simple, 2 absolute) and `elapsed` (years to
/// the horizon); `"terminal"` with per-position `factor`, `strike`, `quantity`,
/// `premium`, `call`.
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
    let factor: Vec<usize>;
    let call: Vec<bool>;
    let v0: Vec<f64>;
    let cols: Vec<Vec<f64>>;
    let returns;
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
        "black_scholes" => {
            let a = position_arrays(
                payload,
                &[
                    "spot", "strike", "vol", "rate", "expiry", "quantity", "call", "factor",
                ],
            )?;
            factor = factor_indices(payload, d)?;
            call = call_flags(payload, "call")?;
            returns = match payload_scalar(payload, "returns")? {
                0.0 => simulate::Returns::Log,
                1.0 => simulate::Returns::Simple,
                2.0 => simulate::Returns::Absolute,
                v => {
                    return Err(PyValueError::new_err(format!(
                        "payload[\"returns\"] must be 0, 1 or 2, got {v}"
                    )));
                }
            };
            let elapsed = payload_scalar(payload, "elapsed")?;
            if elapsed.is_nan() || elapsed < 0.0 {
                return Err(PyValueError::new_err("payload[\"elapsed\"] must be >= 0"));
            }
            let valid = |x: &Vec<f64>, ok: fn(f64) -> bool| x.iter().all(|&v| ok(v));
            if !(valid(&a[0], |v| v.is_finite() && v > 0.0)
                && valid(&a[1], |v| v.is_finite() && v > 0.0)
                && valid(&a[2], |v| v.is_finite() && v > 0.0)
                && valid(&a[3], f64::is_finite)
                && valid(&a[4], |v| v.is_finite() && v > 0.0)
                && valid(&a[5], f64::is_finite))
            {
                return Err(PyValueError::new_err(
                    "option spot, strike, vol and expiry must be positive and finite, \
                     rate and quantity finite",
                ));
            }
            v0 = (0..a[0].len())
                .map(|i| {
                    simulate::option_value(call[i], a[0][i], a[1][i], a[2][i], a[3][i], a[4][i])
                })
                .collect();
            cols = a;
            simulate::Payoff::BlackScholes(simulate::OptionBook {
                dim: d,
                factor: &factor,
                spot: &cols[0],
                strike: &cols[1],
                vol: &cols[2],
                rate: &cols[3],
                expiry: &cols[4],
                quantity: &cols[5],
                call: &call,
                v0: &v0,
                returns,
                elapsed,
            })
        }
        "terminal" => {
            let a = position_arrays(
                payload,
                &["strike", "quantity", "premium", "call", "factor"],
            )?;
            factor = factor_indices(payload, d)?;
            call = call_flags(payload, "call")?;
            if !a[..3].iter().all(|x| x.iter().all(|v| v.is_finite())) {
                return Err(PyValueError::new_err(
                    "terminal strike, quantity and premium must be finite",
                ));
            }
            cols = a;
            simulate::Payoff::Terminal(simulate::TerminalBook {
                dim: d,
                factor: &factor,
                strike: &cols[0],
                quantity: &cols[1],
                premium: &cols[2],
                call: &call,
            })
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

/// Returns accumulated over `horizon` periods, shape `(n, d)`: scenarios
/// `start..start + n` of the stream, `start` a multiple of 2^14.
#[pyfunction]
#[pyo3(signature = (mu, chol, df, n, seed, threads=None, horizon=1, start=0))]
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
    start: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mu = mu.as_slice()?;
    let chol = check_model(mu, &chol, df, horizon)?;
    if start % simulate::CHUNK != 0 {
        return Err(PyValueError::new_err(format!(
            "start must be a multiple of {}",
            simulate::CHUNK
        )));
    }
    let d = mu.len();
    let model = simulate::Model {
        mu,
        chol: &chol,
        df,
    };
    let pool = build_pool(threads)?;
    let returns = py.detach(|| {
        pool.install(|| simulate::simulate_returns_from(&model, start, n, horizon, seed))
    });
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
    m.add("SPOT_MAX", simulate::SPOT_MAX)?;
    Ok(())
}
