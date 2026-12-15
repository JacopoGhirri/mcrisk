//! Monte Carlo VaR/ES engine. The pure-Rust core has no Python dependency;
//! the bindings in `python.rs` are compiled only with the `python` feature.

pub mod estimate;
pub mod simulate;

#[cfg(feature = "python")]
mod python;
