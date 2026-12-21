//! Monte Carlo VaR/ES engine. The pure-Rust core has no Python dependency;
//! the bindings in `python.rs` are compiled only with the `python` feature.

pub mod estimate;
mod option;
mod payoff;
mod sampler;
pub mod simulate;

#[cfg(feature = "python")]
mod python;
