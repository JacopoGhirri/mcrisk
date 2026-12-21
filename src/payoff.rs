//! Payoffs: the map from the return accumulated over the horizon to a loss.
//!
//! Non-linear payoffs are applied once to the accumulated return.

use crate::option::{OptionBook, TerminalBook, option_value};

/// Maps the return accumulated over the horizon to a loss.
///
/// Variants other than `Linear` are evaluated on the accumulated return
/// `R_1 + ... + R_horizon`; `Linear` is additive, so it sums per-period
/// losses instead (the same value, with a fixed arithmetic order).
pub enum Payoff<'a> {
    /// Loss `-weights . R`.
    Linear { weights: &'a [f64] },
    /// Delta-gamma loss `-(delta . R + R' gamma R / 2)`, with `gamma` row-major
    /// `d x d` and symmetric.
    Quadratic { delta: &'a [f64], gamma: &'a [f64] },
    /// Book of European options revalued at the horizon, loss `-sum q (V_h - V_0)`.
    BlackScholes(OptionBook<'a>),
    /// Terminal payoffs on the accumulated return, loss `-sum q (max(+-(R - K), 0) - premium)`.
    Terminal(TerminalBook<'a>),
}

impl Payoff<'_> {
    /// Number of risk factors the payoff expects.
    pub fn dim(&self) -> usize {
        match self {
            Payoff::Linear { weights } => weights.len(),
            Payoff::Quadratic { delta, .. } => delta.len(),
            Payoff::BlackScholes(book) => book.dim,
            Payoff::Terminal(book) => book.dim,
        }
    }

    /// Loss for the accumulated return `r` (length `dim()`).
    // Inlined into each of its loops: a call per scenario costs 5 to 10% of a run.
    #[inline(always)]
    pub fn loss(&self, r: &[f64]) -> f64 {
        match self {
            Payoff::Linear { weights } => -weights.iter().zip(r).map(|(w, x)| w * x).sum::<f64>(),
            Payoff::Quadratic { delta, gamma } => {
                let d = delta.len();
                let mut linear = 0.0;
                let mut quad = 0.0;
                for (i, (di, ri)) in delta.iter().zip(r).enumerate() {
                    linear += di * ri;
                    let row = &gamma[i * d..(i + 1) * d];
                    quad += ri * row.iter().zip(r).map(|(g, rj)| g * rj).sum::<f64>();
                }
                -(linear + 0.5 * quad)
            }
            Payoff::BlackScholes(b) => {
                let mut pnl = 0.0;
                for i in 0..b.factor.len() {
                    let s = b.returns.spot(b.spot[i], r[b.factor[i]]);
                    let tau = (b.expiry[i] - b.elapsed).max(0.0);
                    let v = option_value(b.call[i], s, b.strike[i], b.vol[i], b.rate[i], tau);
                    pnl += b.quantity[i] * (v - b.v0[i]);
                }
                -pnl
            }
            Payoff::Terminal(b) => {
                let mut pnl = 0.0;
                for i in 0..b.factor.len() {
                    let x = r[b.factor[i]] - b.strike[i];
                    let intrinsic = if b.call[i] { x } else { -x }.max(0.0);
                    pnl += b.quantity[i] * (intrinsic - b.premium[i]);
                }
                -pnl
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::option::Returns;
    use crate::option::test_support::bs_book;

    #[test]
    fn quadratic_loss_value() {
        // P&L = 1*0.5 + 2*(-1) + 0.5 * (2*0.25 + 2*1*0.5*(-1) + 3*1) = -1.5 + 1.25
        let gamma = [2.0, 1.0, 1.0, 3.0];
        let q = Payoff::Quadratic {
            delta: &[1.0, 2.0],
            gamma: &gamma,
        };
        assert!((q.loss(&[0.5, -1.0]) - 0.25).abs() < 1e-15);
    }

    #[test]
    fn black_scholes_zero_shock_is_theta() {
        let call = [true, false];
        let v0: Vec<f64> = (0..2)
            .map(|i| {
                let b = bs_book(&[0.0; 2], Returns::Log, 0.0, &call);
                option_value(
                    call[i],
                    b.spot[i],
                    b.strike[i],
                    b.vol[i],
                    b.rate[i],
                    b.expiry[i],
                )
            })
            .collect();
        let b = bs_book(&v0, Returns::Log, 0.1, &call);
        let loss = Payoff::BlackScholes(b).loss(&[0.0, 0.0]);
        let v1 = [
            option_value(true, 100.0, 95.0, 0.2, 0.03, 0.4),
            option_value(false, 50.0, 55.0, 0.3, 0.01, 0.15),
        ];
        let expected = -(2.0 * (v1[0] - v0[0]) - 3.0 * (v1[1] - v0[1]));
        assert!((loss - expected).abs() < 1e-12, "{loss} vs {expected}");
        // Past expiry: intrinsic value (call 100 vs 95; put 50 vs 55).
        let b = bs_book(&v0, Returns::Log, 1.0, &call);
        let loss = Payoff::BlackScholes(b).loss(&[0.0, 0.0]);
        let expected = -(2.0 * (5.0 - v0[0]) - 3.0 * (5.0 - v0[1]));
        assert!((loss - expected).abs() < 1e-12, "{loss} vs {expected}");
    }

    #[test]
    fn far_tail_option_losses_are_finite() {
        // Spot 40000 and x = 700: S0 exp(x) overflows; a put used to give inf * 0.
        for call in [[true, true], [false, false]] {
            let p = Payoff::BlackScholes(OptionBook {
                spot: &[4e4, 4e4],
                strike: &[4e4, 4e4],
                quantity: &[1e3, -1e3],
                ..bs_book(&[0.0; 2], Returns::Log, 0.1, &call)
            });
            for x in [700.0, 1e6, -1e6] {
                let loss = p.loss(&[x, x]);
                assert!(loss.is_finite(), "call {call:?}, x {x}: {loss}");
            }
        }
    }

    #[test]
    fn terminal_loss_value() {
        let b = TerminalBook {
            dim: 2,
            factor: &[1, 0, 1],
            strike: &[0.1, 0.0, -0.2],
            quantity: &[2.0, -1.0, 1.0],
            premium: &[0.05, 0.0, 0.5],
            call: &[true, false, false],
        };
        // call on r1=0.3: 2*(0.2-0.05)=0.3; put on r0=-0.1: -1*(0.1)=-0.1;
        // put on r1 strike -0.2: max(-(0.3+0.2),0)=0 -> 1*(0-0.5)=-0.5.
        let loss = Payoff::Terminal(b).loss(&[-0.1, 0.3]);
        assert!((loss - -(0.3 - 0.1 - 0.5)).abs() < 1e-14, "{loss}");
    }
}
