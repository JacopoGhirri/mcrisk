//! Black-Scholes pricing and the map from accumulated returns to spots.
//!
//! The books hold the positions of the non-linear payoffs (see [`Payoff`](crate::payoff::Payoff)).

/// How the accumulated return `x` of a factor maps to the spot at the horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Returns {
    /// `S0 exp(x)`.
    Log,
    /// `max(S0 (1 + x), 0)`.
    Simple,
    /// `max(S0 + x, 0)`.
    Absolute,
}

/// The largest spot a far-tail draw can move an underlying to (or its current
/// spot, if larger). Far enough below `f64::MAX` that `quantity * value` stays
/// finite for any realistic quantity, so far-tail draws give finite losses.
pub const SPOT_MAX: f64 = 1e250;

impl Returns {
    /// The spot at the horizon, in `[0, max(SPOT_MAX, s0)]`. `s0 > 0`.
    pub(crate) fn spot(self, s0: f64, x: f64) -> f64 {
        let cap = SPOT_MAX.max(s0);
        let s = match self {
            // The exponent is capped first so that S0 exp(x) rarely overflows; an
            // overflow left (S0 tiny, x > 709) is inf, which the clamp maps to cap.
            Returns::Log => s0 * x.min((cap / s0).ln()).exp(),
            Returns::Simple => s0 * (1.0 + x),
            Returns::Absolute => s0 + x,
        };
        s.clamp(0.0, cap)
    }
}

/// Black-Scholes European options, position `i` on factor `factor[i]`.
///
/// All slices have one entry per position. `v0` is the current value of each
/// position's option (see [`option_value`]). `elapsed` is the time between now
/// and the horizon, in years; the remaining expiry is `max(expiry - elapsed, 0)`,
/// and a position with none left is worth its intrinsic value.
pub struct OptionBook<'a> {
    /// Number of risk factors the payoff expects.
    pub dim: usize,
    pub factor: &'a [usize],
    pub spot: &'a [f64],
    pub strike: &'a [f64],
    pub vol: &'a [f64],
    pub rate: &'a [f64],
    pub expiry: &'a [f64],
    pub quantity: &'a [f64],
    pub call: &'a [bool],
    pub v0: &'a [f64],
    pub returns: Returns,
    pub elapsed: f64,
}

/// Terminal call/put payoffs on the accumulated return of `factor[i]`.
pub struct TerminalBook<'a> {
    /// Number of risk factors the payoff expects.
    pub dim: usize,
    pub factor: &'a [usize],
    pub strike: &'a [f64],
    pub quantity: &'a [f64],
    pub premium: &'a [f64],
    pub call: &'a [bool],
}

/// Standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Black-Scholes value of a European option with `tau` years left; the
/// intrinsic value when `tau <= 0`. `spot >= 0` (zero is allowed).
pub fn option_value(call: bool, spot: f64, strike: f64, vol: f64, rate: f64, tau: f64) -> f64 {
    if tau <= 0.0 {
        return if call {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        };
    }
    let sd = vol * tau.sqrt();
    let d1 = ((spot / strike).ln() + (rate + 0.5 * vol * vol) * tau) / sd;
    let d2 = d1 - sd;
    let disc = strike * (-rate * tau).exp();
    if call {
        spot * norm_cdf(d1) - disc * norm_cdf(d2)
    } else {
        disc * norm_cdf(-d2) - spot * norm_cdf(-d1)
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub(crate) fn bs_book<'a>(
        v0: &'a [f64],
        returns: Returns,
        elapsed: f64,
        call: &'a [bool],
    ) -> OptionBook<'a> {
        OptionBook {
            dim: 2,
            factor: &[0, 1],
            spot: &[100.0, 50.0],
            strike: &[95.0, 55.0],
            vol: &[0.2, 0.3],
            rate: &[0.03, 0.01],
            expiry: &[0.5, 0.25],
            quantity: &[2.0, -3.0],
            call,
            v0,
            returns,
            elapsed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_cdf_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-16);
        assert!((norm_cdf(1.0) - 0.841_344_746_068_542_9).abs() < 1e-15);
        assert!((norm_cdf(-8.0) - 6.220_960_574_271_785e-16).abs() < 1e-28);
        assert_eq!(norm_cdf(-40.0), 0.0);
        assert_eq!(norm_cdf(40.0), 1.0);
    }

    #[test]
    fn option_value_known_price_and_parity() {
        // Hull: S=42, K=40, r=10%, vol=20%, T=0.5: call 4.759422, put 0.808599.
        let c = option_value(true, 42.0, 40.0, 0.2, 0.1, 0.5);
        let p = option_value(false, 42.0, 40.0, 0.2, 0.1, 0.5);
        assert!((c - 4.759_422_392_871_532).abs() < 1e-9, "{c}");
        assert!((p - 0.808_599_372_900_087).abs() < 1e-9, "{p}");
        assert!((c - p - (42.0 - 40.0 * (-0.05f64).exp())).abs() < 1e-12);
        // Intrinsic at expiry, and a worthless spot.
        assert_eq!(option_value(true, 50.0, 40.0, 0.2, 0.1, 0.0), 10.0);
        assert_eq!(option_value(false, 50.0, 40.0, 0.2, 0.1, -1.0), 0.0);
        assert_eq!(option_value(true, 0.0, 40.0, 0.2, 0.1, 0.5), 0.0);
        let put = option_value(false, 0.0, 40.0, 0.2, 0.1, 0.5);
        assert!((put - 40.0 * (-0.05f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn spot_conventions() {
        assert!((Returns::Log.spot(100.0, 0.1) - 100.0 * 0.1f64.exp()).abs() < 1e-12);
        assert!((Returns::Simple.spot(100.0, 0.1) - 110.0).abs() < 1e-12);
        assert_eq!(Returns::Simple.spot(100.0, -2.0), 0.0);
        assert_eq!(Returns::Absolute.spot(100.0, -150.0), 0.0);
        assert_eq!(Returns::Log.spot(100.0, 1e6), SPOT_MAX);
        assert_eq!(Returns::Log.spot(1e-300, 1e6), SPOT_MAX);
        assert_eq!(Returns::Simple.spot(100.0, 1e300), SPOT_MAX);
        assert_eq!(Returns::Absolute.spot(100.0, f64::MAX), SPOT_MAX);
        // A current spot above the cap is never moved down by a rise.
        assert_eq!(Returns::Log.spot(1e300, 5.0), 1e300);
        assert_eq!(Returns::Log.spot(1e300, 0.0), 1e300);
    }
}
