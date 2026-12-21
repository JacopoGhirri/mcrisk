//! Monte Carlo simulation of portfolio losses and returns.
//!
//! The portfolio loss over one period is `-w . R`; over `horizon` periods it is
//! `-w . (R_1 + ... + R_horizon)`, with independent draws for each period.
//! Both models share the chunk and stream scheme and the payoffs; the parallel
//! drivers are here, the models in the `sampler` module and the payoffs in the
//! `payoff` module.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

pub use crate::option::{OptionBook, Returns, SPOT_MAX, TerminalBook, norm_cdf, option_value};
pub use crate::payoff::Payoff;
pub use crate::sampler::{Bootstrap, Model};
use crate::sampler::{BootstrapSampler, PathSampler, Sampler};

/// Scenarios per RNG stream. Fixed so results do not depend on the thread count.
pub const CHUNK: usize = 1 << 14;

pub(crate) fn chunk_rng(seed: u64, stream: usize) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(stream as u64);
    rng
}

/// Simulate `n` losses of `payoff` under `model` over `horizon` periods (at least 1).
///
/// Chunk `i` draws from ChaCha stream `i` of `seed`. Each scenario draws its
/// periods in turn, so `horizon = 1` gives the one-period losses.
pub fn simulate_losses(
    model: &Model,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    assert_eq!(
        model.dim(),
        payoff.dim(),
        "model and payoff dimensions differ"
    );
    losses_with(|| Sampler::new(model), payoff, n, horizon, seed, false)
}

/// Simulate `n` losses of `payoff` under the bootstrap `model` over `horizon`
/// periods (at least 1), with the chunk and stream scheme of [`simulate_losses`].
pub fn bootstrap_losses(
    model: &Bootstrap,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    check_bootstrap(model);
    assert_eq!(
        model.dim,
        payoff.dim(),
        "model and payoff dimensions differ"
    );
    let Payoff::Linear { weights } = payoff else {
        return losses_with(
            || BootstrapSampler::new(model),
            payoff,
            n,
            horizon,
            seed,
            false,
        );
    };
    // A linear P&L is additive: bootstrap the P&L of the rows, a one-factor history
    // with weight 1, so that the cost per period does not depend on `dim`.
    let pnl: Vec<f64> = model
        .history
        .chunks(model.dim)
        .map(|row| weights.iter().zip(row).map(|(w, r)| w * r).sum())
        .collect();
    let model = Bootstrap {
        history: &pnl,
        dim: 1,
        block: model.block,
    };
    let payoff = Payoff::Linear { weights: &[1.0] };
    losses_with(
        || BootstrapSampler::new(&model),
        &payoff,
        n,
        horizon,
        seed,
        false,
    )
}

fn check_bootstrap(model: &Bootstrap) {
    assert!(
        model.dim >= 1 && model.history.len() % model.dim == 0,
        "history must be rows x dim"
    );
    assert!(
        (1..=model.rows()).contains(&model.block),
        "block must be from 1 to the number of rows"
    );
}

/// Losses of `payoff` on the paths of `sampler` (one sampler per chunk).
///
/// `accumulate` forces the general path for a linear payoff.
fn losses_with<S: PathSampler>(
    sampler: impl Fn() -> S + Sync,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
    accumulate: bool,
) -> Vec<f64> {
    assert!(horizon >= 1, "horizon must be at least 1");
    let mut losses = vec![0.0; n];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(stream, chunk)| {
            let mut rng = chunk_rng(seed, stream);
            let mut sampler = sampler();
            match payoff {
                Payoff::Linear { weights } if !accumulate => {
                    fill_linear(&mut sampler, weights, chunk, horizon, &mut rng)
                }
                _ => fill_accumulated(&mut sampler, payoff, chunk, horizon, &mut rng),
            }
        });
    losses
}

/// The loss of `payoff` for each row of the accumulated `returns`, row-major
/// `n x d` with `d = payoff.dim()` at least 1.
pub fn payoff_losses(payoff: &Payoff, returns: &[f64]) -> Vec<f64> {
    let d = payoff.dim();
    assert!(d >= 1 && returns.len() % d == 0, "returns must be n x d");
    let mut losses = vec![0.0; returns.len() / d];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(i, chunk)| {
            let rows = returns[i * CHUNK * d..].chunks_exact(d);
            chunk
                .iter_mut()
                .zip(rows)
                .for_each(|(loss, r)| *loss = payoff.loss(r));
        });
    losses
}

/// Linear losses, summed period by period (no accumulated-return buffer).
fn fill_linear<S: PathSampler>(
    sampler: &mut S,
    weights: &[f64],
    out: &mut [f64],
    horizon: usize,
    rng: &mut ChaCha8Rng,
) {
    let mut ret = vec![0.0; weights.len()];
    for loss in out {
        sampler.start_path();
        let mut pnl = 0.0;
        for _ in 0..horizon {
            sampler.period(rng, &mut ret);
            for (w, r) in weights.iter().zip(&ret) {
                pnl += w * r;
            }
        }
        *loss = -pnl;
    }
}

/// General path: accumulate the return over the horizon, then apply the payoff once.
fn fill_accumulated<S: PathSampler>(
    sampler: &mut S,
    payoff: &Payoff,
    out: &mut [f64],
    horizon: usize,
    rng: &mut ChaCha8Rng,
) {
    let d = payoff.dim();
    let mut ret = vec![0.0; d];
    let mut acc = vec![0.0; d];
    for loss in out {
        sampler.start_path();
        acc.iter_mut().for_each(|a| *a = 0.0);
        for _ in 0..horizon {
            sampler.period(rng, &mut ret);
            acc.iter_mut().zip(&ret).for_each(|(a, r)| *a += r);
        }
        *loss = payoff.loss(&acc);
    }
}

/// Simulate `n` accumulated returns over `horizon` periods, row-major `n x d`.
///
/// Same chunk and stream scheme as [`simulate_losses`], so a seed gives the
/// same returns whatever the thread count.
pub fn simulate_returns(model: &Model, n: usize, horizon: usize, seed: u64) -> Vec<f64> {
    simulate_returns_from(model, 0, n, horizon, seed)
}

/// Scenarios `start..start + n` of [`simulate_returns`], row-major `n x d`.
///
/// `start` must be a multiple of the chunk size (2^14 scenarios), so the
/// result equals the matching rows of `simulate_returns` for any larger `n`.
pub fn simulate_returns_from(
    model: &Model,
    start: usize,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    returns_with(|| Sampler::new(model), model.dim(), start, n, horizon, seed)
}

/// Scenarios `start..start + n` of the returns accumulated over `horizon` periods
/// under the bootstrap `model`, row-major `n x dim`.
///
/// The draws are those of [`bootstrap_losses`] for the same seed; `start` is as in
/// [`simulate_returns_from`].
pub fn bootstrap_returns_from(
    model: &Bootstrap,
    start: usize,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    check_bootstrap(model);
    returns_with(
        || BootstrapSampler::new(model),
        model.dim,
        start,
        n,
        horizon,
        seed,
    )
}

/// Accumulated `d`-factor returns on the paths of `sampler` (one sampler per chunk).
fn returns_with<S: PathSampler>(
    sampler: impl Fn() -> S + Sync,
    d: usize,
    start: usize,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    assert!(horizon >= 1, "horizon must be at least 1");
    assert!(start % CHUNK == 0, "start must be a multiple of {CHUNK}");
    let first = start / CHUNK;
    let mut out = vec![0.0; n.checked_mul(d).expect("n x d overflows")];
    if d == 0 {
        return out;
    }
    out.par_chunks_mut(CHUNK * d)
        .enumerate()
        .for_each(|(i, chunk)| {
            let mut rng = chunk_rng(seed, first + i);
            let mut sampler = sampler();
            let mut ret = vec![0.0; d];
            for row in chunk.chunks_mut(d) {
                sampler.start_path();
                for _ in 0..horizon {
                    sampler.period(&mut rng, &mut ret);
                    row.iter_mut().zip(&ret).for_each(|(a, r)| *a += r);
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::option::test_support::bs_book;
    use crate::sampler::test_support::{boot, visited};

    fn model(df: Option<f64>) -> Model<'static> {
        // Two assets, Sigma = [[1, 0.5], [0.5, 1]]: L = [[1, 0], [0.5, sqrt(0.75)]].
        const CHOL: [f64; 4] = [1.0, 0.0, 0.5, 0.866_025_403_784_438_6];
        Model {
            mu: &[0.1, -0.1],
            chol: &CHOL,
            df,
        }
    }

    const W: Payoff<'static> = Payoff::Linear {
        weights: &[1.0, 1.0],
    };

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    fn run(p: &Model, horizon: usize, threads: usize) -> Vec<f64> {
        pool(threads).install(|| simulate_losses(p, &W, 100_000, horizon, 7))
    }

    fn mean_and_variance(x: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        (mean, var)
    }

    #[test]
    fn reproducible_across_thread_counts() {
        let p = model(Some(5.0));
        assert_eq!(run(&p, 1, 1), run(&p, 1, 4));
        assert_eq!(run(&p, 5, 1), run(&p, 5, 4));
    }

    #[test]
    fn gaussian_moments() {
        // Loss = -(z1 + 0.5 z1 + 0.866 z2) has mean 0 and variance w' Sigma w = 3.
        let (mean, var) = mean_and_variance(&run(&model(None), 1, 4));
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 3.0).abs() < 0.05, "var {var}");
    }

    #[test]
    fn multi_period_moments() {
        // Independent periods add up: variance 5 * 3 (Gaussian), 5 * 3 * df / (df - 2) (t).
        let (mean, var) = mean_and_variance(&run(&model(None), 5, 4));
        assert!(mean.abs() < 0.07, "mean {mean}");
        assert!((var - 15.0).abs() < 0.25, "var {var}");
        let (mean, var) = mean_and_variance(&run(&model(Some(5.0)), 5, 4));
        assert!(mean.abs() < 0.09, "mean {mean}");
        assert!((var - 25.0).abs() < 0.8, "var {var}");
    }

    #[test]
    fn accumulated_path_matches_linear_path() {
        // Same draws, different summation order: equal up to rounding.
        for df in [None, Some(5.0)] {
            for horizon in [1, 5] {
                let m = model(df);
                let fast = losses_with(|| Sampler::new(&m), &W, 50_000, horizon, 7, false);
                let slow = losses_with(|| Sampler::new(&m), &W, 50_000, horizon, 7, true);
                for (a, b) in fast.iter().zip(&slow) {
                    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn returns_are_reproducible_and_have_the_right_moments() {
        let m = model(None);
        let run = |threads| pool(threads).install(|| simulate_returns(&m, 100_000, 5, 7));
        let r = run(1);
        assert_eq!(r, run(4));
        assert_eq!(r.len(), 200_000);
        // Per factor: mean 5 mu, variance 5.
        let col0: Vec<f64> = r.chunks(2).map(|row| row[0]).collect();
        let (mean, var) = mean_and_variance(&col0);
        assert!((mean - 0.5).abs() < 0.03, "mean {mean}");
        assert!((var - 5.0).abs() < 0.1, "var {var}");
    }

    #[test]
    fn quadratic_with_zero_gamma_matches_linear() {
        let gamma = [0.0; 4];
        let q = Payoff::Quadratic {
            delta: &[1.0, 1.0],
            gamma: &gamma,
        };
        for df in [None, Some(5.0)] {
            for horizon in [1, 5] {
                let m = model(df);
                let lin = losses_with(|| Sampler::new(&m), &W, 50_000, horizon, 7, true);
                let quad = simulate_losses(&m, &q, 50_000, horizon, 7);
                for (a, b) in lin.iter().zip(&quad) {
                    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn quadratic_gaussian_moments() {
        // R ~ N(mu, Sigma): E[loss] = -(delta.mu + mu'G mu / 2 + tr(G S) / 2).
        let gamma = [2.0, 0.5, 0.5, -1.0];
        let delta = [1.0, -2.0];
        let q = Payoff::Quadratic {
            delta: &delta,
            gamma: &gamma,
        };
        let (mu, s) = ([0.1, -0.1], [1.0, 0.5, 0.5, 1.0]);
        let gm = [
            gamma[0] * mu[0] + gamma[1] * mu[1],
            gamma[2] * mu[0] + gamma[3] * mu[1],
        ];
        let tr: f64 = (0..2)
            .map(|i| (0..2).map(|j| gamma[i * 2 + j] * s[j * 2 + i]).sum::<f64>())
            .sum();
        let expected = -(delta[0] * mu[0]
            + delta[1] * mu[1]
            + 0.5 * (mu[0] * gm[0] + mu[1] * gm[1])
            + 0.5 * tr);
        let losses = pool(4).install(|| simulate_losses(&model(None), &q, 400_000, 1, 3));
        let (mean, _) = mean_and_variance(&losses);
        assert!((mean - expected).abs() < 0.02, "{mean} vs {expected}");
        let a = pool(1).install(|| simulate_losses(&model(None), &q, 100_000, 3, 3));
        let b = pool(4).install(|| simulate_losses(&model(None), &q, 100_000, 3, 3));
        assert_eq!(a, b);
    }

    #[test]
    fn returns_agree_with_losses() {
        // Linear loss -(w . R) from the returns matches the simulated loss.
        let m = model(Some(5.0));
        let r = simulate_returns(&m, 20_000, 3, 9);
        let l = simulate_losses(&m, &W, 20_000, 3, 9);
        for (row, loss) in r.chunks(2).zip(&l) {
            assert!((W.loss(row) - loss).abs() < 1e-12);
        }
    }

    #[test]
    fn option_payoffs_are_reproducible_across_threads() {
        let call = [true, false];
        let v0 = [4.0, 2.0];
        let b = bs_book(&v0, Returns::Simple, 0.01, &call);
        let p = Payoff::BlackScholes(b);
        let m = model(Some(5.0));
        let a = pool(1).install(|| simulate_losses(&m, &p, 50_000, 3, 5));
        let c = pool(4).install(|| simulate_losses(&m, &p, 50_000, 3, 5));
        assert_eq!(a, c);
    }

    #[test]
    fn returns_from_an_offset_match_the_full_run() {
        let m = model(Some(5.0));
        let full = simulate_returns(&m, 3 * CHUNK + 5, 2, 11);
        let tail = simulate_returns_from(&m, 2 * CHUNK, CHUNK + 5, 2, 11);
        assert_eq!(&full[2 * CHUNK * 2..], &tail[..]);
    }

    // Rows of a one-factor history whose sums tell which rows were visited.
    const CODES: [f64; 5] = [1.0, 10.0, 100.0, 1000.0, 10_000.0];

    /// A history of `t` rows on two factors with no structure across rows or columns.
    fn two_factor_history(t: usize) -> Vec<f64> {
        (0..2 * t)
            .map(|i| ((i * i * 7 + 3 * i) % 101) as f64 / 101.0 - 0.4)
            .collect()
    }

    #[test]
    fn bootstrap_support_and_frequencies() {
        // Each choice of block starts is equally likely, and nothing else comes out.
        let n = 200_000;
        for (block, horizon) in [(1usize, 1usize), (1, 2), (2, 1), (2, 3), (3, 3), (5, 6)] {
            let mut starts = vec![vec![]];
            for _ in 0..horizon.div_ceil(block) {
                starts = starts
                    .into_iter()
                    .flat_map(|s: Vec<usize>| (0..5).map(move |i| [&s[..], &[i]].concat()))
                    .collect();
            }
            let mut law = std::collections::BTreeMap::new();
            for s in &starts {
                let sum: f64 = visited(s, 5, block, horizon)
                    .iter()
                    .map(|&i| CODES[i])
                    .sum();
                law.entry(sum as u64).or_insert((0.0, 0.0)).0 += n as f64 / starts.len() as f64;
            }
            for r in bootstrap_returns_from(&boot(&CODES, 1, block), 0, n, horizon, 7) {
                law.get_mut(&(r as u64)).expect("an impossible sum").1 += 1.0;
            }
            // Within 5 standard deviations of the exact frequency.
            for (sum, (expected, observed)) in law {
                assert!(
                    (observed - expected).abs() < 5.0 * f64::sqrt(expected),
                    "block {block}, horizon {horizon}, sum {sum}: {observed} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn bootstrap_of_the_whole_history_is_constant() {
        let b = boot(&CODES, 1, 5);
        let returns = bootstrap_returns_from(&b, 0, 1000, 10, 7);
        assert_eq!(returns, vec![22_222.0; 1000]);
        let w = Payoff::Linear { weights: &[-1.0] };
        assert_eq!(bootstrap_losses(&b, &w, 1000, 10, 7), returns);
    }

    #[test]
    fn bootstrap_is_reproducible_across_thread_counts() {
        let rows = two_factor_history(30);
        let b = boot(&rows, 2, 4);
        let gamma = [2.0, 1.0, 1.0, 3.0];
        let q = Payoff::Quadratic {
            delta: &[1.0, 2.0],
            gamma: &gamma,
        };
        let n = 3 * CHUNK + 5;
        let run = |threads: usize| {
            pool(threads).install(|| {
                [
                    bootstrap_losses(&b, &W, n, 6, 7),
                    bootstrap_losses(&b, &q, n, 6, 7),
                    bootstrap_returns_from(&b, 0, n, 6, 7),
                ]
            })
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn bootstrap_linear_path_matches_accumulated_path() {
        let rows = two_factor_history(30);
        let n = CHUNK + 100;
        for (block, horizon) in [(1, 1), (1, 5), (4, 3), (4, 6), (30, 70)] {
            let b = boot(&rows, 2, block);
            let p = Payoff::Linear {
                weights: &[1.5, -0.7],
            };
            let fast = bootstrap_losses(&b, &p, n, horizon, 7);
            let slow = losses_with(|| BootstrapSampler::new(&b), &p, n, horizon, 7, true);
            let returns = bootstrap_returns_from(&b, 0, n, horizon, 7);
            assert_eq!(payoff_losses(&p, &returns), slow);
            for (a, b) in fast.iter().zip(&slow) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn bootstrap_returns_from_an_offset_match_the_full_run() {
        let rows = two_factor_history(30);
        let b = boot(&rows, 2, 4);
        let full = bootstrap_returns_from(&b, 0, 3 * CHUNK + 5, 6, 11);
        let tail = bootstrap_returns_from(&b, 2 * CHUNK, CHUNK + 5, 6, 11);
        assert_eq!(&full[2 * CHUNK * 2..], &tail[..]);
    }

    #[test]
    fn payoff_losses_apply_the_payoff_to_each_row() {
        let n = 3 * CHUNK + 5;
        let returns = simulate_returns(&model(Some(5.0)), n, 3, 9);
        let gamma = [2.0, 1.0, 1.0, 3.0];
        let q = Payoff::Quadratic {
            delta: &[1.0, 2.0],
            gamma: &gamma,
        };
        let expected: Vec<f64> = returns.chunks(2).map(|r| q.loss(r)).collect();
        for threads in [1, 4] {
            let losses = pool(threads).install(|| payoff_losses(&q, &returns));
            assert_eq!(losses, expected);
        }
        assert_eq!(expected, simulate_losses(&model(Some(5.0)), &q, n, 3, 9));
        assert!(payoff_losses(&q, &[]).is_empty());
    }

    #[test]
    fn no_scenarios_give_no_output() {
        let b = boot(&CODES, 1, 2);
        let w = Payoff::Linear { weights: &[1.0] };
        assert!(bootstrap_losses(&b, &w, 0, 3, 7).is_empty());
        assert!(bootstrap_returns_from(&b, 0, 0, 3, 7).is_empty());
    }
}
