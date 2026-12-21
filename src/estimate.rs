//! Tail statistics needed for VaR/ES estimates and their confidence intervals.

/// The result of [`tail_stats`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TailStats {
    /// Order statistic at rank `k_lo`.
    pub q_lo: f64,
    /// Order statistic at rank `k`.
    pub q: f64,
    /// Order statistic at rank `k_hi`.
    pub q_hi: f64,
    /// Sample mean of the excess `max(L - q, 0)`.
    pub excess_mean: f64,
    /// Sample variance of the excess `max(L - q, 0)`.
    pub excess_var: f64,
}

/// Order statistics at 0-based ranks `k_lo <= k <= k_hi`, plus the sample mean
/// and variance of the excess `max(L - q, 0)` over `q = L_(k)`.
///
/// Runs in O(n) by selection.
pub fn tail_stats(losses: &[f64], k_lo: usize, k: usize, k_hi: usize) -> TailStats {
    assert!(
        k_lo <= k && k <= k_hi && k_hi < losses.len(),
        "invalid ranks"
    );
    let mut v = losses.to_vec();
    let (below, &mut q, above) = v.select_nth_unstable_by(k, f64::total_cmp);
    let q_lo = if k_lo < k {
        *below.select_nth_unstable_by(k_lo, f64::total_cmp).1
    } else {
        q
    };
    let q_hi = if k_hi > k {
        *above.select_nth_unstable_by(k_hi - k - 1, f64::total_cmp).1
    } else {
        q
    };

    let n = losses.len() as f64;
    let excess = || losses.iter().map(|&x| (x - q).max(0.0));
    let excess_mean = excess().sum::<f64>() / n;
    let excess_var = excess().map(|e| (e - excess_mean).powi(2)).sum::<f64>() / (n - 1.0);
    TailStats {
        q_lo,
        q,
        q_hi,
        excess_mean,
        excess_var,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_stats_and_excess() {
        let x: Vec<f64> = (0..10).rev().map(f64::from).collect(); // 9, 8, ..., 0
        let s = tail_stats(&x, 2, 7, 9);
        assert_eq!((s.q_lo, s.q, s.q_hi), (2.0, 7.0, 9.0));
        assert_eq!(s.excess_mean, (1.0 + 2.0) / 10.0); // excess over 7: only 8 and 9
    }
}
