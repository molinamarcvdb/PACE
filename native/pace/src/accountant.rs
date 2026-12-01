//! Per-client Rényi accountant at one fixed integer order alpha.
//!
//! Each release charges every buffered client the RDP of the Poisson-subsampled
//! Gaussian mechanism at sampling rate q and noise multiplier sigma (Mironov,
//! Talwar and Zhang 2019, integer-order bound). A fixed order chosen before
//! execution makes this a valid privacy filter (Feldman and Zrnic 2021).
//! Ledgers are integers in units of 1e-12 nats, with every charge rounded up,
//! so all members agree bit for bit and the accountant stays conservative.
//! The RDP-to-DP conversion is Mironov's, or, with `improved_conversion`, the
//! tighter one of Canonne, Kamath and Steinke (2020), valid for any pair of
//! distributions at order alpha and so for the filter's output.

use serde::{Deserialize, Serialize};

pub const UNIT: f64 = 1e-12;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct AccountantConfig {
    pub alpha: u32,
    pub sampling_rate: f64,
    pub epsilon_max: f64,
    pub delta: f64,
    /// Smallest and largest noise multipliers the committee may choose, in thousandths.
    pub sigma_milli_min: u64,
    pub sigma_milli_max: u64,
    /// Upper bound on the convolution correction zeta_t (sum of h_min discrete Gaussians against
    /// one), valid for every noise share scale s_t >= 2; added to every charge.
    pub zeta: f64,
    /// Use the tighter RDP-to-DP conversion (false: Mironov's).
    #[serde(default)]
    pub improved_conversion: bool,
}

/// Kairouz-Liu-Steinke (Corollary 12) bound on zeta for p coordinates, h shares and scale s:
/// p * 5 * sum_{k=1}^{h-1} exp(-2 pi^2 s^2 k / (k + 1)). Decreasing in s.
pub fn zeta_bound(p: usize, h: usize, s: f64) -> f64 {
    let pi2 = std::f64::consts::PI * std::f64::consts::PI;
    p as f64 * 5.0 * (1..h).map(|k| (-2.0 * pi2 * s * s * k as f64 / (k as f64 + 1.0)).exp()).sum::<f64>()
}

fn ln_binom(n: u32, k: u32) -> f64 {
    let lg = |x: u32| (1..=x).map(|i| (i as f64).ln()).sum::<f64>();
    lg(n) - lg(k) - lg(n - k)
}

impl AccountantConfig {
    /// RDP of one subsampled Gaussian release at order alpha.
    pub fn rdp(&self, sigma: f64) -> f64 {
        let (a, q) = (self.alpha, self.sampling_rate);
        if q >= 1.0 { return a as f64 / (2.0 * sigma * sigma); }
        let terms: Vec<f64> = (0..=a).map(|k| {
            let k_f = k as f64;
            ln_binom(a, k) + (a - k) as f64 * (1.0 - q).ln() + k_f * q.ln()
                + (k_f * k_f - k_f) / (2.0 * sigma * sigma)
        }).collect();
        let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln();
        lse / (a as f64 - 1.0)
    }

    /// The charge for multiplier sigma_milli / 1000, rounded up to ledger units.
    pub fn charge(&self, sigma_milli: u64) -> u64 {
        let z = 2.0 * self.zeta + self.zeta / (self.alpha as f64 - 1.0);
        ((self.rdp(sigma_milli as f64 / 1000.0) + z) / UNIT).ceil() as u64
    }

    /// Offset c with epsilon = rho + c for an (alpha, rho)-RDP guarantee.
    pub fn conversion(&self) -> f64 {
        let a = self.alpha as f64;
        let base = (1.0 / self.delta).ln() / (a - 1.0);
        if self.improved_conversion { base - a.ln() / (a - 1.0) + (1.0 - 1.0 / a).ln() } else { base }
    }

    /// Ledger budget: RDP total at which the (alpha)-RDP to DP conversion reaches epsilon_max.
    pub fn budget(&self) -> u64 {
        let b = self.epsilon_max - self.conversion();
        assert!(b > 0.0, "epsilon_max is too small for this order and delta");
        (b / UNIT).floor() as u64
    }

    pub fn admits(&self, spent: u64, sigma_milli: u64) -> bool {
        spent.saturating_add(self.charge(sigma_milli)) <= self.budget()
    }

    /// MinNoise: the smallest multiplier (in thousandths) that keeps this client within its cap.
    pub fn min_noise(&self, spent: u64) -> Option<u64> {
        if !self.admits(spent, self.sigma_milli_max) { return None; }
        let (mut lo, mut hi) = (self.sigma_milli_min, self.sigma_milli_max);
        if self.admits(spent, lo) { return Some(lo); }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.admits(spent, mid) { hi = mid; } else { lo = mid; }
        }
        Some(hi)
    }

    /// Public retirement predicate: retire once the next release at the policy multiplier would not fit.
    pub fn retire(&self, spent: u64, policy_sigma_milli: u64) -> bool {
        !self.admits(spent, policy_sigma_milli)
    }

    /// The epsilon a ledger value certifies under the configured RDP conversion.
    pub fn epsilon(&self, spent: u64) -> f64 {
        spent as f64 * UNIT + self.conversion()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(q: f64) -> AccountantConfig {
        AccountantConfig { alpha: 8, sampling_rate: q, epsilon_max: 10.0, delta: 1e-5, zeta: 0.0,
                           sigma_milli_min: 300, sigma_milli_max: 50_000, improved_conversion: false }
    }

    #[test]
    fn improved_conversion_matches_the_closed_form() {
        // alpha = 3, delta = 7.9e-6: the paper's accountant v2.
        let c = AccountantConfig { alpha: 3, sampling_rate: 0.5, epsilon_max: 10.0, delta: 7.9e-6, zeta: 0.0,
                                   sigma_milli_min: 300, sigma_milli_max: 50_000, improved_conversion: true };
        let mironov = AccountantConfig { improved_conversion: false, ..c };
        assert!((c.conversion() - 4.919_553).abs() < 1e-5);
        assert!((mironov.conversion() - c.conversion() - 0.954_771).abs() < 1e-5);
        assert!(c.budget() > mironov.budget());
    }

    #[test]
    fn full_participation_is_the_gaussian_rdp() {
        let c = cfg(1.0);
        assert!((c.rdp(2.0) - 8.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn subsampling_reduces_cost_and_tends_to_full_at_q1() {
        assert!(cfg(0.5).rdp(2.0) < cfg(1.0).rdp(2.0));
        assert!((cfg(0.999_999).rdp(2.0) - cfg(1.0).rdp(2.0)).abs() < 1e-4);
    }

    #[test]
    fn min_noise_is_the_threshold() {
        let c = cfg(0.5);
        let spent = c.budget() / 2;
        let s = c.min_noise(spent).unwrap();
        assert!(c.admits(spent, s) && !c.admits(spent, s - 1));
        assert_eq!(c.min_noise(c.budget()), None);
    }
}
