//! Exact discrete Gaussian sampling N_Z(0, s^2) for rational s^2, following
//! Canonne, Kamath and Steinke (NeurIPS 2020), Algorithms 1-3. All
//! randomness is uniform integers; no floating point is used, so the output
//! distribution is exactly the discrete Gaussian. Not constant-time.

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Zero};
use rand_core::{CryptoRng, RngCore};

fn uniform_below<R: RngCore + CryptoRng>(bound: &BigUint, rng: &mut R) -> BigUint {
    assert!(!bound.is_zero());
    let bits = bound.bits();
    let bytes = bits.div_ceil(8) as usize;
    let excess = (bytes as u64) * 8 - bits;
    let mut buf = vec![0u8; bytes];
    loop {
        rng.fill_bytes(&mut buf);
        buf[0] &= 0xffu8 >> excess;
        let x = BigUint::from_bytes_be(&buf);
        if &x < bound { return x; }
    }
}

/// Bernoulli(num / den), 0 <= num <= den.
fn bernoulli<R: RngCore + CryptoRng>(num: &BigUint, den: &BigUint, rng: &mut R) -> bool {
    &uniform_below(den, rng) < num
}

/// Bernoulli(exp(-num / den)) for num / den in [0, 1].
fn bernoulli_exp_small<R: RngCore + CryptoRng>(num: &BigUint, den: &BigUint, rng: &mut R) -> bool {
    let mut k = BigUint::one();
    loop {
        if !bernoulli(num, &(den * &k), rng) { break; }
        k += 1u32;
    }
    k.is_odd()
}

/// Bernoulli(exp(-num / den)) for any non-negative rational.
fn bernoulli_exp<R: RngCore + CryptoRng>(num: &BigUint, den: &BigUint, rng: &mut R) -> bool {
    let (whole, frac) = num.div_rem(den);
    let one = BigUint::one();
    let mut i = BigUint::zero();
    while i < whole {
        if !bernoulli_exp_small(&one, &one, rng) { return false; }
        i += 1u32;
    }
    bernoulli_exp_small(&frac, den, rng)
}

/// Discrete Laplace with scale t: P(x) proportional to exp(-|x| / t).
fn discrete_laplace<R: RngCore + CryptoRng>(t: &BigUint, rng: &mut R) -> BigInt {
    let one = BigUint::one();
    loop {
        let u = uniform_below(t, rng);
        if !bernoulli_exp(&u, t, rng) { continue; }
        let mut v = BigUint::zero();
        while bernoulli_exp(&one, &one, rng) { v += 1u32; }
        let x = &u + t * &v;
        let negative = bernoulli(&one, &BigUint::from(2u32), rng);
        if negative && x.is_zero() { continue; }
        return BigInt::from_biguint(if negative { Sign::Minus } else { Sign::Plus }, x);
    }
}

/// The discrete Gaussian with variance parameter s^2 = num / den.
#[derive(Clone, Debug)]
pub struct DiscreteGaussian { num: BigUint, den: BigUint, t: BigUint }

impl DiscreteGaussian {
    pub fn new(num: u128, den: u128) -> Self {
        assert!(num > 0 && den > 0);
        let (num, den) = (BigUint::from(num), BigUint::from(den));
        // t = floor(s) + 1 with s = sqrt(num / den).
        let t = (&num / &den).sqrt() + 1u32;
        DiscreteGaussian { num, den, t }
    }

    pub fn sample<R: RngCore + CryptoRng>(&self, rng: &mut R) -> i64 {
        // Accept Y with probability exp(-(|Y| - s^2/t)^2 / (2 s^2)).
        // With s^2 = a/b: exponent = (|Y| t b - a)^2 / (2 a t^2 b).
        let (a, b, t) = (&self.num, &self.den, &self.t);
        let gamma_den: BigUint = 2u32 * a * t * t * b;
        loop {
            let y = discrete_laplace(t, rng);
            let abs = y.magnitude() * t * b;
            let diff = if abs >= *a { &abs - a } else { a - &abs };
            if bernoulli_exp(&(&diff * &diff), &gamma_den, rng) {
                return i64::try_from(y).expect("sample exceeds i64");
            }
        }
    }

    pub fn sample_vec<R: RngCore + CryptoRng>(&self, d: usize, rng: &mut R) -> Vec<i64> {
        (0..d).map(|_| self.sample(rng)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn moments_are_close_to_the_continuous_ones() {
        let mut rng = ChaCha20Rng::from_seed([9; 32]);
        // s^2 = 9.5: discrete and continuous variance agree to ~1e-15 at this scale.
        let g = DiscreteGaussian::new(19, 2);
        let xs = g.sample_vec(200_000, &mut rng);
        let mean = xs.iter().map(|&x| x as f64).sum::<f64>() / xs.len() as f64;
        let var = xs.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / xs.len() as f64;
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 9.5).abs() < 0.15, "variance {var}");
    }
}
