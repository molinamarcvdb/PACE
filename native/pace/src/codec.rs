//! OPA's modular codec with padding, matching the Python reference `LWRCodec`.
//!
//! Enc(u) = (Delta * (u mod M) + eta + 1) mod p with Delta = N_max * B,
//! eta uniform in [0, B), and p = M * Delta exactly. After both masks are
//! removed, the opened sum is Delta * (sum u mod M) + (sum(eta + 1) - e) with
//! the LWR carry e in [0, N - 1], so the remainder stays inside one bin.

use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Codec {
    /// Application modulus M.
    pub m_app: u128,
    /// Maximum number of protected inputs N_max (clients plus noise inputs).
    pub n_max: u128,
    /// Padding width B.
    pub b: u128,
}

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError { OutOfRange { coordinate: usize }, BadCount }

impl Codec {
    pub fn new(m_app: u128, n_max: u128, b: u128) -> Self {
        assert!(m_app >= 2 && n_max >= 1 && b >= 1);
        let c = Codec { m_app, n_max, b };
        assert!(c.spacing().checked_mul(m_app).map_or(false, |p| p < crate::field::Q), "p must fit below q");
        c
    }

    /// Padding width for statistical parameter lambda_s: the smallest power of two
    /// B >= d (N_max - 1) 2^lambda_s, so that the coordinatewise coupling bound
    /// d (N_max - 1) / B on the carry's effect is at most 2^-lambda_s.
    pub fn padding_for(d: usize, n_max: u128, lambda_s: u32) -> u128 {
        let need = (d as f64) * ((n_max - 1).max(1) as f64);
        1u128 << ((need.log2().ceil() as u32) + lambda_s)
    }

    pub fn spacing(&self) -> u128 { self.n_max * self.b }
    pub fn p(&self) -> u128 { self.spacing() * self.m_app }

    pub fn encode<R: RngCore + CryptoRng>(&self, values: &[i64], rng: &mut R) -> Vec<u128> {
        values.iter().map(|&u| {
            let pad = uniform_below(self.b, rng);
            let residue = (u as i128).rem_euclid(self.m_app as i128) as u128;
            (self.spacing() * residue + pad + 1) % self.p()
        }).collect()
    }

    /// Decodes an opened aggregate of `count` inputs to residues modulo M.
    pub fn decode(&self, opened: &[u128], count: u128) -> Result<Vec<u128>, DecodeError> {
        if count < 1 || count > self.n_max { return Err(DecodeError::BadCount); }
        let p = self.p();
        opened.iter().enumerate().map(|(i, &y)| {
            if y >= p { return Err(DecodeError::OutOfRange { coordinate: i }); }
            let shifted = (y + p - 1) % p;
            let (residue, rem) = (shifted / self.spacing(), shifted % self.spacing());
            if rem + 1 > count * self.b { return Err(DecodeError::OutOfRange { coordinate: i }); }
            Ok(residue)
        }).collect()
    }

    /// Centred representative of a residue modulo M.
    pub fn center(&self, residue: u128) -> i64 {
        if residue > self.m_app / 2 { residue as i64 - self.m_app as i64 } else { residue as i64 }
    }
}

pub fn uniform_below<R: RngCore + CryptoRng>(bound: u128, rng: &mut R) -> u128 {
    assert!(bound >= 1);
    if bound == 1 { return 0; }
    let bits = 128 - (bound - 1).leading_zeros();
    loop {
        let mut b = [0u8; 16];
        rng.fill_bytes(&mut b);
        let x = u128::from_be_bytes(b) >> (128 - bits);
        if x < bound { return x; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn sum_with_worst_case_carries_decodes() {
        let c = Codec::new(65537, 10, 8);
        let p = c.p();
        let mut rng = ChaCha20Rng::from_seed([8; 32]);
        let inputs: Vec<Vec<i64>> = (0..10).map(|k| vec![k as i64 - 5, 32768, -32768, 0]).collect();
        let want: Vec<i64> = (0..4).map(|j| {
            let s: i64 = inputs.iter().map(|v| v[j]).sum();
            c.center((s as i128).rem_euclid(65537) as u128)
        }).collect();
        for carry in [0u128, 9] {
            let mut sum = vec![0u128; 4];
            for v in &inputs {
                for (acc, e) in sum.iter_mut().zip(c.encode(v, &mut rng)) { *acc = (*acc + e) % p; }
            }
            let opened: Vec<u128> = sum.iter().map(|&y| (y + p - carry) % p).collect();
            let got: Vec<i64> = c.decode(&opened, 10).unwrap().into_iter().map(|r| c.center(r)).collect();
            assert_eq!(got, want, "carry {carry}");
        }
    }

    #[test]
    fn opened_zero_is_valid_at_top_bin() {
        let c = Codec::new(5, 2, 3);
        // W = 0 means (W - 1) mod p = p - 1: residue M - 1 with remainder Delta - 1 = 5 <= count * B = 6.
        assert_eq!(c.decode(&[0], 2).unwrap(), vec![4]);
        assert!(c.decode(&[0], 1).is_err());
    }

    #[test]
    fn padding_profile() {
        assert_eq!(Codec::padding_for(45054, 1032, 40), 1u128 << 66);
    }
}
