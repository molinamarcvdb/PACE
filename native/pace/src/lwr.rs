//! OPA's seed-homomorphic LWR mask G_A(s) = floor(p * (A s mod q) / q).
//!
//! Two structures share one interface. `Uniform` matches OPA's Construction 1:
//! A in F_q^{d x n} is expanded from a public 32-byte seed with ChaCha12, one
//! row per output coordinate. `Ring` uses ceil(d/n) public ring elements a_b
//! in F_q[X]/(X^n + 1), each drawn uniformly in NTT form, and outputs the
//! coefficients of a_b * s; its hardness rests on ring-LWR. In both, G is
//! linear before rounding, so sum_a G(s_a) = G(sum_a s_a) - e with each
//! coordinate of e in [0, N - 1] for N seeds.

use crate::field::{fq, mul_wide, scale_floor, Q};
use crate::ntt::Ntt;
use rand_chacha::ChaCha12Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Structure { Uniform, Ring }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LwrParams {
    pub structure: Structure,
    /// Seed dimension (LWR secret dimension; ring degree for `Ring`).
    pub n: usize,
    /// Output dimension: the length of a protected vector.
    pub d: usize,
    /// Rounding modulus p < q.
    pub p: u128,
    /// Public seed from which A is derived.
    pub matrix_seed: [u8; 32],
}

pub struct MaskGenerator {
    pub params: LwrParams,
    ntt: Option<Ntt>,
}

#[inline(always)]
fn next_residue(rng: &mut ChaCha12Rng) -> u128 {
    loop {
        let x = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128;
        if x < Q { return x; }
    }
}

impl MaskGenerator {
    pub fn new(params: LwrParams) -> Self {
        assert!(params.p >= 2 && params.p < Q && params.n >= 1 && params.d >= 1);
        let ntt = (params.structure == Structure::Ring).then(|| Ntt::new(params.n));
        MaskGenerator { params, ntt }
    }

    fn matrix_rng(&self, stream: u64) -> ChaCha12Rng {
        let mut rng = ChaCha12Rng::from_seed(self.params.matrix_seed);
        rng.set_stream(stream);
        rng
    }

    /// The pre-rounding linear map A s mod q (plain residues).
    pub fn linear(&self, seed: &[u128]) -> Vec<u128> {
        assert_eq!(seed.len(), self.params.n, "seed length must equal n");
        assert!(seed.iter().all(|&s| s < Q));
        match self.params.structure {
            Structure::Uniform => self.linear_uniform(seed),
            Structure::Ring => self.linear_ring(seed),
        }
    }

    /// G_A(seed) in Z_p^d.
    pub fn expand(&self, seed: &[u128]) -> Vec<u128> {
        let p = self.params.p;
        self.linear(seed).into_iter().map(|x| scale_floor(x, p, Q)).collect()
    }

    fn linear_uniform(&self, seed: &[u128]) -> Vec<u128> {
        let f = fq();
        let mut rng = self.matrix_rng(0);
        (0..self.params.d).map(|_| {
            // Exact 384-bit accumulation, one reduction per output coordinate.
            let (mut lo, mut hi, mut top) = (0u128, 0u128, 0u128);
            for &s in seed {
                let (plo, phi) = mul_wide(next_residue(&mut rng), s);
                let (l, c) = lo.overflowing_add(plo);
                lo = l;
                let (h, c1) = hi.overflowing_add(phi);
                let (h, c2) = h.overflowing_add(c as u128);
                hi = h;
                top += (c1 as u128) + (c2 as u128);
            }
            f.reduce_wide(lo, hi, top)
        }).collect()
    }

    fn linear_ring(&self, seed: &[u128]) -> Vec<u128> {
        let f = fq();
        let ntt = self.ntt.as_ref().unwrap();
        let n = self.params.n;
        let mut s_hat: Vec<u128> = seed.iter().map(|&s| f.to_mont(s)).collect();
        ntt.forward(&mut s_hat);
        let mut rng = self.matrix_rng(1);
        let blocks = self.params.d.div_ceil(n);
        let mut out = Vec::with_capacity(blocks * n);
        let mut buf = vec![0u128; n];
        for _ in 0..blocks {
            for (i, x) in buf.iter_mut().enumerate() {
                *x = f.mont_mul(next_residue(&mut rng), s_hat[i]);
            }
            ntt.inverse(&mut buf);
            out.extend(buf.iter().map(|&c| f.from_mont(c)));
        }
        out.truncate(self.params.d);
        out
    }

    /// Plain coefficients of every public ring block a_b, for external checks.
    pub fn ring_blocks(&self) -> Vec<Vec<u128>> {
        let f = fq();
        let ntt = self.ntt.as_ref().expect("ring structure only");
        let mut rng = self.matrix_rng(1);
        (0..self.params.d.div_ceil(self.params.n)).map(|_| {
            // Each drawn v is the Montgomery form of an NTT value of a_b, as in `linear_ring`.
            let mut v: Vec<u128> = (0..self.params.n).map(|_| next_residue(&mut rng)).collect();
            ntt.inverse(&mut v);
            v.into_iter().map(|c| f.from_mont(c)).collect()
        }).collect()
    }

    /// Rows of the uniform matrix (row i gives output coordinate i), for external checks.
    pub fn uniform_rows(&self) -> Vec<Vec<u128>> {
        let mut rng = self.matrix_rng(0);
        (0..self.params.d).map(|_| (0..self.params.n).map(|_| next_residue(&mut rng)).collect()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::negacyclic_schoolbook;
    use crate::shamir::random_element;
    use rand_chacha::ChaCha20Rng;

    fn gen(structure: Structure, n: usize, d: usize, p: u128) -> MaskGenerator {
        MaskGenerator::new(LwrParams { structure, n, d, p, matrix_seed: [42; 32] })
    }

    #[test]
    fn uniform_matches_explicit_rows() {
        let f = fq();
        let g = gen(Structure::Uniform, 7, 9, 1 << 60);
        let mut rng = ChaCha20Rng::from_seed([5; 32]);
        let s: Vec<u128> = (0..7).map(|_| random_element(&mut rng)).collect();
        let rows = g.uniform_rows();
        let want: Vec<u128> = rows.iter().map(|row| row.iter().zip(&s).fold(0, |acc, (a, b)| f.add(acc, f.mul(*a, *b)))).collect();
        assert_eq!(g.linear(&s), want);
    }

    #[test]
    fn ring_matches_schoolbook_product() {
        let g = gen(Structure::Ring, 16, 40, 1 << 60);
        let mut rng = ChaCha20Rng::from_seed([6; 32]);
        let s: Vec<u128> = (0..16).map(|_| random_element(&mut rng)).collect();
        let mut want = Vec::new();
        for a in g.ring_blocks() { want.extend(negacyclic_schoolbook(&a, &s)); }
        want.truncate(40);
        assert_eq!(g.linear(&s), want);
    }

    #[test]
    fn key_homomorphism_carry_is_bounded() {
        let f = fq();
        for structure in [Structure::Uniform, Structure::Ring] {
            let p = 65537u128 * 12 * (1 << 20);
            let g = gen(structure, 16, 50, p);
            let mut rng = ChaCha20Rng::from_seed([7; 32]);
            let seeds: Vec<Vec<u128>> = (0..12).map(|_| (0..16).map(|_| random_element(&mut rng)).collect()).collect();
            let mut total = vec![0u128; 16];
            let mut summed = vec![0u128; 50];
            for s in &seeds {
                for (t, v) in total.iter_mut().zip(s) { *t = f.add(*t, *v); }
                for (acc, v) in summed.iter_mut().zip(g.expand(s)) { *acc = (*acc + v) % p; }
            }
            for (a, b) in g.expand(&total).into_iter().zip(summed) {
                let carry = (a + p - b) % p;
                assert!(carry < 12, "carry {carry} out of range for {structure:?}");
            }
        }
    }
}
