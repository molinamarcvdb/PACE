//! Negacyclic NTT over F_q[X]/(X^n + 1) in Montgomery form (Dilithium-style
//! iterative structure, bit-reversed evaluation order).

use crate::field::{fq, Field, Q};

pub struct Ntt {
    pub n: usize,
    zetas: Vec<u128>,
    n_inv: u128,
}

fn bitrev(x: usize, bits: u32) -> usize { x.reverse_bits() >> (usize::BITS - bits) }

impl Ntt {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2, "ring degree must be a power of two");
        assert_eq!((Q - 1) % (2 * n as u128), 0, "q must be 1 mod 2n");
        let f = fq();
        let e = (Q - 1) / (2 * n as u128);
        let psi = (2u128..).map(|g| f.pow(g, e)).find(|&p| f.pow(p, n as u128) == Q - 1).unwrap();
        let bits = n.trailing_zeros();
        let zetas = (0..n).map(|k| f.to_mont(f.pow(psi, bitrev(k, bits) as u128))).collect();
        let n_inv = f.to_mont(f.inv(n as u128));
        Ntt { n, zetas, n_inv }
    }

    fn f(&self) -> &'static Field { fq() }

    /// In-place forward transform of Montgomery-form coefficients.
    pub fn forward(&self, a: &mut [u128]) {
        assert_eq!(a.len(), self.n);
        let f = self.f();
        let (mut k, mut len) = (1, self.n / 2);
        while len >= 1 {
            for start in (0..self.n).step_by(2 * len) {
                let z = self.zetas[k];
                k += 1;
                for j in start..start + len {
                    let t = f.mont_mul(z, a[j + len]);
                    a[j + len] = f.sub(a[j], t);
                    a[j] = f.add(a[j], t);
                }
            }
            len /= 2;
        }
    }

    /// In-place inverse transform, returning Montgomery-form coefficients.
    pub fn inverse(&self, a: &mut [u128]) {
        assert_eq!(a.len(), self.n);
        let f = self.f();
        let (mut k, mut len) = (self.n, 1);
        while len < self.n {
            for start in (0..self.n).step_by(2 * len) {
                k -= 1;
                let z = Q - self.zetas[k];
                for j in start..start + len {
                    let t = a[j];
                    a[j] = f.add(t, a[j + len]);
                    a[j + len] = f.mont_mul(z, f.sub(t, a[j + len]));
                }
            }
            len *= 2;
        }
        for x in a.iter_mut() { *x = f.mont_mul(*x, self.n_inv); }
    }
}

/// Schoolbook negacyclic product of plain coefficient vectors, for tests.
pub fn negacyclic_schoolbook(a: &[u128], b: &[u128]) -> Vec<u128> {
    let f = fq();
    let n = a.len();
    let mut out = vec![0u128; n];
    for i in 0..n {
        for j in 0..n {
            let p = f.mul(a[i], b[j]);
            if i + j < n { out[i + j] = f.add(out[i + j], p); } else { out[i + j - n] = f.sub(out[i + j - n], p); }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shamir::random_element;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn ntt_product_matches_schoolbook() {
        let f = fq();
        let mut rng = ChaCha20Rng::from_seed([3; 32]);
        for n in [2usize, 16, 64] {
            let t = Ntt::new(n);
            let a: Vec<u128> = (0..n).map(|_| random_element(&mut rng)).collect();
            let b: Vec<u128> = (0..n).map(|_| random_element(&mut rng)).collect();
            let mut x: Vec<u128> = a.iter().map(|&v| f.to_mont(v)).collect();
            let mut y: Vec<u128> = b.iter().map(|&v| f.to_mont(v)).collect();
            t.forward(&mut x);
            t.forward(&mut y);
            let mut z: Vec<u128> = x.iter().zip(&y).map(|(&u, &v)| f.mont_mul(u, v)).collect();
            t.inverse(&mut z);
            let got: Vec<u128> = z.iter().map(|&v| f.from_mont(v)).collect();
            assert_eq!(got, negacyclic_schoolbook(&a, &b));
        }
    }
}
