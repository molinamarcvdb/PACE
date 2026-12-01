//! The prime field F_q shared by LWR masking and Shamir sharing.
//!
//! q = 2^128 - 0x53fff is the largest prime below 2^128 with q = 1 mod 2^14,
//! so negacyclic NTTs of length up to 8192 exist. Elements are canonical
//! u128 residues in [0, q). Internally, products use Montgomery reduction
//! with R = 2^128. Arithmetic is variable-time; this is a reference
//! implementation, not side-channel hardened.

use std::sync::OnceLock;

/// The field modulus.
pub const Q: u128 = 0xfffffffffffffffffffffffffffac001;
/// Bytes per serialised field element.
pub const ELEMENT_BYTES: usize = 16;

/// 128 x 128 -> 256-bit product, returned as (low, high).
#[inline(always)]
pub fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    let (a0, a1) = (a as u64 as u128, a >> 64);
    let (b0, b1) = (b as u64 as u128, b >> 64);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    let lo = (p00 as u64 as u128) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (lo, hi)
}

/// Montgomery context for an odd modulus below 2^128.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub q: u128,
    qinv_neg: u128,
    /// R mod q, the Montgomery form of one.
    pub one: u128,
    r2: u128,
}

/// The context for [`Q`].
pub fn fq() -> &'static Field {
    static F: OnceLock<Field> = OnceLock::new();
    F.get_or_init(|| Field::new(Q))
}

impl Field {
    pub fn new(q: u128) -> Self {
        assert!(q & 1 == 1 && q > 3, "modulus must be odd and larger than 3");
        let mut inv: u128 = 1;
        for _ in 0..7 {
            inv = inv.wrapping_mul(2u128.wrapping_sub(q.wrapping_mul(inv)));
        }
        debug_assert_eq!(q.wrapping_mul(inv), 1);
        let one = (u128::MAX % q + 1) % q;
        let mut f = Field { q, qinv_neg: inv.wrapping_neg(), one, r2: 0 };
        let mut x = one;
        for _ in 0..128 {
            x = f.add(x, x);
        }
        f.r2 = x;
        f
    }

    #[inline(always)]
    pub fn add(&self, a: u128, b: u128) -> u128 {
        let (s, carry) = a.overflowing_add(b);
        if carry || s >= self.q { s.wrapping_sub(self.q) } else { s }
    }

    #[inline(always)]
    pub fn sub(&self, a: u128, b: u128) -> u128 {
        if a >= b { a - b } else { a.wrapping_sub(b).wrapping_add(self.q) }
    }

    #[inline(always)]
    pub fn neg(&self, a: u128) -> u128 { if a == 0 { 0 } else { self.q - a } }

    /// (lo + hi * 2^128) / R mod q, for inputs below q * R.
    #[inline(always)]
    pub fn redc(&self, lo: u128, hi: u128) -> u128 {
        let m = lo.wrapping_mul(self.qinv_neg);
        let (mlo, mhi) = mul_wide(m, self.q);
        let (_, c) = lo.overflowing_add(mlo);
        let (t, c1) = hi.overflowing_add(mhi);
        let (t, c2) = t.overflowing_add(c as u128);
        if c1 || c2 || t >= self.q { t.wrapping_sub(self.q) } else { t }
    }

    /// Montgomery product: a * b / R mod q.
    #[inline(always)]
    pub fn mont_mul(&self, a: u128, b: u128) -> u128 {
        let (lo, hi) = mul_wide(a, b);
        self.redc(lo, hi)
    }

    #[inline(always)]
    pub fn to_mont(&self, a: u128) -> u128 { self.mont_mul(a, self.r2) }
    #[inline(always)]
    pub fn from_mont(&self, a: u128) -> u128 { self.redc(a, 0) }

    /// Plain product a * b mod q of canonical residues.
    #[inline(always)]
    pub fn mul(&self, a: u128, b: u128) -> u128 { self.mont_mul(self.mont_mul(a, b), self.r2) }

    /// Plain power a^e mod q.
    pub fn pow(&self, a: u128, mut e: u128) -> u128 {
        let mut acc = self.one;
        let mut b = self.to_mont(a);
        while e > 0 {
            if e & 1 == 1 { acc = self.mont_mul(acc, b); }
            b = self.mont_mul(b, b);
            e >>= 1;
        }
        self.from_mont(acc)
    }

    /// Multiplicative inverse of a non-zero element (Fermat).
    pub fn inv(&self, a: u128) -> u128 {
        assert!(a % self.q != 0, "zero has no inverse");
        self.pow(a, self.q - 2)
    }

    /// Reduces top * 2^256 + hi * 2^128 + lo modulo q.
    pub fn reduce_wide(&self, lo: u128, hi: u128, top: u128) -> u128 {
        let lo = lo % self.q;
        let h = self.mont_mul(hi % self.q, self.r2);
        let t = self.mont_mul(self.mont_mul(top % self.q, self.r2), self.r2);
        self.add(self.add(lo, h), t)
    }
}

/// floor(x * p / q) for x < q and 2 <= p < q, computed exactly.
///
/// X = x * p < q * 2^k with k = bitlen(p), so X >> k < q is a valid starting
/// remainder, and the k low bits of X are brought down one at a time.
#[inline]
pub fn scale_floor(x: u128, p: u128, q: u128) -> u128 {
    let (lo, hi) = mul_wide(x, p);
    let k = 128 - p.leading_zeros();
    let mut rem = if k == 128 { hi } else { (hi << (128 - k)) | (lo >> k) };
    let mut quot: u128 = 0;
    for i in (0..k).rev() {
        let bit = (lo >> i) & 1;
        let (doubled, carry) = rem.overflowing_add(rem);
        let (doubled, carry2) = doubled.overflowing_add(bit);
        quot <<= 1;
        if carry || carry2 || doubled >= q {
            rem = doubled.wrapping_sub(q);
            quot |= 1;
        } else {
            rem = doubled;
        }
    }
    quot
}

/// Writes canonical big-endian field elements.
pub fn write_elements(out: &mut Vec<u8>, values: &[u128]) {
    for v in values {
        out.extend_from_slice(&v.to_be_bytes());
    }
}

/// Reads canonical big-endian field elements, rejecting non-canonical values.
pub fn read_elements(bytes: &[u8], count: usize) -> Option<Vec<u128>> {
    if bytes.len() != count * ELEMENT_BYTES { return None; }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(ELEMENT_BYTES) {
        let v = u128::from_be_bytes(chunk.try_into().unwrap());
        if v >= Q { return None; }
        out.push(v);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slow_mulmod(q: u128, a: u128, b: u128) -> u128 {
        let f = Field::new(q);
        let (mut acc, mut x, mut y) = (0u128, a % q, b % q);
        while y > 0 {
            if y & 1 == 1 { acc = f.add(acc, x); }
            x = f.add(x, x);
            y >>= 1;
        }
        acc
    }

    #[test]
    fn products_match_double_and_add() {
        let f = fq();
        let mut x = 0x0123456789abcdef_fedcba9876543210u128;
        for _ in 0..500 {
            x = x.wrapping_mul(0x9e3779b97f4a7c15_f39cc0605cedc835).wrapping_add(1);
            let (a, b) = (x % Q, (x.rotate_left(61)) % Q);
            assert_eq!(f.mul(a, b), slow_mulmod(Q, a, b));
        }
        assert_eq!(f.mul(Q - 1, Q - 1), 1);
    }

    #[test]
    fn inverse_and_ntt_root_exist() {
        let f = fq();
        for a in [1u128, 2, 3, Q - 1, 0x1234567890] {
            assert_eq!(f.mul(a, f.inv(a)), 1);
        }
        assert_eq!((Q - 1) % (1 << 14), 0);
    }

    #[test]
    fn scale_floor_is_exact() {
        for p in [2u128, 3, 65537 * 232 * (1 << 29), (1 << 92) + 12345, Q - 2] {
            let mut x = 7u128;
            for _ in 0..300 {
                x = x.wrapping_mul(0xd1342543de82ef95_2545f4914f6cdd1d).wrapping_add(3) % Q;
                let r = scale_floor(x, p, Q);
                let num = mul_wide(x, p);
                let lo = mul_wide(r, Q);
                let hi = mul_wide(r + 1, Q);
                let le = |a: (u128, u128), b: (u128, u128)| (a.1, a.0) <= (b.1, b.0);
                assert!(le(lo, num) && !le(hi, num), "p={p} x={x}");
            }
        }
    }

    #[test]
    fn serialisation_rejects_non_canonical() {
        let mut buf = Vec::new();
        write_elements(&mut buf, &[0, Q - 1]);
        assert_eq!(read_elements(&buf, 2), Some(vec![0, Q - 1]));
        let mut bad = Vec::new();
        write_elements(&mut bad, &[Q]);
        assert_eq!(read_elements(&bad, 1), None);
    }
}
