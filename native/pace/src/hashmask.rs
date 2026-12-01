//! OPA's second mask H(ctx, b) in Z_p^d, expanded with SHAKE256.
//!
//! The scalar secret b lies in F_q and is shared like the LWR seed but
//! reconstructed per input. The context binds the parameter digest, the
//! collection label and the input's identity, so a mask cannot be reused
//! across inputs or instances. OPA models H as a programmable random oracle.

use sha3::digest::{ExtendableOutput, Update, XofReader};

pub fn expand(ctx: &[u8], secret: u128, p: u128, d: usize) -> Vec<u128> {
    let mut h = sha3::Shake256::default();
    h.update(b"pace-opalwr-hash-mask-v1");
    h.update(&(ctx.len() as u64).to_be_bytes());
    h.update(ctx);
    h.update(&secret.to_be_bytes());
    h.update(&p.to_be_bytes());
    h.update(&(d as u64).to_be_bytes());
    let mut reader = h.finalize_xof();
    let bits = 128 - (p - 1).leading_zeros();
    let width = bits.div_ceil(8) as usize;
    let mut buf = [0u8; 16];
    (0..d).map(|_| loop {
        buf.fill(0);
        reader.read(&mut buf[16 - width..]);
        let x = u128::from_be_bytes(buf) & (u128::MAX >> (128 - bits));
        if x < p { break x; }
    }).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn deterministic_in_range_and_context_separated() {
        let p = 65537u128 * 232 * (1 << 29);
        let a = super::expand(b"ctx-a", 5, p, 100);
        assert_eq!(a, super::expand(b"ctx-a", 5, p, 100));
        assert!(a.iter().all(|&x| x < p));
        assert_ne!(a, super::expand(b"ctx-b", 5, p, 100));
        assert_ne!(a, super::expand(b"ctx-a", 6, p, 100));
    }
}
