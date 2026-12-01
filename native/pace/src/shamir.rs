//! Coordinate-wise Shamir sharing over F_q with recipient points 1..=m.
//!
//! A sharing with threshold r uses a uniformly random polynomial of degree
//! below r per coordinate; its constant term is the secret. Any r points
//! determine it, and extra points test consistency.

use crate::field::{fq, Q};
use rand_core::{CryptoRng, RngCore};

/// A uniform field element from a cryptographic RNG.
pub fn random_element<R: RngCore + CryptoRng>(rng: &mut R) -> u128 {
    loop {
        let mut b = [0u8; 16];
        rng.fill_bytes(&mut b);
        let x = u128::from_be_bytes(b);
        if x < Q { return x; }
    }
}

/// Shares every coordinate of `secret` with threshold `r` among points 1..=m.
/// Returns `shares[j - 1][coordinate]`.
pub fn share_vector<R: RngCore + CryptoRng>(secret: &[u128], r: usize, m: usize, rng: &mut R) -> Vec<Vec<u128>> {
    assert!(1 <= r && r <= m, "threshold must lie in [1, m]");
    let f = fq();
    let mut shares = vec![Vec::with_capacity(secret.len()); m];
    let points: Vec<u128> = (1..=m as u128).map(|x| f.to_mont(x)).collect();
    let mut coeffs = vec![0u128; r];
    for &s in secret {
        coeffs[0] = f.to_mont(s);
        for c in coeffs.iter_mut().skip(1) { *c = f.to_mont(random_element(rng)); }
        for (j, &x) in points.iter().enumerate() {
            // Horner in Montgomery form.
            let mut acc = 0u128;
            for &c in coeffs.iter().rev() { acc = f.add(f.mont_mul(acc, x), c); }
            shares[j].push(f.from_mont(acc));
        }
    }
    shares
}

/// Lagrange weights w with f(x) = sum_i w_i f(points_i) for deg f < points.len().
pub fn lagrange_weights(points: &[u64], x: u128) -> Vec<u128> {
    let f = fq();
    assert!(!points.is_empty());
    for (i, a) in points.iter().enumerate() {
        assert!(*a != 0 && !points[..i].contains(a), "points must be distinct and non-zero");
    }
    points.iter().enumerate().map(|(i, &xi)| {
        let (mut num, mut den) = (1u128, 1u128);
        for (k, &xk) in points.iter().enumerate() {
            if k == i { continue; }
            num = f.mul(num, f.sub(x % Q, xk as u128));
            den = f.mul(den, f.sub(xi as u128, xk as u128));
        }
        f.mul(num, f.inv(den))
    }).collect()
}

/// Evaluates the interpolation of (points, values) at x, coordinate-wise.
pub fn interpolate(points: &[u64], values: &[&[u128]], x: u128) -> Vec<u128> {
    let f = fq();
    let w: Vec<u128> = lagrange_weights(points, x).into_iter().map(|v| f.to_mont(v)).collect();
    let dim = values[0].len();
    assert!(values.iter().all(|v| v.len() == dim), "share vectors differ in length");
    (0..dim).map(|c| {
        let mut acc = 0u128;
        for (wi, v) in w.iter().zip(values) { acc = f.add(acc, f.mont_mul(*wi, v[c])); }
        acc
    }).collect()
}

/// True iff every coordinate of the given points lies on one polynomial of degree below r.
/// Exactly r points are always consistent.
pub fn consistent(points: &[u64], values: &[&[u128]], r: usize) -> bool {
    assert_eq!(points.len(), values.len());
    if points.len() < r { return false; }
    let f = fq();
    let (base_pts, extra_pts) = points.split_at(r);
    let base_vals = &values[..r];
    for (e, &xe) in extra_pts.iter().enumerate() {
        let w: Vec<u128> = lagrange_weights(base_pts, xe as u128).into_iter().map(|v| f.to_mont(v)).collect();
        let target = values[r + e];
        for c in 0..target.len() {
            let mut acc = 0u128;
            for (wi, v) in w.iter().zip(base_vals) { acc = f.add(acc, f.mont_mul(*wi, v[c])); }
            if acc != target[c] { return false; }
        }
    }
    true
}

/// Reconstructs the secret from at least r points after checking that all of them are consistent.
pub fn reconstruct(points: &[u64], values: &[&[u128]], r: usize) -> Option<Vec<u128>> {
    if !consistent(points, values, r) { return None; }
    Some(interpolate(&points[..r], &values[..r], 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn any_r_points_reconstruct_and_extras_check() {
        let mut rng = ChaCha20Rng::from_seed([1; 32]);
        let (m, r) = (8, 6);
        let secret: Vec<u128> = (0..5).map(|_| random_element(&mut rng)).collect();
        let shares = share_vector(&secret, r, m, &mut rng);
        let all: Vec<u64> = (1..=m as u64).collect();
        let vals: Vec<&[u128]> = shares.iter().map(|s| s.as_slice()).collect();
        assert_eq!(reconstruct(&all, &vals, r).unwrap(), secret);
        let pts = [8u64, 2, 5, 7, 1, 3];
        let sub: Vec<&[u128]> = pts.iter().map(|&j| shares[j as usize - 1].as_slice()).collect();
        assert_eq!(reconstruct(&pts, &sub, r).unwrap(), secret);
        let mut bad = shares.clone();
        bad[3][2] = fq().add(bad[3][2], 1);
        let badv: Vec<&[u128]> = bad.iter().map(|s| s.as_slice()).collect();
        assert!(!consistent(&all, &badv, r));
        // Exactly r points never detect anything.
        assert!(consistent(&all[..r], &badv[..r], r));
    }

    #[test]
    fn sharing_is_linear() {
        let mut rng = ChaCha20Rng::from_seed([2; 32]);
        let f = fq();
        let (m, r) = (5, 4);
        let a = vec![random_element(&mut rng); 3];
        let b = vec![random_element(&mut rng); 3];
        let sa = share_vector(&a, r, m, &mut rng);
        let sb = share_vector(&b, r, m, &mut rng);
        let sum: Vec<Vec<u128>> = sa.iter().zip(&sb).map(|(x, y)| x.iter().zip(y).map(|(u, v)| f.add(*u, *v)).collect()).collect();
        let pts: Vec<u64> = (1..=m as u64).collect();
        let vals: Vec<&[u128]> = sum.iter().map(|s| s.as_slice()).collect();
        let want: Vec<u128> = a.iter().zip(&b).map(|(u, v)| f.add(*u, *v)).collect();
        assert_eq!(reconstruct(&pts, &vals, r).unwrap(), want);
    }
}
