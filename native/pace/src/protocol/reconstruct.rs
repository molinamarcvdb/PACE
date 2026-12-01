//! Server-side check-certificate search, misfit evidence extraction, and Shamir aggregate reconstruction.

use super::input::Input;
use super::messages::{
    aggregate_masked, noise_digest, opening_message, CheckValue, MisfitEvidence, OpeningResponse,
    PerInputValues, ReleaseRecord,
};
use super::{Config, Public};
use crate::crypto::{self, Hash, Transcript};
use crate::hashmask;
use crate::shamir;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq)]
pub enum OpenError { TooFewConsistent, Decode }

/// The server's reconstruction: r + f_p signed, mutually consistent responses for one record,
/// all from members of its check certificate `check_members`. Responses from other members are
/// ignored: their shares of a corrupt input need not be consistent.
pub fn reconstruct_aggregate(public: &Public, record: &Hash, check_members: &[u64], responses: &[OpeningResponse],
                             inputs: &[&Input]) -> Result<Vec<i64>, OpenError> {
    let cfg = &public.cfg;
    let r = cfg.threshold();
    let mut valid: Vec<&OpeningResponse> = Vec::new();
    let mut seen = BTreeSet::new();
    for x in responses {
        if &x.record == record && x.values.len() == cfg.lwr.n + inputs.len() && check_members.contains(&x.member)
            && seen.insert(x.member)
            && crypto::verify(&public.roster[x.member as usize - 1].verifying, &opening_message(record, &x.values), &x.signature) {
            valid.push(x);
        }
    }
    let set = find_consistent(&valid, cfg.n_open(), r, cfg.f_p).ok_or(OpenError::TooFewConsistent)?;
    let pts: Vec<u64> = set.iter().map(|x| x.member).collect();
    let vals: Vec<&[u128]> = set.iter().map(|x| x.values.as_slice()).collect();
    let secrets = shamir::interpolate(&pts[..r], &vals[..r], 0);
    let (seed_sum, hash_secrets) = secrets.split_at(cfg.lwr.n);
    let p = cfg.lwr.p;
    let mut opened = aggregate_masked(p, inputs);
    for (o, g) in opened.iter_mut().zip(public.gen.expand(seed_sum)) { *o = (*o + p - g) % p; }
    for (x, b) in inputs.iter().zip(hash_secrets) {
        for (o, h) in opened.iter_mut().zip(hashmask::expand(&x.hash_context(&public.pp), *b, p, cfg.lwr.d)) { *o = (*o + p - h) % p; }
    }
    let residues = cfg.codec.decode(&opened, inputs.len() as u128).map_err(|_| OpenError::Decode)?;
    Ok(residues.into_iter().map(|v| cfg.codec.center(v)).collect())
}

/// Finds `size` responses on one polynomial of degree below r, leaving out at most `max_bad`.
fn find_consistent<'a, T: HasPoint>(items: &[&'a T], size: usize, r: usize, max_bad: usize) -> Option<Vec<&'a T>> {
    if items.len() < size { return None; }
    let try_set = |set: &[&'a T]| {
        let pts: Vec<u64> = set.iter().map(|x| x.point()).collect();
        let vals: Vec<&[u128]> = set.iter().map(|x| x.values()).collect();
        shamir::consistent(&pts, &vals, r)
    };
    for drop in 0..=max_bad.min(items.len() - size) {
        let mut found = None;
        for_each_combination(items.len(), drop, &mut |out: &[usize]| {
            if found.is_some() { return; }
            let set: Vec<&'a T> = items.iter().enumerate().filter(|(i, _)| !out.contains(i)).map(|(_, x)| *x).take(size).collect();
            if set.len() == size && try_set(&set) { found = Some(set); }
        });
        if found.is_some() { return found; }
    }
    None
}

fn for_each_combination(n: usize, k: usize, f: &mut dyn FnMut(&[usize])) {
    fn rec(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, f: &mut dyn FnMut(&[usize])) {
        if cur.len() == k { f(cur); return; }
        for i in start..n { cur.push(i); rec(i + 1, n, k, cur, f); cur.pop(); }
    }
    rec(0, n, k, &mut Vec::new(), f);
}

pub trait HasPoint { fn point(&self) -> u64; fn values(&self) -> &[u128]; }
impl HasPoint for OpeningResponse { fn point(&self) -> u64 { self.member } fn values(&self) -> &[u128] { &self.values } }
impl HasPoint for CheckValue { fn point(&self) -> u64 { self.member } fn values(&self) -> &[u128] { &self.values } }

/// The server's search for a check certificate: the largest set of received check values on one
/// polynomial (leaving out at most f_p), of at least r + f_p members. A larger certificate lets
/// more of its members drop out before the opening.
pub fn find_check_certificate(cfg: &Config, values: &[CheckValue]) -> Option<Vec<CheckValue>> {
    // Malformed values (wrong length, index or a repeated member) are ignored, not trusted.
    let mut seen = BTreeSet::new();
    let refs: Vec<&CheckValue> = values.iter()
        .filter(|v| v.values.len() == cfg.kappa && v.member >= 1 && v.member as usize <= cfg.m && seen.insert(v.member))
        .collect();
    for drop in 0..=cfg.f_p {
        if refs.len() < cfg.n_open() + drop { break; }
        if let Some(v) = find_consistent(&refs, refs.len() - drop, cfg.threshold(), drop) {
            return Some(v.into_iter().cloned().collect());
        }
    }
    None
}

/// Builds misfit evidence from per-input values: inputs whose r + 1 values lie on no low-degree polynomial.
pub fn find_misfits(cfg: &Config, values: &[PerInputValues]) -> Vec<MisfitEvidence> {
    // Evidence must use values from one dealer set; take the largest group.
    let mut groups: BTreeMap<Hash, Vec<PerInputValues>> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for v in values.iter().filter(|v| v.member >= 1 && v.member as usize <= cfg.m && seen.insert(v.member)) {
        groups.entry(v.dealer_set).or_default().push(v.clone());
    }
    let Some(values) = groups.into_values().max_by_key(|g| g.len()) else { return vec![] };
    // Values of another length than the group's usual one are ignored.
    let mut lens: BTreeMap<usize, usize> = BTreeMap::new();
    for v in &values { *lens.entry(v.values.len()).or_default() += 1; }
    let inputs = lens.into_iter().max_by_key(|(_, n)| *n).map_or(0, |(l, _)| l);
    let values: Vec<PerInputValues> = values.into_iter().filter(|v| v.values.len() == inputs).collect();
    let values = values.as_slice();
    let r = cfg.threshold();
    let mut out = Vec::new();
    for a in 0..inputs {
        // Any r + 1 values that fail to fit suffice. The first r values fix the only polynomial of
        // degree below r through them, so the input misfits exactly when some later value is off
        // it, and those r + 1 values are the evidence: linear in m instead of a subset search.
        let mut found = None;
        if values.len() > r {
            let pts: Vec<u64> = values.iter().map(|v| v.member).collect();
            let vals: Vec<Vec<u128>> = values.iter().map(|v| vec![v.values[a]]).collect();
            for j in r..values.len() {
                let idx: Vec<usize> = (0..r).chain(std::iter::once(j)).collect();
                let p: Vec<u64> = idx.iter().map(|&i| pts[i]).collect();
                let refs: Vec<&[u128]> = idx.iter().map(|&i| vals[i].as_slice()).collect();
                if !shamir::consistent(&p, &refs, r) { found = Some(idx); break; }
            }
        }
        if let Some(idx) = found {
            out.push(MisfitEvidence { input: a, values: idx.iter().map(|&i| {
                let v = &values[i];
                (v.member, v.values[a], v.signature, v.values.clone(), v.dealer_set)
            }).collect() });
        }
        if out.len() > 64 { break; }
    }
    out
}

/// Builds a release record from the admitted buffer, noise set and check certificate.
pub fn release_record(public: &Public, members_successor: Hash, b_t: Hash, noise: &[Arc<Input>],
                      check: Vec<CheckValue>, sigma_milli: u64, uploads: &[Arc<Input>]) -> ReleaseRecord {
    let inputs: Vec<&Input> = uploads.iter().map(|u| u.as_ref()).chain(noise.iter().map(|x| x.as_ref())).collect();
    let agg = aggregate_masked(public.cfg.lwr.p, &inputs);
    ReleaseRecord {
        b_t, noise_digest: noise_digest(&public.pp, noise), check, sigma_milli,
        aggregate_digest: Transcript::new("pace-aggregate").elements(&agg).finish(), successor: members_successor,
    }
}
