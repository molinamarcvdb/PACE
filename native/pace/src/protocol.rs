//! The PACE committee protocol without proof levers.
//!
//! Submodules:
//! - [`input`]: `Client` uploads, OPA-style LWR + hash masking, and Shamir-shared envelopes (`Input`).
//! - [`messages`]: Wire messages, quorum certificates, public challenges, and handoff snapshots.
//! - [`member`]: Purely honest single-privatiser state machine (`Member`).
//! - [`faulty`]: Adversarial wrapper (`FaultyMember`, `Behaviour`) for Byzantine security tests.
//! - [`reconstruct`]: Server-side consistency-check search, fallback misfit evidence, and reconstruction.

pub mod faulty;
pub mod input;
pub mod member;
pub mod messages;
pub mod reconstruct;

pub use faulty::*;
pub use input::*;
pub use member::*;
pub use messages::*;
pub use reconstruct::*;

use crate::accountant::AccountantConfig;
use crate::codec::Codec;
use crate::crypto::{Hash, PublicIdentity, Transcript};
use crate::lwr::{LwrParams, MaskGenerator};
use crate::policy::LedgerRecalibration;
use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------- configuration

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub m: usize,
    /// Corrupt-privatiser bound f_p and offline bound d_p, with f_p + d_p < m/3.
    pub f_p: usize,
    pub d_p: usize,
    /// Buffer size K.
    pub k: usize,
    /// Number of consistency-check challenges.
    pub kappa: usize,
    pub lwr: LwrParams,
    pub codec: Codec,
    pub accountant: AccountantConfig,
    pub policy_sigma_milli: u64,
    #[serde(default)]
    pub recalibration: Option<LedgerRecalibration>,
    /// l2 sensitivity of the quantised sum in integer units.
    pub sensitivity: u64,
    /// Test switch: honest privatisers protect zero noise (the privacy claim then does not hold).
    pub zero_noise_for_tests: bool,
    /// T_c: members prepare at most this many records in total, which bounds the execution's
    /// statistical simulation error.
    pub max_records: u64,
}

impl Config {
    /// A successor committee's configuration may change the roster size only: every other
    /// security parameter (thresholds' inputs, check, LWR, codec, accountant, noise, T_c) stays.
    pub fn same_security(&self, next: &Config) -> bool {
        let same = |a: &Config| {
            (
                a.f_p,
                a.d_p,
                a.k,
                a.kappa,
                a.lwr.clone(),
                a.codec,
                a.accountant,
                a.policy_sigma_milli,
                a.sensitivity,
                a.zero_noise_for_tests,
                a.max_records,
                a.recalibration,
            )
        };
        same(self) == same(next)
            && 3 * (next.f_p + next.d_p) < next.m
            && next.n_open() + next.d_p <= next.m
    }

    pub fn threshold(&self) -> usize {
        2 * self.m / 3 + 1
    }
    pub fn quorum(&self) -> usize {
        self.threshold()
    }
    /// Opening size: r + f_p consistent responses from members of the check certificate, whose
    /// honest members hold consistent shares of every input, so any such set fixes one value.
    pub fn n_open(&self) -> usize {
        self.threshold() + self.f_p
    }
    pub fn h_min(&self) -> usize {
        self.m - self.f_p - self.d_p
    }
    /// Ensure each discrete-Gaussian share has scale at least two integer units.
    pub(crate) fn share_scale_floor(&self) -> u64 {
        (2000.0 * (self.h_min() as f64).sqrt() / self.sensitivity as f64).ceil() as u64
    }
    pub fn validate(&self) {
        assert!(
            self.m >= 4 && 3 * (self.f_p + self.d_p) < self.m,
            "need f_p + d_p < m/3"
        );
        assert!(
            self.n_open() + self.d_p <= self.m,
            "need r + f_p + d_p <= m"
        );
        assert!(
            self.k + self.m <= self.codec.n_max as usize,
            "codec input bound too small"
        );
        assert_eq!(
            self.codec.p(),
            self.lwr.p,
            "codec and LWR must use the same p"
        );
        assert!(self.kappa >= 1);
        if let Some(policy) = self.recalibration {
            assert!(policy.warmup_releases < policy.horizon && policy.horizon <= self.max_records);
            assert!(
                policy.max_sigma_milli == self.accountant.sigma_milli_max
                    && policy.max_sigma_milli <= 50_000
            );
            assert!(
                self.share_scale_floor()
                    .max(self.accountant.sigma_milli_min)
                    .max(self.policy_sigma_milli)
                    <= policy.max_sigma_milli
            );
        }
    }
    /// Bytes per masked coordinate on the wire.
    pub fn masked_bytes(&self) -> usize {
        (128 - (self.lwr.p - 1).leading_zeros()).div_ceil(8) as usize
    }
    pub fn digest(&self) -> Hash {
        Transcript::new("pace-config")
            .bytes(serde_json::to_string(self).unwrap().as_bytes())
            .finish()
    }
}

/// Public parameters every party holds: configuration, roster and client keys.
pub struct Public {
    pub cfg: Config,
    pub gen: MaskGenerator,
    pub roster: Vec<PublicIdentity>,
    pub clients: BTreeMap<u64, VerifyingKey>,
    pub pp: Hash,
}

impl Public {
    pub fn new(
        cfg: Config,
        roster: Vec<PublicIdentity>,
        clients: BTreeMap<u64, VerifyingKey>,
    ) -> Self {
        cfg.validate();
        assert_eq!(roster.len(), cfg.m);
        let mut t = Transcript::new("pace-public-parameters");
        t.bytes(&cfg.digest());
        for r in &roster {
            t.bytes(r.verifying.as_bytes()).bytes(r.kem.as_bytes());
        }
        for (id, k) in &clients {
            t.u64(*id).bytes(k.as_bytes());
        }
        let pp = t.finish();
        Public {
            gen: MaskGenerator::new(cfg.lwr.clone()),
            cfg,
            roster,
            clients,
            pp,
        }
    }
}
