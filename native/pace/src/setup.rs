//! Parameter profiles and committee construction shared by tests, vectors and benchmarks.

use crate::accountant::AccountantConfig;
use crate::policy::LedgerRecalibration;
use crate::codec::Codec;
use crate::crypto::{Identity, Transcript};
use crate::lwr::{LwrParams, Structure};
use crate::protocol::{Client, Config, Member, Public};
use crate::server::Committee;
use rand_core::{CryptoRng, RngCore};
use serde::Serialize;
use std::sync::Arc;

#[derive(Clone, Debug, Serialize)]
pub struct Profile {
    pub name: String,
    pub structure: Structure,
    pub n: usize,
    /// Statistical padding parameter: B >= d_max (N_max - 1) 2^lambda_s.
    pub lambda_s: u32,
    /// Largest vector and input count the profile's padding and estimate cover.
    pub d_max: usize,
    pub n_max: u128,
    /// Application modulus M: the opened sum is exact while |sum| < M/2.
    pub m_app: u128,
}

impl Profile {
    /// Ring-LWR, n = 4096, 40-bit statistical padding for d <= 45,054 and N <= 1,032.
    pub fn pace128_ring() -> Self {
        Profile { name: "pace128-ring".into(), structure: Structure::Ring, n: 4096, lambda_s: 40, d_max: 45_054, n_max: 1032, m_app: 65537 }
    }
    /// Ring-LWR, n = 8192, 40-bit statistical padding for d <= 2^20 and N <= 1,032 (million-parameter models).
    pub fn pace128_ring_large() -> Self {
        Profile { name: "pace128-ring-large".into(), structure: Structure::Ring, n: 8192, lambda_s: 40, d_max: 1 << 20, n_max: 1032, m_app: 65537 }
    }
    /// Uniform LWR with OPA's published seed dimension and a p near OPA's 2^53.
    pub fn opa_uniform() -> Self {
        Profile { name: "opa-uniform".into(), structure: Structure::Uniform, n: 2048, lambda_s: 0, d_max: 45_054, n_max: 1032, m_app: 65537 }
    }
    /// Functional parameters for tests only (no security).
    pub fn toy(structure: Structure) -> Self {
        Profile { name: "toy".into(), structure, n: 64, lambda_s: 0, d_max: 64, n_max: 64, m_app: 65537 }
    }

    /// The same profile with application modulus `m_app`; the padding is unchanged, so p grows with M.
    pub fn with_app_modulus(mut self, m_app: u128) -> Self { self.m_app = m_app; self }

    pub fn codec(&self) -> Codec {
        let b = if self.name == "opa-uniform" {
            // p = M N_max B closest to 2^53 from below.
            (1u128 << 53) / (self.m_app * self.n_max)
        } else {
            Codec::padding_for(self.d_max, self.n_max, self.lambda_s).max(16)
        };
        Codec::new(self.m_app, self.n_max, b)
    }
}

#[derive(Clone, Debug)]
pub struct Setup {
    pub m: usize,
    pub f_p: usize,
    pub d_p: usize,
    pub k: usize,
    pub d: usize,
    pub kappa: usize,
    pub sampling_rate: f64,
    pub epsilon_max: f64,
    /// Fixed Renyi order of the accountant and the delta of its DP conversion.
    pub alpha: u32,
    pub delta: f64,
    /// Tighter RDP-to-DP conversion (AccountantConfig::improved_conversion).
    pub improved_conversion: bool,
    pub policy_sigma_milli: u64,
    pub recalibration: Option<LedgerRecalibration>,
    pub sensitivity: u64,
    pub zero_noise: bool,
    /// T_c, the cap on committed records.
    pub max_records: u64,
}

impl Setup {
    pub fn small() -> Self {
        Setup { m: 8, f_p: 1, d_p: 0, k: 10, d: 32, kappa: 2, sampling_rate: 1.0, epsilon_max: 10.0, alpha: 8, delta: 1e-5,
                improved_conversion: false, policy_sigma_milli: 2045, recalibration: None, sensitivity: 8,
                zero_noise: false, max_records: 1000 }
    }
}

pub fn build<R: RngCore + CryptoRng>(profile: &Profile, s: &Setup, clients: usize, rng: &mut R) -> (Committee, Vec<Client>) {
    let codec = profile.codec();
    let mut matrix_seed = [0u8; 32];
    rng.fill_bytes(&mut matrix_seed);
    let cfg = Config {
        m: s.m, f_p: s.f_p, d_p: s.d_p, k: s.k, kappa: s.kappa,
        lwr: LwrParams { structure: profile.structure, n: profile.n, d: s.d, p: codec.p(), matrix_seed },
        codec,
        accountant: AccountantConfig { alpha: s.alpha, sampling_rate: s.sampling_rate, epsilon_max: s.epsilon_max, delta: s.delta,
                                       sigma_milli_min: 300, sigma_milli_max: s.recalibration.map_or(50_000, |p| p.max_sigma_milli),
                                       zeta: crate::accountant::zeta_bound(s.d, s.m - s.f_p - s.d_p, 2.0),
                                       improved_conversion: s.improved_conversion },
        policy_sigma_milli: s.policy_sigma_milli, recalibration: s.recalibration,
        sensitivity: s.sensitivity, zero_noise_for_tests: s.zero_noise,
        max_records: s.max_records,
    };
    let identities: Vec<Identity> = (0..s.m).map(|_| Identity::generate(rng)).collect();
    let roster = identities.iter().map(|i| i.public()).collect();
    let cl: Vec<Client> = (0..clients as u64).map(|i| Client::generate(i, rng)).collect();
    let keys = cl.iter().map(|c| (c.id, c.key.verifying_key())).collect();
    let public = Arc::new(Public::new(cfg, roster, keys));
    let members = identities.into_iter().enumerate().map(|(j, id)| Member::new(j as u64 + 1, id, Arc::clone(&public))).collect();
    (Committee { public, members, online: vec![true; s.m], aborts: vec![0; s.m], abort_history: Default::default() }, cl)
}

pub fn label(round: u64) -> crate::crypto::Hash { Transcript::new("pace-label").u64(round).finish() }
