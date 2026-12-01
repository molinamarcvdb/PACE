//! Byzantine / faulty privatiser wrapper for adversarial security tests.
//!
//! [`Member`] implements the purely honest PACE protocol. [`FaultyMember`] wraps an honest
//! [`Member`] and injects adversarial deviations (`Behaviour`) on its boundary, implementing
//! [`MemberApi`](crate::server::MemberApi) so `Committee<FaultyMember>` exercises the identical
//! server and honest-member verification code.

use super::input::{protect, Input, InputMeta, ProtectOptions, Role};
use super::member::{Member, OwnNoise, Refusal};
use super::messages::*;
use super::Public;
use crate::crypto::Hash;
use crate::field::fq;
use crate::noise::DiscreteGaussian;
use crate::server::{Committee, MemberApi};
use rand_core::{OsRng, RngCore};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Adversarial deviations for security and liveness tests.
/// `Equivocate` models a corrupt member colluding with the server to sign every buffer proposal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Behaviour {
    #[default]
    Honest,
    WithholdOpening,
    LieInCheck,
    WrongOpeningShare,
    InconsistentNoiseSharing,
    InconsistentCheckMasks,
    Equivocate,
}

/// Wraps an honest [`Member`] and applies [`Behaviour`] faults to outgoing actions.
/// Derefs to [`Member`] so tests can inspect committed `ledgers`, `retired`, `state`, etc.
pub struct FaultyMember {
    pub inner: Member,
    pub behaviour: Behaviour,
}

impl FaultyMember {
    pub fn new(inner: Member, behaviour: Behaviour) -> Self {
        FaultyMember { inner, behaviour }
    }

    pub fn admit(&mut self, proposal: &BufferProposal) -> Result<Vote, Refusal> {
        if self.behaviour == Behaviour::Equivocate {
            // Reset any previously admitted buffer / prepare vote so the corrupt member signs
            // conflicting proposals for the same predecessor state.
            self.inner.active = None;
            self.inner.prepare_vote = None;
        }
        self.inner.admit(proposal)
    }

    /// A corrupt `Equivocate` member signs every record it is shown, in every view.
    pub fn prepare_in(&mut self, record: &ReleaseRecord, view: u64) -> Result<Vote, Refusal> {
        self.prepare_with(record, view, None, None)
    }

    pub fn prepare_with(
        &mut self,
        record: &ReleaseRecord,
        view: u64,
        justification: Option<&Certificate<PrepareCert>>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        if self.behaviour == Behaviour::Equivocate {
            self.inner.prepare_vote = None;
        }
        self.inner.prepare_with(record, view, justification, inputs)
    }

    pub fn prepare(&mut self, record: &ReleaseRecord) -> Result<Vote, Refusal> {
        self.prepare_in(record, 0)
    }

    pub fn contribute_noise(
        &mut self,
        cert: &Certificate<BufferCert>,
    ) -> Result<Arc<Input>, Refusal> {
        if !matches!(
            self.behaviour,
            Behaviour::InconsistentNoiseSharing | Behaviour::InconsistentCheckMasks
        ) {
            return self.inner.contribute_noise(cert);
        }
        let public = Arc::clone(&self.inner.public);
        let cfg = &public.cfg;
        let round = self.inner.round;
        let index = self.inner.index;
        let adm = self.inner.active.as_mut().ok_or(Refusal::WrongState)?;
        if !cert.verify(&public, &adm.b_t) {
            return Err(Refusal::BadCertificate);
        }
        if let Some(own) = &adm.own_noise {
            return Ok(Arc::clone(&own.input));
        }
        let mut rng = OsRng;
        let z: Vec<i64> = if cfg.zero_noise_for_tests {
            vec![0; cfg.lwr.d]
        } else {
            let s = adm.sigma_milli as u128 * cfg.sensitivity as u128;
            DiscreteGaussian::new(s * s, 1_000_000 * cfg.h_min() as u128)
                .sample_vec(cfg.lwr.d, &mut rng)
        };
        let mut upload_id = [0u8; 16];
        rng.fill_bytes(&mut upload_id);
        let meta = InputMeta {
            role: Role::Noise(index),
            upload_id,
            label: adm.b_t,
            model_version: round,
            sigma_milli: adm.sigma_milli,
        };
        // Corrupt either the first LWR seed coordinate or the first check-mask coordinate.
        let corrupt_coord = if self.behaviour == Behaviour::InconsistentCheckMasks {
            cfg.lwr.n + 1
        } else {
            0
        };
        let input = Arc::new(protect(
            &public,
            meta,
            &z,
            &self.inner.identity.signing,
            &ProtectOptions {
                check_masks: cfg.kappa,
                corrupt_share_of: Some(0),
                corrupt_one: false,
                corrupt_coord,
            },
            &mut rng,
        ));
        adm.own_noise = Some(OwnNoise {
            input: Arc::clone(&input),
            plaintext: z,
        });
        Ok(input)
    }

    pub fn check_values(
        &mut self,
        noise: &[Arc<Input>],
        noise_cert: &Certificate<NoiseListCert>,
    ) -> Result<CheckValue, Refusal> {
        let mut cv = self.inner.check_values(noise, noise_cert)?;
        if self.behaviour == Behaviour::LieInCheck {
            let f = fq();
            for v in &mut cv.values {
                *v = f.add(*v, 1);
            }
            let b_t = self.inner.active.as_ref().unwrap().b_t;
            let nd = noise_digest(&self.inner.public.pp, noise);
            cv.signature = self
                .inner
                .identity
                .sign(&check_message(&b_t, &nd, &cv.values));
        }
        Ok(cv)
    }

    pub fn open(
        &mut self,
        record: &Hash,
        cert: &Certificate<CommitCert>,
    ) -> Result<Option<OpeningResponse>, Refusal> {
        let resp = self.inner.open(record, cert)?;
        match self.behaviour {
            Behaviour::WithholdOpening => Ok(None),
            Behaviour::WrongOpeningShare => Ok(resp.map(|mut r| {
                r.values[0] = fq().add(r.values[0], 1);
                r.signature = self
                    .inner
                    .identity
                    .sign(&opening_message(record, &r.values));
                r
            })),
            _ => Ok(resp),
        }
    }
}

impl Deref for FaultyMember {
    type Target = Member;
    fn deref(&self) -> &Member {
        &self.inner
    }
}

impl DerefMut for FaultyMember {
    fn deref_mut(&mut self) -> &mut Member {
        &mut self.inner
    }
}

impl AsRef<Member> for Member {
    fn as_ref(&self) -> &Member {
        self
    }
}

impl AsRef<Member> for FaultyMember {
    fn as_ref(&self) -> &Member {
        &self.inner
    }
}

impl MemberApi for FaultyMember {
    fn admit(&mut self, p: &BufferProposal) -> Result<Vote, Refusal> {
        FaultyMember::admit(self, p)
    }
    fn contribute_noise(&mut self, c: &Certificate<BufferCert>) -> Result<Arc<Input>, Refusal> {
        FaultyMember::contribute_noise(self, c)
    }
    fn vote_noise(&mut self, n: &[Arc<Input>]) -> Result<Vote, Refusal> {
        self.inner.vote_noise(n)
    }
    fn check_values(
        &mut self,
        n: &[Arc<Input>],
        c: &Certificate<NoiseListCert>,
    ) -> Result<CheckValue, Refusal> {
        FaultyMember::check_values(self, n, c)
    }
    fn deal_fallback_masks(&mut self, nd: &Hash, n: usize) -> Result<MaskDeal, Refusal> {
        self.inner.deal_fallback_masks(nd, n)
    }
    fn vote_dealers(&mut self, nd: &Hash, d: &[MaskDeal]) -> Result<Vote, Refusal> {
        self.inner.vote_dealers(nd, d)
    }
    fn per_input_values(
        &mut self,
        nd: &Hash,
        d: &[MaskDeal],
        c: &Certificate<DealerSetCert>,
    ) -> Result<PerInputValues, Refusal> {
        self.inner.per_input_values(nd, d, c)
    }
    fn exclude_noise(&mut self, e: &[MisfitEvidence]) -> Result<(), Refusal> {
        self.inner.exclude_noise(e)
    }
    fn prepare_in(&mut self, r: &ReleaseRecord, view: u64) -> Result<Vote, Refusal> {
        FaultyMember::prepare_in(self, r, view)
    }
    fn prepare_with(
        &mut self,
        r: &ReleaseRecord,
        view: u64,
        j: Option<&Certificate<PrepareCert>>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        FaultyMember::prepare_with(self, r, view, j, inputs)
    }
    fn finalize(&mut self, r: &Hash, c: &Certificate<CommitCert>) -> Result<(), Refusal> {
        self.inner.finalize(r, c)
    }
    fn catch_up(
        &mut self,
        r: &ReleaseRecord,
        c: &Certificate<CommitCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<(), Refusal> {
        self.inner.catch_up(r, c, inputs)
    }
    fn commit_with(
        &mut self,
        r: &ReleaseRecord,
        c: &Certificate<PrepareCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        self.inner.commit_with(r, c, inputs)
    }
    fn enter_view(&mut self, view: u64) {
        self.inner.enter_view(view)
    }
    fn vote_status(&mut self) -> (u64, bool) {
        self.inner.vote_status()
    }
    fn pending_commit(&mut self) -> Option<PendingCommit> {
        self.inner.pending_commit()
    }
    fn open(
        &mut self,
        r: &Hash,
        c: &Certificate<CommitCert>,
    ) -> Result<Option<OpeningResponse>, Refusal> {
        FaultyMember::open(self, r, c)
    }
    fn state(&mut self) -> Hash {
        self.inner.state
    }
    fn expected_successor(&mut self) -> Option<Hash> {
        self.inner.expected_successor()
    }
    fn admitted_sigma(&mut self) -> Option<u64> {
        self.inner.admitted_sigma()
    }
}

impl Committee<Member> {
    /// Wraps every honest [`Member`] in a [`FaultyMember`] (initially `Behaviour::Honest`) so
    /// adversarial tests can inject Byzantine faults on individual members.
    pub fn into_faulty(self) -> Committee<FaultyMember> {
        Committee {
            public: self.public,
            members: self
                .members
                .into_iter()
                .map(|m| FaultyMember::new(m, Behaviour::Honest))
                .collect(),
            online: self.online,
            aborts: self.aborts,
            abort_history: self.abort_history,
        }
    }
}

impl Committee<FaultyMember> {
    /// Certified handoff from a committee with faulty members to a fresh honest successor committee.
    pub fn hand_off(
        &mut self,
        next: Arc<Public>,
        identities: Vec<crate::crypto::Identity>,
        epoch: u64,
    ) -> Result<Committee<Member>, &'static str> {
        use rayon::prelude::*;
        let old = Arc::clone(&self.public);
        let q = old.cfg.quorum();
        let online = self.online.clone();
        let first_idx = online.iter().position(|o| *o).unwrap();
        let snap = self.members[first_idx].snapshot();
        let predecessor = self.members[first_idx].state;
        let h = Handoff {
            epoch,
            predecessor,
            snapshot: snap.digest(),
            old_pp: old.pp,
            new_pp: next.pp,
        };
        let votes: Vec<Vote> = self
            .members
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| online[*i])
            .filter_map(|(_, m)| m.prepare_handoff(&h, &next).ok())
            .collect();
        let prep = Certificate::from_votes(&h.digest(), votes, q)
            .ok_or("no handoff prepare certificate")?;
        let acks: Vec<Vote> = self
            .members
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| online[*i])
            .filter_map(|(_, m)| m.commit_handoff(&h, &prep).ok())
            .collect();
        let cert =
            Certificate::from_votes(&h.digest(), acks, q).ok_or("no handoff commit certificate")?;
        if identities.len() != next.cfg.m {
            return Err("roster size");
        }
        let members = identities
            .into_iter()
            .enumerate()
            .map(|(j, id)| {
                Member::from_handoff(j as u64 + 1, id, Arc::clone(&next), &old, &h, &cert, &snap)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "incoming member rejected the handoff")?;
        let m = next.cfg.m;
        let (aborts, abort_history) = self.carried_aborts(&next);
        Ok(Committee {
            public: next,
            members,
            online: vec![true; m],
            aborts,
            abort_history,
        })
    }
}

/// A malicious server's envelope forgery, for tests of the envelope binding. Every envelope of
/// `honest` is replaced by one sealed to the same member under the same context, carrying a fresh
/// sharing of key material for `values`, so each one decrypts. The metadata, envelope digests and
/// signature stay the honest dealer's. Returns the input as the server sends it to members, with
/// the honest masked vector, and the server's own copy, whose masked vector protects `values`
/// under the forged key material.
pub fn forge_envelopes(public: &Public, honest: &Input, values: &[i64]) -> (Input, Input) {
    let check_masks = match honest.meta.role {
        Role::Client(_) => 0,
        Role::Noise(_) => public.cfg.kappa,
    };
    let key = ed25519_dalek::SigningKey::generate(&mut OsRng);
    let opts = ProtectOptions { check_masks, corrupt_share_of: None, corrupt_one: false, corrupt_coord: 0 };
    let forged = protect(public, honest.meta.clone(), values, &key, &opts, &mut OsRng);
    let sent = Input { envelopes: forged.envelopes.clone(), ..honest.clone() };
    let kept = Input { masked: forged.masked, envelopes: forged.envelopes, ..honest.clone() };
    (sent, kept)
}
