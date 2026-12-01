//! Single-privatiser state machine: buffer admission, noise contribution, consistency checks,
//! commit-before-open ledger accounting, and committee handoff.

use super::input::{
    protect, signed_message, vector_matches, Input, InputMeta, InputShare, ProtectOptions, Role,
};
use super::messages::*;
use super::Public;
use crate::crypto::{self, Envelope, Hash, Identity, Transcript};
use crate::field::{fq, read_elements, write_elements, ELEMENT_BYTES};
use crate::noise::DiscreteGaussian;
use crate::policy::PolicyState;
use crate::shamir::{self, random_element};
use rand_core::{OsRng, RngCore};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    WrongState,
    AlreadyVoted,
    BadUpload(usize, &'static str),
    BadCertificate,
    BadNoise(&'static str),
    BadCheck,
    Mismatch(&'static str),
    NotCommitted,
    Retired,
    HandedOff,
    RecordLimit,
    /// A vote or certificate from a view below this member's current one.
    StaleView,
    /// This member committed the previous record and has not yet seen its commit certificate.
    NotFinal,
    /// The record is final here and this member sent no commit vote for it in that view. It
    /// resends only the vote it sent, so it never signs a commit vote in another view.
    AlreadyFinal,
    /// A remote member refused; the reason travels as text.
    Remote,
}

/// This member's own protected noise input for the active buffer.
pub(super) struct OwnNoise {
    pub(super) input: Arc<Input>,
    pub(super) plaintext: Vec<i64>,
}

/// Released per-input fallback transcript bound to a certified dealer set.
struct ReleasedFallback {
    dealer_set: Hash,
    response: PerInputValues,
}

/// Per-noise-list fallback state (at most one mask dealing, one dealer-set vote, and one release).
#[derive(Default)]
struct FallbackState {
    own_deal: Option<MaskDeal>,
    dealer_vote: Option<Hash>,
    released: Option<ReleasedFallback>,
}

/// A certified noise list for which this member has verified shares and released check values.
struct CheckedNoise {
    digest: Hash,
    inputs: Vec<Arc<Input>>,
    shares: Vec<InputShare>,
    /// This member's released check values. A list rebuilt to commit a certified record that
    /// the member did not check itself has none.
    check_response: Option<CheckValue>,
    fallback: FallbackState,
}

/// What the last commit (of a release record or a handoff) changed, kept until the commit is
/// known to be final. A member returns to the predecessor state only when a prepare
/// certificate from a later view certifies another record for that state. Quorum intersection
/// rules this out once this record has a commit certificate from a view up to that one. The
/// record may still be certified in a later view, in which case the member never opened it,
/// the certificate's honest signers keep its charges, and the member catches up from it.
struct Undo {
    digest: Hash,
    view: u64,
    predecessor: Hash,
    round: u64,
    handoff: bool,
    policy_state: Option<PolicyState>,
    ledgers: Vec<(u64, Option<u64>)>,
    retired: Vec<u64>,
    consumed: Vec<(u64, [u8; 16])>,
    seen_masked: Vec<Hash>,
    seen_envelopes: Vec<Hash>,
    last_noise: Option<Vec<i64>>,
    abandoned: HashSet<Hash>,
    active: Option<ActiveBuffer>,
    pending: Option<PendingCommit>,
}

/// Transient protocol state scoped to the currently admitted buffer `b_t` under `Member::state`.
pub(super) struct ActiveBuffer {
    pub(super) b_t: Hash,
    uploads: Vec<Arc<Input>>,
    client_shares: Vec<InputShare>,
    pub(super) sigma_milli: u64,
    policy_floor: u64,
    /// Roster members excluded from contributing noise to `b_t` due to verified misfit evidence.
    excluded_noise: BTreeSet<u64>,
    /// Statements of noise inputs already voted on for `b_t` (cannot be reused after an exclusion).
    spent_noise: HashSet<Hash>,
    pub(super) own_noise: Option<OwnNoise>,
    /// The single noise-list digest voted on in the current noise attempt.
    noise_vote: Option<Hash>,
    checked_noise: Option<CheckedNoise>,
    prepared: Option<ReleaseRecord>,
}

impl ActiveBuffer {
    fn new(
        b_t: Hash,
        uploads: Vec<Arc<Input>>,
        client_shares: Vec<InputShare>,
        sigma_milli: u64,
        policy_floor: u64,
    ) -> Self {
        ActiveBuffer {
            b_t,
            uploads,
            client_shares,
            sigma_milli,
            policy_floor,
            excluded_noise: BTreeSet::new(),
            spent_noise: HashSet::new(),
            own_noise: None,
            noise_vote: None,
            checked_noise: None,
            prepared: None,
        }
    }

    fn client_ids(&self) -> Vec<u64> {
        self.uploads
            .iter()
            .map(|u| match u.meta.role {
                Role::Client(c) => c,
                _ => unreachable!(),
            })
            .collect()
    }

    fn all_shares<'a>(&'a self, noise_shares: &'a [InputShare]) -> Vec<&'a InputShare> {
        self.client_shares
            .iter()
            .chain(noise_shares.iter())
            .collect()
    }

    /// Discards the current noise attempt after an exclusion while retaining `excluded_noise` and `spent_noise`.
    fn reset_noise_attempt(&mut self) {
        self.own_noise = None;
        self.noise_vote = None;
        self.checked_noise = None;
    }
}

pub struct Member {
    pub index: u64,
    pub(super) identity: Identity,
    pub(super) public: Arc<Public>,

    // --- Durable committed state (survives across releases) ---
    pub ledgers: BTreeMap<u64, u64>,
    pub retired: BTreeSet<u64>,
    pub round: u64,
    pub state: Hash,
    consumed: HashSet<(u64, [u8; 16])>,
    seen_masked: HashSet<Hash>,
    seen_envelopes: HashSet<Hash>,
    policy_state: Option<PolicyState>,
    /// Opening responses of every committed record, fixed at commit so earlier records can still
    /// be opened or retried after later ones commit.
    committed: BTreeMap<Hash, OpeningResponse>,
    /// The last commit vote this member sent for each committed record or handoff, with its
    /// view. A request to acknowledge a final record again gets this vote back, never a new one.
    commit_votes: BTreeMap<Hash, (u64, Vote)>,
    /// Set once this member's committee has handed its state to a successor committee.
    pub handed_off: Option<Hash>,

    /// The last commit, until it is known to be final.
    undo: Option<Undo>,

    // --- Transient state for the current `state` predecessor (cleared on commit/handoff) ---
    /// The voting view for `state`. Prepare and commit votes are bound to a view, so a member
    /// that has not committed may vote again in a later view.
    pub view: u64,
    /// One prepare vote per view of the predecessor `state` (shared by release records and handoffs).
    pub(super) prepare_vote: Option<Hash>,
    pub(super) active: Option<ActiveBuffer>,
    /// Buffers this member voted for and then left for another list of the same `state`. It never
    /// returns to one: its noise-list vote and check values for a buffer stay single-use.
    abandoned: HashSet<Hash>,

    /// Test hook: the plaintext noise vector of the last committed release.
    pub last_noise: Option<Vec<i64>>,
    /// Test hook, never set by the protocol: accept an envelope without comparing it to the
    /// digest that the dealer's signed statement binds. Only the envelope-binding attack test sets
    /// it, to show that the comparison is what keeps a server from replacing honest sharings.
    pub unbound_envelopes_for_tests: bool,
}

impl Member {
    pub fn new(index: u64, identity: Identity, public: Arc<Public>) -> Self {
        let state = Transcript::new("pace-genesis").bytes(&public.pp).finish();
        let policy_state = public
            .cfg
            .recalibration
            .map(|_| PolicyState::new(public.cfg.policy_sigma_milli));
        Member {
            index,
            identity,
            public,
            ledgers: BTreeMap::new(),
            retired: BTreeSet::new(),
            round: 0,
            state,
            consumed: HashSet::new(),
            seen_masked: HashSet::new(),
            seen_envelopes: HashSet::new(),
            policy_state,
            committed: BTreeMap::new(),
            commit_votes: BTreeMap::new(),
            handed_off: None,
            undo: None,
            view: 0,
            prepare_vote: None,
            active: None,
            abandoned: HashSet::new(),
            last_noise: None,
            unbound_envelopes_for_tests: false,
        }
    }

    fn slot(&self) -> usize {
        self.index as usize - 1
    }

    fn vote(&self, kind: VoteKind, payload: &Hash) -> Vote {
        Vote {
            member: self.index,
            signature: self.identity.sign(&kind.message(payload)),
        }
    }

    fn vote_in(&self, kind: VoteKind, payload: &Hash, view: u64) -> Vote {
        self.vote(kind, &view_payload(payload, view))
    }

    /// Signs a commit vote for `digest` in `view` and keeps it, so that a later request to
    /// acknowledge the record again is answered with this vote.
    fn send_commit(&mut self, kind: VoteKind, digest: &Hash, view: u64) -> Vote {
        let vote = self.vote_in(kind, digest, view);
        self.commit_votes.insert(*digest, (view, vote.clone()));
        vote
    }

    /// The re-acknowledgement of a final record or handoff: the stored commit vote, if the
    /// request is for the view it was sent in. Signing a new vote in another view would let the
    /// server build a commit certificate in a view where this member never locked, below a
    /// prepare certificate for another record.
    fn resend_commit(&self, digest: &Hash, view: u64) -> Result<Vote, Refusal> {
        match self.commit_votes.get(digest) {
            Some((v, vote)) if *v == view => Ok(vote.clone()),
            _ => Err(Refusal::AlreadyFinal),
        }
    }

    /// Moves to voting view `view` of the current state. A prepare vote binds only its view, so
    /// entering a later view frees the member to admit and prepare another record, unless it
    /// has committed one, in which case it is locked on that record (see `prepare_with`).
    pub fn enter_view(&mut self, view: u64) {
        if view > self.view {
            self.view = view;
            self.prepare_vote = None;
        }
    }

    /// The current view and whether this member has cast a prepare vote in it.
    pub fn vote_status(&self) -> (u64, bool) {
        (self.view, self.prepare_vote.is_some())
    }

    /// The record this member last committed, while no commit certificate for it has been seen.
    pub fn pending_commit(&self) -> Option<PendingCommit> {
        self.undo.as_ref()?.pending.clone()
    }

    /// Opens this member's envelope, which must match the digest the signed statement binds.
    fn open_share(&self, input: &Input, masks: usize) -> Option<InputShare> {
        let j = self.slot();
        let env = input.envelopes.get(j)?;
        if input.envelope_digests.len() != self.public.cfg.m
            || (!self.unbound_envelopes_for_tests && input.envelope_digests[j] != env.digest())
        {
            return None;
        }
        let plain = crypto::open(
            &self.identity,
            self.index,
            &input.envelope_context(&self.public.pp),
            env,
        )?;
        InputShare::decode(&plain, self.public.cfg.lwr.n, masks)
    }

    pub fn policy_floor(&self) -> u64 {
        let cfg = &self.public.cfg;
        let floor = cfg.share_scale_floor();
        if let (Some(policy), Some(state)) = (cfg.recalibration, &self.policy_state) {
            state.floor(
                policy,
                &cfg.accountant,
                self.round,
                floor.max(cfg.accountant.sigma_milli_min),
                cfg.k,
                self.public.clients.keys().copied(),
                &self.ledgers,
            )
        } else {
            cfg.policy_sigma_milli.max(floor)
        }
    }

    /// Clients affordable at the public floor. The honest scheduler uses this list; admission
    /// independently checks every proposed client even if the scheduler did not use it.
    pub fn planning(&self) -> (u64, Vec<u64>) {
        let floor = self.policy_floor();
        let clients = self
            .public
            .clients
            .keys()
            .copied()
            .filter(|c| {
                !self.retired.contains(c)
                    && self
                        .public
                        .cfg
                        .accountant
                        .admits(self.ledgers.get(c).copied().unwrap_or(0), floor)
            })
            .collect();
        (floor, clients)
    }

    fn sigma_for(&self, clients: &[u64], floor: u64) -> u64 {
        let acc = &self.public.cfg.accountant;
        clients
            .iter()
            .map(|c| {
                acc.min_noise(*self.ledgers.get(c).unwrap_or(&0))
                    .unwrap_or(u64::MAX)
            })
            .fold(floor, u64::max)
    }

    /// The admission checks on a buffer's uploads against this member's committed records. It
    /// returns this member's shares of them, the buffer's noise multiplier and the policy floor.
    fn check_uploads(
        &self,
        label: &Hash,
        uploads: &[Arc<Input>],
    ) -> Result<(Vec<InputShare>, u64, u64), Refusal> {
        let public = Arc::clone(&self.public);
        let cfg = &public.cfg;
        if uploads.is_empty() || uploads.len() > cfg.k {
            return Err(Refusal::BadUpload(0, "buffer size"));
        }
        let mut clients = BTreeSet::new();
        let (mut masked_seen, mut env_seen) = (HashSet::new(), HashSet::new());
        let mut shares = Vec::with_capacity(uploads.len());
        for (i, u) in uploads.iter().enumerate() {
            let Role::Client(c) = u.meta.role else {
                return Err(Refusal::BadUpload(i, "role"));
            };
            if !clients.insert(c) {
                return Err(Refusal::BadUpload(i, "duplicate client"));
            }
            if self.retired.contains(&c) {
                return Err(Refusal::BadUpload(i, "retired"));
            }
            if self.consumed.contains(&(c, u.meta.upload_id)) {
                return Err(Refusal::BadUpload(i, "consumed"));
            }
            if u.meta.label != *label
                || u.envelopes.len() != cfg.m
                || !vector_matches(cfg, u)
            {
                return Err(Refusal::BadUpload(i, "format"));
            }
            let Some(key) = public.clients.get(&c) else {
                return Err(Refusal::BadUpload(i, "unknown client"));
            };
            let st = u.statement(&public.pp);
            if !crypto::verify(key, &signed_message(&st), &u.signature) {
                return Err(Refusal::BadUpload(i, "signature"));
            }
            let md = u.masked_digest;
            if !masked_seen.insert(md) || self.seen_masked.contains(&md) {
                return Err(Refusal::BadUpload(i, "duplicate masked vector"));
            }
            // Only this member's envelope matters to it; a copied one also fails the statement check.
            let ed = u.envelopes[self.slot()].digest();
            if !env_seen.insert(ed) || self.seen_envelopes.contains(&ed) {
                return Err(Refusal::BadUpload(i, "duplicate envelope"));
            }
            let Some(share) = self.open_share(u, 0) else {
                return Err(Refusal::BadUpload(i, "envelope"));
            };
            shares.push(share);
        }
        let list: Vec<u64> = clients.iter().copied().collect();
        let policy_floor = self.policy_floor();
        let sigma_milli = self.sigma_for(&list, policy_floor);
        if sigma_milli > cfg.accountant.sigma_milli_max {
            return Err(Refusal::Retired);
        }
        Ok((shares, sigma_milli, policy_floor))
    }

    /// Buffer admission: validity against this member's own committed records.
    pub fn admit(&mut self, proposal: &BufferProposal) -> Result<Vote, Refusal> {
        let public = Arc::clone(&self.public);
        if self.handed_off.is_some() {
            return Err(Refusal::HandedOff);
        }
        if proposal.predecessor != self.state {
            return Err(Refusal::WrongState);
        }
        // A member takes part in the next state only once its last commit is final, so that no
        // member can be left on a successor whose predecessor a later view then replaces.
        if self.undo.is_some() {
            return Err(Refusal::NotFinal);
        }
        let b_t = buffer_digest(&public.pp, proposal);
        let active_b_t = self.active.as_ref().map(|a| a.b_t);
        // After a prepare vote (on a release or a handoff) this state admits no other buffer.
        if self.prepare_vote.is_some() && active_b_t != Some(b_t) {
            return Err(Refusal::AlreadyVoted);
        }
        if let Some(adm) = &self.active {
            if adm.b_t == b_t {
                return Ok(self.vote(VoteKind::Buffer, &b_t));
            }
            // A reduction of the current buffer must carry valid misfit evidence for every removed input.
            if proposal.reduces.is_some() {
                let ok = match &proposal.reduces {
                    Some((old, evidence)) if *old == adm.b_t => {
                        let removed: BTreeSet<usize> = evidence.iter().map(|e| e.input).collect();
                        let kept: Vec<Hash> = adm
                            .uploads
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !removed.contains(i))
                            .map(|(_, u)| u.statement(&public.pp))
                            .collect();
                        let proposed: Vec<Hash> = proposal
                            .uploads
                            .iter()
                            .map(|u| u.statement(&public.pp))
                            .collect();
                        !removed.is_empty()
                            && kept == proposed
                            && evidence.iter().all(|e| self.verify_misfit(adm, e))
                    }
                    _ => false,
                };
                if !ok {
                    return Err(Refusal::AlreadyVoted);
                }
            }
            // Any other list for this state is a new attempt. Before the prepare vote (checked above)
            // nothing is charged or opened, so the member may leave its current buffer for it. Without
            // this, a list that falls short of a certificate would bind its signers for ever.
        }
        if self.abandoned.contains(&b_t) {
            return Err(Refusal::AlreadyVoted);
        }
        let (shares, sigma_milli, policy_floor) =
            self.check_uploads(&proposal.label, &proposal.uploads)?;
        if let Some(left) = self.active.take() {
            self.abandoned.insert(left.b_t);
        }
        self.active = Some(ActiveBuffer::new(
            b_t,
            proposal.uploads.clone(),
            shares,
            sigma_milli,
            policy_floor,
        ));
        Ok(self.vote(VoteKind::Buffer, &b_t))
    }

    /// On a buffer certificate: draw and protect this member's noise share and check masks.
    pub fn contribute_noise(
        &mut self,
        cert: &Certificate<BufferCert>,
    ) -> Result<Arc<Input>, Refusal> {
        let public = Arc::clone(&self.public);
        let cfg = &public.cfg;
        let round = self.round;
        let index = self.index;
        let adm = self.active.as_mut().ok_or(Refusal::WrongState)?;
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
        let input = Arc::new(protect(
            &public,
            meta,
            &z,
            &self.identity.signing,
            &ProtectOptions {
                check_masks: cfg.kappa,
                corrupt_share_of: None,
                corrupt_one: false,
                corrupt_coord: 0,
            },
            &mut rng,
        ));
        adm.own_noise = Some(OwnNoise {
            input: Arc::clone(&input),
            plaintext: z,
        });
        Ok(input)
    }

    fn verify_noise_set(&self, noise: &[Arc<Input>]) -> Result<Vec<InputShare>, Refusal> {
        let adm = self.active.as_ref().ok_or(Refusal::WrongState)?;
        self.verify_noise_inputs(noise, &adm.b_t, adm.sigma_milli, &adm.excluded_noise)
    }

    fn verify_noise_inputs(
        &self,
        noise: &[Arc<Input>],
        b_t: &Hash,
        sigma_milli: u64,
        excluded: &BTreeSet<u64>,
    ) -> Result<Vec<InputShare>, Refusal> {
        let public = &self.public;
        let cfg = &public.cfg;
        if noise.len() < cfg.m - cfg.d_p {
            return Err(Refusal::BadNoise("too few noise inputs"));
        }
        let mut members = BTreeSet::new();
        noise
            .iter()
            .map(|x| {
                let Role::Noise(j) = x.meta.role else {
                    return Err(Refusal::BadNoise("role"));
                };
                if j < 1
                    || j as usize > cfg.m
                    || !members.insert(j)
                    || excluded.contains(&j)
                {
                    return Err(Refusal::BadNoise("member"));
                }
                if x.meta.label != *b_t
                    || x.meta.sigma_milli != sigma_milli
                    || x.envelopes.len() != cfg.m
                    || !vector_matches(cfg, x)
                {
                    return Err(Refusal::BadNoise("metadata"));
                }
                let st = x.statement(&public.pp);
                if !crypto::verify(
                    &public.roster[j as usize - 1].verifying,
                    &signed_message(&st),
                    &x.signature,
                ) {
                    return Err(Refusal::BadNoise("signature"));
                }
                self.open_share(x, cfg.kappa)
                    .ok_or(Refusal::BadNoise("envelope"))
            })
            .collect()
    }

    /// Vote on the noise list for the current buffer, at most one list per buffer (a new one only
    /// after a verified exclusion, which also refreshes this member's own noise and masks).
    pub fn vote_noise(&mut self, noise: &[Arc<Input>]) -> Result<Vote, Refusal> {
        let public = Arc::clone(&self.public);
        self.verify_noise_set(noise)?;
        let adm = self.active.as_mut().ok_or(Refusal::WrongState)?;
        let b_t = adm.b_t;
        let nd = noise_digest(&public.pp, noise);
        if let Some(prev) = adm.noise_vote {
            if prev != nd {
                return Err(Refusal::AlreadyVoted);
            }
        }
        if adm.noise_vote.is_none()
            && noise
                .iter()
                .any(|x| adm.spent_noise.contains(&x.statement(&public.pp)))
        {
            return Err(Refusal::BadNoise("reused after exclusion"));
        }
        // Inputs count as spent from the vote on: a certified list fixes them for this buffer.
        adm.spent_noise
            .extend(noise.iter().map(|x| x.statement(&public.pp)));
        adm.noise_vote = Some(nd);
        Ok(self.vote(VoteKind::NoiseList, &noise_list_message(&b_t, &nd)))
    }

    /// The masked consistency check values, released at most once per buffer and only for the
    /// noise list that a certificate fixes.
    pub fn check_values(
        &mut self,
        noise: &[Arc<Input>],
        noise_cert: &Certificate<NoiseListCert>,
    ) -> Result<CheckValue, Refusal> {
        let public = Arc::clone(&self.public);
        let cfg = &public.cfg;
        let shares = self.verify_noise_set(noise)?;
        let adm = self.active.as_ref().unwrap();
        let b_t = adm.b_t;
        let nd = noise_digest(&public.pp, noise);
        if adm.noise_vote != Some(nd) {
            return Err(Refusal::Mismatch("noise list not voted"));
        }
        if !noise_cert.verify(&public, &noise_list_message(&b_t, &nd)) {
            return Err(Refusal::BadCertificate);
        }
        if let Some(cn) = &adm.checked_noise {
            return if cn.digest == nd {
                cn.check_response.clone().ok_or(Refusal::WrongState)
            } else {
                Err(Refusal::AlreadyVoted)
            };
        }
        let f = fq();
        let all = adm.all_shares(&shares);
        let coords = cfg.lwr.n + 1;
        let mut values = Vec::with_capacity(cfg.kappa);
        for k in 0..cfg.kappa {
            let gamma = challenge(
                "pace-check-challenge",
                &b_t,
                &nd,
                k as u64,
                all.len(),
                coords,
            );
            let mut acc = 0u128;
            for (g, s) in gamma.iter().zip(&all) {
                for (c, coeff) in g.iter().enumerate() {
                    let v = if c < cfg.lwr.n {
                        s.seed[c]
                    } else {
                        s.hash_secret
                    };
                    acc = f.add(acc, f.mul(*coeff, v));
                }
            }
            for s in &shares {
                acc = f.add(acc, s.check_masks[k]);
            }
            values.push(acc);
        }
        let signature = self.identity.sign(&check_message(&b_t, &nd, &values));
        let response = CheckValue {
            member: self.index,
            values,
            signature,
        };
        let adm = self.active.as_mut().unwrap();
        adm.spent_noise
            .extend(noise.iter().map(|x| x.statement(&public.pp)));
        adm.checked_noise = Some(CheckedNoise {
            digest: nd,
            inputs: noise.to_vec(),
            shares,
            check_response: Some(response.clone()),
            fallback: FallbackState::default(),
        });
        Ok(response)
    }

    /// Fallback after a failed check, first round: deal fresh per-input masks for this buffer and
    /// noise list, one Shamir sharing per input, sealed to each member. One dealing per noise list;
    /// a retry returns the same one.
    pub fn deal_fallback_masks(
        &mut self,
        noise_digest_value: &Hash,
        inputs: usize,
    ) -> Result<MaskDeal, Refusal> {
        let public = Arc::clone(&self.public);
        let cfg = &public.cfg;
        let index = self.index;
        let adm = self.active.as_mut().ok_or(Refusal::WrongState)?;
        let b_t = adm.b_t;
        let client_count = adm.client_shares.len();
        let cn = adm.checked_noise.as_mut().ok_or(Refusal::WrongState)?;
        if cn.digest != *noise_digest_value {
            return Err(Refusal::Mismatch("noise list"));
        }
        if inputs != client_count + cn.inputs.len() {
            return Err(Refusal::Mismatch("mask count"));
        }
        if let Some(deal) = &cn.fallback.own_deal {
            return Ok(deal.clone());
        }
        let mut rng = OsRng;
        let secret: Vec<u128> = (0..inputs).map(|_| random_element(&mut rng)).collect();
        let shares = shamir::share_vector(&secret, cfg.threshold(), cfg.m, &mut rng);
        let ctx = mask_deal_context(&b_t, noise_digest_value, index, inputs);
        let envelopes: Vec<Envelope> = shares
            .iter()
            .enumerate()
            .map(|(j, s)| {
                let mut bytes = Vec::with_capacity(s.len() * ELEMENT_BYTES);
                write_elements(&mut bytes, s);
                crypto::seal(&public.roster[j].kem, j as u64 + 1, &ctx, &bytes, &mut rng)
            })
            .collect();
        let signature = self.identity.sign(&mask_deal_message(&ctx, &envelopes));
        let deal = MaskDeal {
            dealer: index,
            inputs: inputs as u64,
            envelopes,
            signature,
        };
        cn.fallback.own_deal = Some(deal.clone());
        Ok(deal)
    }

    /// Verifies a dealer set for the current buffer and noise list: at least m - d_p distinct roster
    /// members, each dealing signed for exactly this (buffer, list) and decrypting at this member.
    /// Returns the set's digest and this member's summed mask share per input.
    fn verify_dealer_set(
        &self,
        noise_digest_value: &Hash,
        deals: &[MaskDeal],
    ) -> Result<(Hash, Vec<u128>), Refusal> {
        let cfg = &self.public.cfg;
        let adm = self.active.as_ref().ok_or(Refusal::WrongState)?;
        let cn = adm.checked_noise.as_ref().ok_or(Refusal::WrongState)?;
        if cn.digest != *noise_digest_value {
            return Err(Refusal::Mismatch("noise list"));
        }
        let inputs = adm.client_shares.len() + cn.shares.len();
        let mut dealers = BTreeSet::new();
        let f = fq();
        let mut masks = vec![0u128; inputs];
        for d in deals {
            if d.dealer < 1
                || d.dealer as usize > cfg.m
                || !dealers.insert(d.dealer)
                || d.inputs as usize != inputs
                || d.envelopes.len() != cfg.m
            {
                return Err(Refusal::Mismatch("dealer"));
            }
            let ctx = mask_deal_context(&adm.b_t, noise_digest_value, d.dealer, inputs);
            if !crypto::verify(
                &self.public.roster[d.dealer as usize - 1].verifying,
                &mask_deal_message(&ctx, &d.envelopes),
                &d.signature,
            ) {
                return Err(Refusal::Mismatch("dealer signature"));
            }
            let plain = crypto::open(&self.identity, self.index, &ctx, &d.envelopes[self.slot()])
                .ok_or(Refusal::Mismatch("dealer envelope"))?;
            let share =
                read_elements(&plain, inputs).ok_or(Refusal::Mismatch("dealer envelope"))?;
            for (m, v) in masks.iter_mut().zip(&share) {
                *m = f.add(*m, *v);
            }
        }
        if dealers.len() < cfg.m - cfg.d_p {
            return Err(Refusal::Mismatch("too few dealers"));
        }
        Ok((
            dealer_set_digest(&adm.b_t, noise_digest_value, deals),
            masks,
        ))
    }

    /// Fallback, second round: vote on the dealer set, at most one set per noise list, so that a
    /// certificate fixes one set for the whole committee and every honest value carries the same
    /// h_min or more honest masks.
    pub fn vote_dealers(
        &mut self,
        noise_digest_value: &Hash,
        deals: &[MaskDeal],
    ) -> Result<Vote, Refusal> {
        let (set, _) = self.verify_dealer_set(noise_digest_value, deals)?;
        let cn = self
            .active
            .as_mut()
            .unwrap()
            .checked_noise
            .as_mut()
            .unwrap();
        if let Some(prev) = cn.fallback.dealer_vote {
            if prev != set {
                return Err(Refusal::AlreadyVoted);
            }
        }
        cn.fallback.dealer_vote = Some(set);
        Ok(self.vote(VoteKind::Dealers, &set))
    }

    /// Fallback, third round: per-input values for the certified dealer set only, masked by the sum
    /// of this member's shares from its dealings and signed with the set's digest. The challenge
    /// depends on the set, so no dealing can be chosen after it. Released once per noise list; a
    /// retry returns the same values.
    pub fn per_input_values(
        &mut self,
        noise_digest_value: &Hash,
        deals: &[MaskDeal],
        dealer_cert: &Certificate<DealerSetCert>,
    ) -> Result<PerInputValues, Refusal> {
        let public = Arc::clone(&self.public);
        let cfg = &public.cfg;
        let (set, masks) = self.verify_dealer_set(noise_digest_value, deals)?;
        if !dealer_cert.verify(&public, &set) {
            return Err(Refusal::BadCertificate);
        }
        let adm = self.active.as_ref().unwrap();
        let cn = adm.checked_noise.as_ref().unwrap();
        if let Some(rel) = &cn.fallback.released {
            return if rel.dealer_set == set {
                Ok(rel.response.clone())
            } else {
                Err(Refusal::AlreadyVoted)
            };
        }
        let b_t = adm.b_t;
        let f = fq();
        let all = adm.all_shares(&cn.shares);
        // Every shared coordinate enters, check-mask shares of noise inputs included, so a dealer
        // that shares only its check masks inconsistently is caught too.
        let n = cfg.lwr.n;
        let fb = Transcript::new("pace-fallback-challenge")
            .bytes(noise_digest_value)
            .bytes(&set)
            .finish();
        let gamma = challenge(
            "pace-per-input-challenge",
            &b_t,
            &fb,
            0,
            all.len(),
            n + 1 + cfg.kappa,
        );
        let values: Vec<u128> = all
            .iter()
            .zip(&gamma)
            .zip(&masks)
            .map(|((s, g), mask)| {
                let mut acc = *mask;
                for (c, coeff) in g.iter().enumerate() {
                    let v = if c < n {
                        s.seed[c]
                    } else if c == n {
                        s.hash_secret
                    } else {
                        s.check_masks.get(c - n - 1).copied().unwrap_or(0)
                    };
                    acc = f.add(acc, f.mul(*coeff, v));
                }
                acc
            })
            .collect();
        let msg = per_input_message(&b_t, noise_digest_value, &set, &values);
        let response = PerInputValues {
            member: self.index,
            values,
            dealer_set: set,
            signature: self.identity.sign(&msg),
        };
        let cn = self
            .active
            .as_mut()
            .unwrap()
            .checked_noise
            .as_mut()
            .unwrap();
        cn.fallback.released = Some(ReleasedFallback {
            dealer_set: set,
            response: response.clone(),
        });
        Ok(response)
    }

    fn verify_misfit(&self, adm: &ActiveBuffer, e: &MisfitEvidence) -> bool {
        let cfg = &self.public.cfg;
        let Some(cn) = &adm.checked_noise else {
            return false;
        };
        if e.values.len() != cfg.threshold() + 1 {
            return false;
        }
        // All r + 1 values must come from one dealer set: values masked by different dealer sets
        // need not fit one polynomial, and would let the server frame an honest input on its own.
        let Some(set) = e.values.first().map(|v| v.4) else {
            return false;
        };
        let mut seen = BTreeSet::new();
        for (j, _, sig, all, s) in &e.values {
            if !seen.insert(*j)
                || *j < 1
                || *j as usize > cfg.m
                || e.input >= all.len()
                || *s != set
            {
                return false;
            }
            if !crypto::verify(
                &self.public.roster[*j as usize - 1].verifying,
                &per_input_message(&adm.b_t, &cn.digest, s, all),
                sig,
            ) {
                return false;
            }
        }
        let pts: Vec<u64> = e.values.iter().map(|v| v.0).collect();
        let vals: Vec<Vec<u128>> = e.values.iter().map(|v| vec![v.3[e.input]]).collect();
        let refs: Vec<&[u128]> = vals.iter().map(|v| v.as_slice()).collect();
        !shamir::consistent(&pts, &refs, cfg.threshold())
    }

    fn successor(&self, clients: &[u64], adm: &ActiveBuffer) -> (Hash, Vec<(u64, u64)>, Vec<u64>) {
        let acc = &self.public.cfg.accountant;
        let charge = acc.charge(adm.sigma_milli);
        let mut t = Transcript::new("pace-state");
        t.bytes(&self.state)
            .u64(self.round + 1)
            .bytes(&adm.b_t)
            .u64(adm.sigma_milli);
        if self.policy_state.is_some() {
            t.u64(adm.policy_floor);
        }
        // Adaptive clients may become eligible again as the floor rises. Only retire them
        // permanently if even the maximum permitted noise would not suffice.
        let retire_at = if self.policy_state.is_some() {
            acc.sigma_milli_max
        } else {
            self.public.cfg.policy_sigma_milli
        };
        let mut updates = Vec::new();
        let mut retire = Vec::new();
        for c in clients {
            let spent = self
                .ledgers
                .get(c)
                .copied()
                .unwrap_or(0)
                .saturating_add(charge);
            t.u64(*c).u64(spent);
            if let Some(policy) = &self.policy_state {
                t.u64(policy.next_count(*c)).u64(self.round + 1);
            }
            updates.push((*c, spent));
            if acc.retire(spent, retire_at) {
                retire.push(*c);
                t.u64(*c);
            }
        }
        (t.finish(), updates, retire)
    }

    /// Checks a release record against this member's admitted buffer and committed records:
    /// the check certificate, the server's aggregate, every client's cap and the successor.
    fn validate_record(&self, record: &ReleaseRecord) -> Result<(), Refusal> {
        let public = Arc::clone(&self.public);
        let cfg = &public.cfg;
        if self.round >= cfg.max_records {
            return Err(Refusal::RecordLimit);
        }
        let adm = self.active.as_ref().ok_or(Refusal::WrongState)?;
        let cn = adm.checked_noise.as_ref().ok_or(Refusal::WrongState)?;
        if record.b_t != adm.b_t {
            return Err(Refusal::Mismatch("buffer"));
        }
        if record.noise_digest != cn.digest {
            return Err(Refusal::Mismatch("noise set"));
        }
        if record.sigma_milli != adm.sigma_milli {
            return Err(Refusal::Mismatch("sigma"));
        }
        // Check certificate: n_open signed values from distinct members on one polynomial per challenge.
        if record.check.len() < cfg.n_open() {
            return Err(Refusal::BadCheck);
        }
        let mut seen = BTreeSet::new();
        for c in &record.check {
            if c.member < 1
                || c.member as usize > cfg.m
                || !seen.insert(c.member)
                || c.values.len() != cfg.kappa
                || !crypto::verify(
                    &public.roster[c.member as usize - 1].verifying,
                    &check_message(&adm.b_t, &cn.digest, &c.values),
                    &c.signature,
                )
            {
                return Err(Refusal::BadCheck);
            }
        }
        let pts: Vec<u64> = record.check.iter().map(|c| c.member).collect();
        let vals: Vec<&[u128]> = record.check.iter().map(|c| c.values.as_slice()).collect();
        if !shamir::consistent(&pts, &vals, cfg.threshold()) {
            return Err(Refusal::BadCheck);
        }
        let inputs: Vec<&Input> = adm
            .uploads
            .iter()
            .map(|u| u.as_ref())
            .chain(cn.inputs.iter().map(|x| x.as_ref()))
            .collect();
        // With the vectors at hand a member also checks the server's combination. Privacy does not
        // need this: the opening applies to the inputs whose statements the record lists.
        if inputs.iter().all(|x| !x.masked.is_empty()) {
            let agg = aggregate_masked(cfg.lwr.p, &inputs);
            if record.aggregate_digest != Transcript::new("pace-aggregate").elements(&agg).finish()
            {
                return Err(Refusal::Mismatch("aggregate"));
            }
        }
        let clients = adm.client_ids();
        if clients.iter().any(|c| {
            !cfg.accountant
                .admits(self.ledgers.get(c).copied().unwrap_or(0), adm.sigma_milli)
        }) {
            return Err(Refusal::Retired);
        }
        let (succ, _, _) = self.successor(&clients, adm);
        if record.successor != succ {
            return Err(Refusal::Mismatch("successor"));
        }
        Ok(())
    }

    /// Prepare in view 0.
    pub fn prepare(&mut self, record: &ReleaseRecord) -> Result<Vote, Refusal> {
        self.prepare_in(record, 0)
    }

    /// Prepare vote in view `view`, with no certificate or inputs attached.
    pub fn prepare_in(&mut self, record: &ReleaseRecord, view: u64) -> Result<Vote, Refusal> {
        self.prepare_with(record, view, None, None)
    }

    /// Prepare: verify the check certificate, recompute the aggregate and successor records, and
    /// vote for the record in view `view`. A member votes for at most one record or handoff per
    /// view of a state, and never in a view below its current one.
    ///
    /// A member that committed a record without seeing its commit certificate is locked on it.
    /// It votes for that record again in any later view, and for another record of the same
    /// state only on a prepare certificate for that record (`justification`) from a view after
    /// its lock, which first returns it to the state. A member that no longer holds the record's
    /// buffer rebuilds it from `inputs`, but only on such a certificate, which shows that honest
    /// members checked the record.
    pub fn prepare_with(
        &mut self,
        record: &ReleaseRecord,
        view: u64,
        justification: Option<&Certificate<PrepareCert>>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        if view < self.view {
            return Err(Refusal::StaleView);
        }
        let digest = record.digest();
        if view == self.view && self.prepare_vote.map_or(false, |d| d != digest) {
            return Err(Refusal::AlreadyVoted);
        }
        let justified = justification.map_or(false, |j| {
            j.view <= view && j.verify(&self.public, &digest)
        });
        if let Some(u) = &self.undo {
            if u.digest == digest {
                self.enter_view(view);
                self.prepare_vote = Some(digest);
                return Ok(self.vote_in(VoteKind::Prepare, &digest, view));
            }
            let unlocks = justified
                && justification.map_or(false, |j| j.view > u.view)
                && self.record_is_for(record, inputs, &u.predecessor, u.active.as_ref());
            if !unlocks {
                return Err(Refusal::NotFinal);
            }
            self.rollback();
        }
        if self.handed_off.is_some() {
            return Err(Refusal::HandedOff);
        }
        let holds = self.active.as_ref().map_or(false, |a| {
            a.b_t == record.b_t
                && a.checked_noise
                    .as_ref()
                    .map_or(false, |cn| cn.digest == record.noise_digest)
        });
        if !holds && justified {
            if let Some(inp) = inputs {
                let adm = self.rebuild_active(record, inp)?;
                if let Some(left) = self.active.take() {
                    if left.b_t != adm.b_t {
                        self.abandoned.insert(left.b_t);
                    }
                }
                self.active = Some(adm);
            }
        }
        self.validate_record(record)?;
        self.enter_view(view);
        self.prepare_vote = Some(digest);
        self.active.as_mut().unwrap().prepared = Some(record.clone());
        Ok(self.vote_in(VoteKind::Prepare, &digest, view))
    }

    /// Whether a record is for state `predecessor`: its buffer digest binds the state, so it is
    /// either the buffer this member held there or one recomputed from the record's inputs.
    fn record_is_for(
        &self,
        record: &ReleaseRecord,
        inputs: Option<&RecordInputs>,
        predecessor: &Hash,
        held: Option<&ActiveBuffer>,
    ) -> bool {
        if held.map_or(false, |a| a.b_t == record.b_t) {
            return true;
        }
        inputs.map_or(false, |inp| {
            let proposal = BufferProposal {
                predecessor: *predecessor,
                label: inp.label,
                uploads: inp.uploads.clone(),
                reduces: None,
            };
            buffer_digest(&self.public.pp, &proposal) == record.b_t
        })
    }

    /// Returns to the state before the last commit. Called only on a prepare certificate from a
    /// view after the commit for another record or handoff of that state. Once a commit
    /// certificate exists no such certificate can form, so the undone commit has none and
    /// nothing of it was opened.
    fn rollback(&mut self) {
        let Some(u) = self.undo.take() else {
            return;
        };
        self.commit_votes.remove(&u.digest);
        if u.handoff {
            self.handed_off = None;
        } else {
            for (c, prev) in u.ledgers {
                match prev {
                    Some(v) => {
                        self.ledgers.insert(c, v);
                    }
                    None => {
                        self.ledgers.remove(&c);
                    }
                }
            }
            for c in u.retired {
                self.retired.remove(&c);
            }
            for x in u.consumed {
                self.consumed.remove(&x);
            }
            for h in u.seen_masked {
                self.seen_masked.remove(&h);
            }
            for h in u.seen_envelopes {
                self.seen_envelopes.remove(&h);
            }
            self.policy_state = u.policy_state;
            self.round = u.round;
            self.last_noise = u.last_noise;
            self.committed.remove(&u.digest);
        }
        self.state = u.predecessor;
        self.active = u.active;
        if let Some(adm) = self.active.as_mut() {
            adm.prepared = None;
        }
        // The view and this view's vote stay: a member never votes twice in one view.
        self.abandoned = u.abandoned;
    }

    /// Rebuilds the admitted buffer and checked noise list of a certified record from its
    /// inputs, for a member that no longer holds them. The prepare certificate shows that honest
    /// members checked the record. This member still checks every upload against its own
    /// records and opens its own shares, which its opening response needs. It releases no check
    /// values, so the single use of check values per list is unaffected.
    fn rebuild_active(
        &self,
        record: &ReleaseRecord,
        inputs: &RecordInputs,
    ) -> Result<ActiveBuffer, Refusal> {
        let public = Arc::clone(&self.public);
        if !self.record_is_for(record, Some(inputs), &self.state, None) {
            return Err(Refusal::Mismatch("buffer"));
        }
        if noise_digest(&public.pp, &inputs.noise) != record.noise_digest {
            return Err(Refusal::Mismatch("noise set"));
        }
        let (shares, sigma_milli, policy_floor) =
            self.check_uploads(&inputs.label, &inputs.uploads)?;
        if sigma_milli != record.sigma_milli {
            return Err(Refusal::Mismatch("sigma"));
        }
        let noise_shares =
            self.verify_noise_inputs(&inputs.noise, &record.b_t, sigma_milli, &BTreeSet::new())?;
        let mut adm = ActiveBuffer::new(
            record.b_t,
            inputs.uploads.clone(),
            shares,
            sigma_milli,
            policy_floor,
        );
        adm.checked_noise = Some(CheckedNoise {
            digest: record.noise_digest,
            inputs: inputs.noise.clone(),
            shares: noise_shares,
            check_response: None,
            fallback: FallbackState::default(),
        });
        Ok(adm)
    }

    /// Commit on a prepare certificate, in the certificate's view.
    pub fn commit(
        &mut self,
        record: &ReleaseRecord,
        cert: &Certificate<PrepareCert>,
    ) -> Result<Vote, Refusal> {
        self.commit_with(record, cert, None)
    }

    /// On a prepare certificate: atomically save charges, consumed uploads and retirements, then
    /// acknowledge in the certificate's view. A member that has left the record's buffer, or
    /// never admitted it, rebuilds it from `inputs`. A member that committed another record or a
    /// handoff of the same state in an earlier view first returns to that state. A member for
    /// which the record is already final resends the commit vote it sent and signs no new one.
    pub fn commit_with(
        &mut self,
        record: &ReleaseRecord,
        cert: &Certificate<PrepareCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        let digest = record.digest();
        let view = cert.view;
        if !cert.verify(&self.public, &digest) {
            return Err(Refusal::BadCertificate);
        }
        let locked_here = self.undo.as_ref().map_or(false, |u| u.digest == digest);
        if self.committed.contains_key(&digest) && !locked_here {
            // Already final: resend the vote this member sent, and sign nothing new.
            return self.resend_commit(&digest, view);
        }
        // A member acknowledges only in its current view or a later one. Otherwise it could
        // vote for one record in a later view and then commit another from an earlier one.
        if view < self.view {
            return Err(Refusal::StaleView);
        }
        if locked_here {
            let u = self.undo.as_mut().unwrap();
            u.view = view;
            if let Some(p) = u.pending.as_mut() {
                p.certificate = cert.clone();
            }
            self.enter_view(view);
            return Ok(self.send_commit(VoteKind::Commit, &digest, view));
        }
        if let Some(u) = &self.undo {
            if view > u.view
                && self.record_is_for(record, inputs, &u.predecessor, u.active.as_ref())
            {
                self.rollback();
            }
        }
        if self.undo.is_some() {
            return Err(Refusal::NotFinal);
        }
        let vote = self.apply_commit(record, view, Some(cert), inputs)?;
        self.commit_votes.insert(digest, (view, vote.clone()));
        // The member stays in this view of the predecessor until the commit is final.
        self.enter_view(view);
        Ok(vote)
    }

    /// On a commit certificate for a record this member has not committed: no other record of
    /// that state can ever have one, so the member commits it whatever its view or lock, and
    /// the commit is final at once. This lets a member that a malicious relay left behind, for
    /// instance by moving it to a later view, rejoin the committee.
    pub fn catch_up(
        &mut self,
        record: &ReleaseRecord,
        cert: &Certificate<CommitCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<(), Refusal> {
        let digest = record.digest();
        if !cert.verify(&self.public, &digest) {
            return Err(Refusal::BadCertificate);
        }
        if !self.committed.contains_key(&digest) {
            if let Some(u) = &self.undo {
                if self.record_is_for(record, inputs, &u.predecessor, u.active.as_ref()) {
                    self.rollback();
                }
            }
            if self.undo.is_some() {
                return Err(Refusal::NotFinal);
            }
            self.apply_commit(record, cert.view, None, inputs)?;
        }
        self.make_final(&digest);
        Ok(())
    }

    /// Saves the charges, consumed uploads and retirements of `record` and records the undo
    /// information, for a member on the record's predecessor state.
    fn apply_commit(
        &mut self,
        record: &ReleaseRecord,
        view: u64,
        cert: Option<&Certificate<PrepareCert>>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        let digest = record.digest();
        if self.handed_off.is_some() {
            return Err(Refusal::HandedOff);
        }
        let cfg = Arc::clone(&self.public).cfg.clone();
        if self.round >= cfg.max_records {
            return Err(Refusal::RecordLimit);
        }
        let holds = self.active.as_ref().map_or(false, |a| {
            a.b_t == record.b_t
                && a.checked_noise
                    .as_ref()
                    .map_or(false, |cn| cn.digest == record.noise_digest)
        });
        if !holds {
            let Some(inp) = inputs else {
                return Err(Refusal::WrongState);
            };
            let adm = self.rebuild_active(record, inp)?;
            if let Some(left) = self.active.take() {
                if left.b_t != adm.b_t {
                    self.abandoned.insert(left.b_t);
                }
            }
            self.active = Some(adm);
        }
        // Commit exactly the certified record: the held buffer, its checked noise list and the
        // successor computed from this member's own ledgers.
        let adm = self.active.as_ref().unwrap();
        if record.sigma_milli != adm.sigma_milli {
            return Err(Refusal::Mismatch("sigma"));
        }
        let clients = adm.client_ids();
        if clients.iter().any(|c| {
            !cfg.accountant
                .admits(self.ledgers.get(c).copied().unwrap_or(0), adm.sigma_milli)
        }) {
            return Err(Refusal::Retired);
        }
        let (succ, updates, retire) = self.successor(&clients, adm);
        if succ != record.successor {
            return Err(Refusal::Mismatch("successor"));
        }

        // Consume the entire round state atomically.
        let mut adm = self.active.take().unwrap();
        let cn = adm.checked_noise.take().unwrap();

        // The opening response is fixed now, from the shares the record binds.
        let f = fq();
        let n = cfg.lwr.n;
        let mut values = vec![0u128; n];
        let all: Vec<&InputShare> = adm.client_shares.iter().chain(cn.shares.iter()).collect();
        for s in &all {
            for (v, x) in values.iter_mut().zip(&s.seed) {
                *v = f.add(*v, *x);
            }
        }
        values.extend(all.iter().map(|s| s.hash_secret));
        let response = OpeningResponse {
            member: self.index,
            record: digest,
            signature: self.identity.sign(&opening_message(&digest, &values)),
            values,
        };

        let mut undo = Undo {
            digest,
            view,
            predecessor: self.state,
            round: self.round,
            handoff: false,
            policy_state: self.policy_state.clone(),
            ledgers: updates
                .iter()
                .map(|(c, _)| (*c, self.ledgers.get(c).copied()))
                .collect(),
            retired: retire
                .iter()
                .filter(|c| !self.retired.contains(c))
                .copied()
                .collect(),
            consumed: Vec::new(),
            seen_masked: Vec::new(),
            seen_envelopes: Vec::new(),
            last_noise: self.last_noise.clone(),
            abandoned: std::mem::take(&mut self.abandoned),
            active: None,
            pending: None,
        };
        let slot = self.slot();
        for (c, spent) in updates {
            self.ledgers.insert(c, spent);
        }
        if let Some(policy) = &mut self.policy_state {
            policy.commit(adm.policy_floor, self.round + 1, &clients);
        }
        self.retired.extend(retire);
        for u in adm.uploads.iter().chain(cn.inputs.iter()) {
            if let Role::Client(c) = u.meta.role {
                if self.consumed.insert((c, u.meta.upload_id)) {
                    undo.consumed.push((c, u.meta.upload_id));
                }
            }
            if self.seen_masked.insert(u.masked_digest) {
                undo.seen_masked.push(u.masked_digest);
            }
            let ed = u.envelopes[slot].digest();
            if self.seen_envelopes.insert(ed) {
                undo.seen_envelopes.push(ed);
            }
        }
        self.state = succ;
        self.round += 1;
        self.last_noise = adm.own_noise.as_ref().map(|n| n.plaintext.clone());
        self.committed.insert(digest, response);
        undo.pending = cert.map(|cert| PendingCommit {
            record: record.clone(),
            certificate: cert.clone(),
            inputs: RecordInputs {
                label: adm.uploads[0].meta.label,
                uploads: adm.uploads.clone(),
                noise: cn.inputs.clone(),
            },
        });
        adm.checked_noise = Some(cn);
        adm.prepared = None;
        undo.active = Some(adm);
        self.undo = Some(undo);
        Ok(self.vote_in(VoteKind::Commit, &digest, view))
    }

    /// Opening: only after verifying a commit certificate for the committed record. Retries resend the cached response.
    pub fn open(
        &mut self,
        record: &Hash,
        cert: &Certificate<CommitCert>,
    ) -> Result<Option<OpeningResponse>, Refusal> {
        let Some(response) = self.committed.get(record) else {
            return Err(Refusal::NotCommitted);
        };
        if !cert.verify(&self.public, record) {
            return Err(Refusal::BadCertificate);
        }
        let response = response.clone();
        self.make_final(record);
        Ok(Some(response))
    }

    /// On a commit certificate for the record this member last committed: the record is final,
    /// since no later view can certify another one, so the member drops its previous state and
    /// starts the next one in view 0.
    pub fn finalize(&mut self, record: &Hash, cert: &Certificate<CommitCert>) -> Result<(), Refusal> {
        if !self.committed.contains_key(record) {
            return Err(Refusal::NotCommitted);
        }
        if !cert.verify(&self.public, record) {
            return Err(Refusal::BadCertificate);
        }
        self.make_final(record);
        Ok(())
    }

    fn make_final(&mut self, record: &Hash) {
        if self.undo.as_ref().map_or(false, |u| u.digest == *record) {
            self.undo = None;
            self.view = 0;
            self.prepare_vote = None;
        }
    }

    /// After misfit evidence against noise inputs: exclude their senders for this buffer and
    /// discard this member's noise and masks, so the next check uses fresh ones. Nothing was
    /// prepared, so nothing is charged.
    pub fn exclude_noise(&mut self, evidence: &[MisfitEvidence]) -> Result<(), Refusal> {
        if self.prepare_vote.is_some() {
            return Err(Refusal::AlreadyVoted);
        }
        let adm = self.active.as_ref().ok_or(Refusal::WrongState)?;
        let cn = adm.checked_noise.as_ref().ok_or(Refusal::WrongState)?;
        let clients = adm.uploads.len();
        let mut senders = Vec::new();
        for e in evidence {
            if e.input < clients
                || e.input >= clients + cn.inputs.len()
                || !self.verify_misfit(adm, e)
            {
                return Err(Refusal::BadCheck);
            }
            if let Role::Noise(j) = cn.inputs[e.input - clients].meta.role {
                senders.push(j);
            }
        }
        let adm = self.active.as_mut().unwrap();
        adm.excluded_noise.extend(senders);
        adm.reset_noise_attempt();
        Ok(())
    }

    /// The committed state a successor committee inherits. It is public in the threat model
    /// (ledgers, retirements, consumed uploads), so a handoff transfers it in the clear.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            ledgers: self.ledgers.clone(),
            retired: self.retired.clone(),
            consumed: self.consumed.iter().copied().collect(),
            seen_masked: self.seen_masked.iter().copied().collect(),
            round: self.round,
            state: self.state,
            policy_state: self.policy_state.clone(),
        }
    }

    /// Prepare vote on a handoff in view 0.
    pub fn prepare_handoff(&mut self, h: &Handoff, next: &Public) -> Result<Vote, Refusal> {
        self.prepare_handoff_in(h, next, 0)
    }

    /// Prepare vote on a handoff. It uses the same one-vote-per-view slot as a release, so at
    /// most one release record or handoff per state is certified.
    pub fn prepare_handoff_in(
        &mut self,
        h: &Handoff,
        next: &Public,
        view: u64,
    ) -> Result<Vote, Refusal> {
        if view < self.view {
            return Err(Refusal::StaleView);
        }
        let digest = h.digest();
        if view == self.view && self.prepare_vote.map_or(false, |d| d != digest) {
            return Err(Refusal::AlreadyVoted);
        }
        if let Some(u) = &self.undo {
            // Locked: vote again only for the handoff it committed.
            if u.digest != digest {
                return Err(Refusal::NotFinal);
            }
            self.enter_view(view);
            self.prepare_vote = Some(digest);
            return Ok(self.vote_in(VoteKind::HandoffPrepare, &digest, view));
        }
        if self.handed_off.is_some() {
            return Err(Refusal::HandedOff);
        }
        if h.predecessor != self.state || h.old_pp != self.public.pp {
            return Err(Refusal::WrongState);
        }
        if h.new_pp != next.pp || !self.public.cfg.same_security(&next.cfg) {
            return Err(Refusal::Mismatch("parameters"));
        }
        if next.cfg.recalibration.is_some() && self.public.clients != next.clients {
            return Err(Refusal::Mismatch("client directory"));
        }
        if h.snapshot != self.snapshot().digest() {
            return Err(Refusal::Mismatch("snapshot"));
        }
        self.enter_view(view);
        self.prepare_vote = Some(digest);
        Ok(self.vote_in(VoteKind::HandoffPrepare, &digest, view))
    }

    /// On a handoff prepare certificate: stop serving this state and acknowledge. Retained
    /// opening responses of committed records are still resent on retries.
    pub fn commit_handoff(
        &mut self,
        h: &Handoff,
        cert: &Certificate<HandoffPrepareCert>,
    ) -> Result<Vote, Refusal> {
        let digest = h.digest();
        let view = cert.view;
        if !cert.verify(&self.public, &digest) {
            return Err(Refusal::BadCertificate);
        }
        let locked_here = self.undo.as_ref().map_or(false, |u| u.digest == digest);
        if self.handed_off == Some(digest) && !locked_here {
            return self.resend_commit(&digest, view);
        }
        if view < self.view {
            return Err(Refusal::StaleView);
        }
        if locked_here {
            self.undo.as_mut().unwrap().view = view;
            self.enter_view(view);
            return Ok(self.send_commit(VoteKind::HandoffCommit, &digest, view));
        }
        if let Some(u) = &self.undo {
            if view > u.view && u.predecessor == h.predecessor {
                self.rollback();
            }
        }
        if self.undo.is_some() {
            return Err(Refusal::NotFinal);
        }
        if self.handed_off.is_some() {
            return Err(Refusal::HandedOff);
        }
        if h.predecessor != self.state {
            return Err(Refusal::WrongState);
        }
        self.undo = Some(Undo {
            digest,
            view,
            predecessor: self.state,
            round: self.round,
            handoff: true,
            policy_state: None,
            ledgers: Vec::new(),
            retired: Vec::new(),
            consumed: Vec::new(),
            seen_masked: Vec::new(),
            seen_envelopes: Vec::new(),
            last_noise: None,
            abandoned: std::mem::take(&mut self.abandoned),
            active: self.active.take(),
            pending: None,
        });
        self.handed_off = Some(digest);
        self.enter_view(view);
        Ok(self.send_commit(VoteKind::HandoffCommit, &digest, view))
    }

    /// A member of the successor committee, created only from a handoff whose commit
    /// certificate verifies under the outgoing roster and whose snapshot matches.
    pub fn from_handoff(
        index: u64,
        identity: Identity,
        public: Arc<Public>,
        old: &Public,
        h: &Handoff,
        cert: &Certificate<HandoffCommitCert>,
        snap: &Snapshot,
    ) -> Result<Self, Refusal> {
        let digest = h.digest();
        if h.old_pp != old.pp || h.new_pp != public.pp {
            return Err(Refusal::Mismatch("parameters"));
        }
        if !old.cfg.same_security(&public.cfg) {
            return Err(Refusal::Mismatch("parameters"));
        }
        if public.cfg.recalibration.is_some() && old.clients != public.clients {
            return Err(Refusal::Mismatch("client directory"));
        }
        if !cert.verify(old, &digest) {
            return Err(Refusal::BadCertificate);
        }
        if snap.digest() != h.snapshot || snap.state != h.predecessor {
            return Err(Refusal::Mismatch("snapshot"));
        }
        let mut m = Member::new(index, identity, public);
        m.ledgers = snap.ledgers.clone();
        m.retired = snap.retired.clone();
        m.consumed = snap.consumed.iter().copied().collect();
        m.seen_masked = snap.seen_masked.iter().copied().collect();
        m.round = snap.round;
        m.policy_state = snap.policy_state.clone();
        m.state = Transcript::new("pace-epoch").bytes(&digest).finish();
        Ok(m)
    }

    /// Test hook: the noise vector this member protected for the current buffer.
    pub fn debug_noise(&self) -> Option<Vec<i64>> {
        self.active
            .as_ref()?
            .own_noise
            .as_ref()
            .map(|n| n.plaintext.clone())
    }

    /// What an honest server can compute from public data: the successor digest this member expects.
    pub fn expected_successor(&self) -> Option<Hash> {
        let adm = self.active.as_ref()?;
        Some(self.successor(&adm.client_ids(), adm).0)
    }

    pub fn admitted_sigma(&self) -> Option<u64> {
        self.active.as_ref().map(|a| a.sigma_milli)
    }

    pub fn buffer_digest_for(&self, proposal: &BufferProposal) -> Hash {
        buffer_digest(&self.public.pp, proposal)
    }
}
