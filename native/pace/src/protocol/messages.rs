//! Wire messages, quorum certificates, public challenges and committee-handoff records.

use super::input::Input;
use super::Public;
use crate::crypto::{self, Envelope, Hash, Transcript};
use crate::field::Q;
use crate::policy::PolicyState;
use ed25519_dalek::Signature;
use serde::{Deserialize, Serialize};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vote {
    pub member: u64,
    pub signature: Signature,
}

/// Domain-separated vote kinds certified by a PACE committee quorum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoteKind {
    Buffer,
    NoiseList,
    Dealers,
    Prepare,
    Commit,
    HandoffPrepare,
    HandoffCommit,
}

impl VoteKind {
    pub const fn domain_tag(self) -> &'static str {
        match self {
            VoteKind::Buffer => "buffer",
            VoteKind::NoiseList => "noise",
            VoteKind::Dealers => "dealers",
            VoteKind::Prepare => "prepare",
            VoteKind::Commit => "commit",
            VoteKind::HandoffPrepare => "handoff-prepare",
            VoteKind::HandoffCommit => "handoff-commit",
        }
    }

    pub fn message(self, payload: &Hash) -> Hash {
        Transcript::new("pace-vote")
            .bytes(self.domain_tag().as_bytes())
            .bytes(payload)
            .finish()
    }
}

/// The payload a vote signs in voting view `view`. Prepare and commit votes on release records
/// and handoffs are bound to a view, so a member may vote again for the same state in a later
/// view; view 0 signs the bare digest. Other vote kinds always use view 0.
pub fn view_payload(digest: &Hash, view: u64) -> Hash {
    if view == 0 {
        *digest
    } else {
        Transcript::new("pace-view").bytes(digest).u64(view).finish()
    }
}

/// Type-level marker binding a [`Certificate`] to one [`VoteKind`].
pub trait CertKind {
    const KIND: VoteKind;
}

macro_rules! cert_kind {
    ($name:ident, $variant:ident) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;
        impl CertKind for $name {
            const KIND: VoteKind = VoteKind::$variant;
        }
    };
}

cert_kind!(BufferCert, Buffer);
cert_kind!(NoiseListCert, NoiseList);
cert_kind!(DealerSetCert, Dealers);
cert_kind!(PrepareCert, Prepare);
cert_kind!(CommitCert, Commit);
cert_kind!(HandoffPrepareCert, HandoffPrepare);
cert_kind!(HandoffCommitCert, HandoffCommit);

/// `q_cert` matching votes from distinct members on one message of kind `K`.
/// `PhantomData<fn() -> K>` has zero wire size under bincode/serde.
#[derive(Serialize, Deserialize)]
pub struct Certificate<K = CommitCert> {
    pub message: Hash,
    pub votes: Vec<Vote>,
    /// The voting view the votes were cast in (0 for every kind except prepare and commit).
    #[serde(default)]
    pub view: u64,
    #[serde(skip)]
    _kind: PhantomData<fn() -> K>,
}

impl<K> Clone for Certificate<K> {
    fn clone(&self) -> Self {
        Certificate {
            message: self.message,
            votes: self.votes.clone(),
            view: self.view,
            _kind: PhantomData,
        }
    }
}

impl<K> std::fmt::Debug for Certificate<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Certificate")
            .field("message", &self.message)
            .field("votes", &self.votes)
            .field("view", &self.view)
            .finish()
    }
}

impl<K> Certificate<K> {
    /// Constructs a certificate directly from a message digest and vote list (e.g. in adversarial tests).
    pub fn raw(message: Hash, votes: Vec<Vote>) -> Self {
        Certificate {
            message,
            votes,
            view: 0,
            _kind: PhantomData,
        }
    }
}

impl<K: CertKind> Certificate<K> {
    /// Collects the first `quorum` votes into a typed certificate for `payload`, or `None` if short.
    pub fn from_votes(payload: &Hash, votes: Vec<Vote>, quorum: usize) -> Option<Self> {
        Self::from_votes_in(payload, 0, votes, quorum)
    }

    /// As [`Certificate::from_votes`], for votes cast in voting view `view`.
    pub fn from_votes_in(payload: &Hash, view: u64, votes: Vec<Vote>, quorum: usize) -> Option<Self> {
        (votes.len() >= quorum).then(|| Certificate {
            message: K::KIND.message(&view_payload(payload, view)),
            votes: votes.into_iter().take(quorum).collect(),
            view,
            _kind: PhantomData,
        })
    }

    /// Verifies that `self` carries at least `quorum` valid, distinct roster signatures on
    /// `payload` in the certificate's view.
    pub fn verify(&self, public: &Public, payload: &Hash) -> bool {
        let expected = K::KIND.message(&view_payload(payload, self.view));
        if self.message != expected || self.votes.len() < public.cfg.quorum() {
            return false;
        }
        let mut seen = BTreeSet::new();
        self.votes.iter().all(|v| {
            v.member >= 1
                && v.member as usize <= public.cfg.m
                && seen.insert(v.member)
                && crypto::verify(
                    &public.roster[v.member as usize - 1].verifying,
                    &self.message,
                    &v.signature,
                )
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BufferProposal {
    pub predecessor: Hash,
    pub label: Hash,
    pub uploads: Vec<Arc<Input>>,
    /// Removed inputs with misfit evidence, when this proposal reduces an earlier buffer.
    pub reduces: Option<(Hash, Vec<MisfitEvidence>)>,
}

pub fn buffer_digest(pp: &Hash, proposal: &BufferProposal) -> Hash {
    let mut t = Transcript::new("pace-buffer");
    t.bytes(pp)
        .bytes(&proposal.predecessor)
        .bytes(&proposal.label);
    for u in &proposal.uploads {
        t.bytes(&u.statement(pp));
    }
    t.finish()
}

pub fn noise_list_message(b_t: &Hash, noise_digest: &Hash) -> Hash {
    Transcript::new("pace-noise-list")
        .bytes(b_t)
        .bytes(noise_digest)
        .finish()
}

pub fn noise_digest(pp: &Hash, noise: &[Arc<Input>]) -> Hash {
    let mut t = Transcript::new("pace-noise-set");
    for x in noise {
        t.bytes(&x.statement(pp));
    }
    t.finish()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckValue {
    pub member: u64,
    pub values: Vec<u128>,
    pub signature: Signature,
}

pub(super) fn check_message(b_t: &Hash, noise_digest: &Hash, values: &[u128]) -> Hash {
    Transcript::new("pace-check-values")
        .bytes(b_t)
        .bytes(noise_digest)
        .elements(values)
        .finish()
}

pub(super) fn per_input_message(
    b_t: &Hash,
    noise_digest: &Hash,
    dealer_set: &Hash,
    values: &[u128],
) -> Hash {
    Transcript::new("pace-per-input")
        .bytes(b_t)
        .bytes(noise_digest)
        .bytes(dealer_set)
        .elements(values)
        .finish()
}

/// One member's fallback mask dealing: a Shamir sharing of one fresh mask per input, each share
/// sealed to its member under the (buffer, noise list, dealer) context.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaskDeal {
    pub dealer: u64,
    pub inputs: u64,
    pub envelopes: Vec<Envelope>,
    pub signature: Signature,
}

pub(super) fn mask_deal_context(
    b_t: &Hash,
    noise_digest: &Hash,
    dealer: u64,
    inputs: usize,
) -> Hash {
    Transcript::new("pace-mask-deal-context")
        .bytes(b_t)
        .bytes(noise_digest)
        .u64(dealer)
        .u64(inputs as u64)
        .finish()
}

/// The digest of a dealer set as members compute it (dealings in the order given).
pub fn dealer_set_digest(b_t: &Hash, noise_digest: &Hash, deals: &[MaskDeal]) -> Hash {
    let mut t = Transcript::new("pace-mask-dealers");
    t.bytes(b_t).bytes(noise_digest);
    for d in deals {
        let ctx = mask_deal_context(b_t, noise_digest, d.dealer, d.inputs as usize);
        t.u64(d.dealer)
            .bytes(&mask_deal_message(&ctx, &d.envelopes));
    }
    t.finish()
}

pub(super) fn mask_deal_message(ctx: &Hash, envelopes: &[Envelope]) -> Hash {
    let mut t = Transcript::new("pace-mask-deal");
    t.bytes(ctx);
    for e in envelopes {
        t.bytes(&e.digest());
    }
    t.finish()
}

/// Per-input masked values for the fallback check, signed per member.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerInputValues {
    pub member: u64,
    pub values: Vec<u128>,
    pub dealer_set: Hash,
    pub signature: Signature,
}

/// r + 1 signed per-input values for one input that lie on no polynomial of degree below r.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MisfitEvidence {
    pub input: usize,
    pub values: Vec<(u64, u128, Signature, Vec<u128>, Hash)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReleaseRecord {
    pub b_t: Hash,
    pub noise_digest: Hash,
    pub check: Vec<CheckValue>,
    pub sigma_milli: u64,
    pub aggregate_digest: Hash,
    pub successor: Hash,
}

impl ReleaseRecord {
    pub fn digest(&self) -> Hash {
        let mut t = Transcript::new("pace-release-record");
        t.bytes(&self.b_t)
            .bytes(&self.noise_digest)
            .u64(self.sigma_milli)
            .bytes(&self.aggregate_digest)
            .bytes(&self.successor);
        for c in &self.check {
            t.u64(c.member)
                .elements(&c.values)
                .bytes(&c.signature.to_bytes());
        }
        t.finish()
    }
}

/// What a member needs to commit a certified record whose buffer it no longer holds: the
/// buffer's label and uploads and the certified noise list.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordInputs {
    pub label: Hash,
    pub uploads: Vec<Arc<Input>>,
    pub noise: Vec<Arc<Input>>,
}

/// A record a member has committed without yet seeing a commit certificate for it, with the
/// prepare certificate it committed under. An honest server uses it to finish that record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingCommit {
    pub record: ReleaseRecord,
    pub certificate: Certificate<PrepareCert>,
    pub inputs: RecordInputs,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpeningResponse {
    pub member: u64,
    pub record: Hash,
    pub values: Vec<u128>,
    pub signature: Signature,
}

pub(super) fn opening_message(record: &Hash, values: &[u128]) -> Hash {
    Transcript::new("pace-opening")
        .bytes(record)
        .elements(values)
        .finish()
}

pub(super) fn aggregate_masked(p: u128, inputs: &[&Input]) -> Vec<u128> {
    let d = inputs[0].masked.len();
    let mut acc = vec![0u128; d];
    for x in inputs {
        for (a, v) in acc.iter_mut().zip(&x.masked) {
            *a = (*a + v) % p;
        }
    }
    acc
}

/// Expands the public check challenge: one coefficient per input and shared coordinate.
pub(super) fn challenge(
    domain: &str,
    b_t: &Hash,
    noise: &Hash,
    k: u64,
    inputs: usize,
    coords: usize,
) -> Vec<Vec<u128>> {
    let mut h = sha3::Shake256::default();
    h.update(domain.as_bytes());
    h.update(b_t);
    h.update(noise);
    h.update(&k.to_be_bytes());
    let mut reader = h.finalize_xof();
    let mut buf = [0u8; 16];
    (0..inputs)
        .map(|_| {
            (0..coords)
                .map(|_| loop {
                    reader.read(&mut buf);
                    let x = u128::from_be_bytes(buf);
                    if x < Q {
                        break x;
                    }
                })
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------- committee handoff

/// The committed state that moves to a successor committee. Each member's record of the
/// envelopes it has opened stays local: it differs per member and the new roster's keys differ.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub ledgers: BTreeMap<u64, u64>,
    pub retired: BTreeSet<u64>,
    pub consumed: BTreeSet<(u64, [u8; 16])>,
    pub seen_masked: BTreeSet<Hash>,
    pub round: u64,
    pub state: Hash,
    pub(super) policy_state: Option<PolicyState>,
}

impl Snapshot {
    pub fn digest(&self) -> Hash {
        let mut t = Transcript::new("pace-snapshot");
        t.bytes(&self.state).u64(self.round);
        for (c, v) in &self.ledgers {
            t.u64(*c).u64(*v);
        }
        t.u64(u64::MAX);
        for c in &self.retired {
            t.u64(*c);
        }
        t.u64(u64::MAX);
        for (c, id) in &self.consumed {
            t.u64(*c).bytes(id);
        }
        t.u64(u64::MAX);
        for h in &self.seen_masked {
            t.bytes(h);
        }
        if let Some(policy) = &self.policy_state {
            policy.bind(&mut t);
        }
        t.finish()
    }
}

/// A handoff record: the outgoing committee certifies, from state `predecessor`, the snapshot
/// it hands over and the public parameters (roster) of the committee that takes over.
#[derive(Clone, Debug)]
pub struct Handoff {
    pub epoch: u64,
    pub predecessor: Hash,
    pub snapshot: Hash,
    pub old_pp: Hash,
    pub new_pp: Hash,
}

impl Handoff {
    pub fn digest(&self) -> Hash {
        Transcript::new("pace-handoff")
            .u64(self.epoch)
            .bytes(&self.predecessor)
            .bytes(&self.snapshot)
            .bytes(&self.old_pp)
            .bytes(&self.new_pp)
            .finish()
    }
}
