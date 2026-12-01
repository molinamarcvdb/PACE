//! An honest server driving one release over in-process privatisers.
//!
//! The server holds no secret: it proposes the buffer, relays votes and
//! certificates, picks noise inputs and certificates, and reconstructs the
//! opened aggregate. Members run in parallel (one rayon task each), which
//! models one machine per member on a multicore host; network delay is not
//! modelled. Every byte a member signs or decrypts is produced here or by
//! other parties, never shared state.

use crate::crypto::{Hash, Identity};
use crate::protocol::*;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

/// What the server needs from a privatiser: in-process (`Member`) or over a socket
/// (`net::RemoteMember`). The release logic is the same for both.
pub trait MemberApi: Send {
    fn admit(&mut self, p: &BufferProposal) -> Result<Vote, Refusal>;
    fn contribute_noise(&mut self, cert: &Certificate<BufferCert>) -> Result<Arc<Input>, Refusal>;
    fn vote_noise(&mut self, noise: &[Arc<Input>]) -> Result<Vote, Refusal>;
    fn check_values(
        &mut self,
        noise: &[Arc<Input>],
        cert: &Certificate<NoiseListCert>,
    ) -> Result<CheckValue, Refusal>;
    fn deal_fallback_masks(&mut self, nd: &Hash, inputs: usize) -> Result<MaskDeal, Refusal>;
    fn vote_dealers(&mut self, nd: &Hash, deals: &[MaskDeal]) -> Result<Vote, Refusal>;
    fn per_input_values(
        &mut self,
        nd: &Hash,
        deals: &[MaskDeal],
        cert: &Certificate<DealerSetCert>,
    ) -> Result<PerInputValues, Refusal>;
    fn exclude_noise(&mut self, evidence: &[MisfitEvidence]) -> Result<(), Refusal>;
    fn prepare_in(&mut self, record: &ReleaseRecord, view: u64) -> Result<Vote, Refusal>;
    fn prepare_with(
        &mut self,
        record: &ReleaseRecord,
        view: u64,
        justification: Option<&Certificate<PrepareCert>>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal>;
    fn finalize(&mut self, record: &Hash, cert: &Certificate<CommitCert>) -> Result<(), Refusal>;
    fn catch_up(
        &mut self,
        record: &ReleaseRecord,
        cert: &Certificate<CommitCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<(), Refusal>;
    fn commit_with(
        &mut self,
        record: &ReleaseRecord,
        cert: &Certificate<PrepareCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal>;
    fn enter_view(&mut self, view: u64);
    fn vote_status(&mut self) -> (u64, bool);
    fn pending_commit(&mut self) -> Option<PendingCommit>;
    fn open(
        &mut self,
        record: &Hash,
        cert: &Certificate<CommitCert>,
    ) -> Result<Option<OpeningResponse>, Refusal>;
    fn state(&mut self) -> Hash;
    fn expected_successor(&mut self) -> Option<Hash>;
    fn admitted_sigma(&mut self) -> Option<u64>;
}

impl MemberApi for Member {
    fn admit(&mut self, p: &BufferProposal) -> Result<Vote, Refusal> {
        Member::admit(self, p)
    }
    fn contribute_noise(&mut self, c: &Certificate<BufferCert>) -> Result<Arc<Input>, Refusal> {
        Member::contribute_noise(self, c)
    }
    fn vote_noise(&mut self, n: &[Arc<Input>]) -> Result<Vote, Refusal> {
        Member::vote_noise(self, n)
    }
    fn check_values(
        &mut self,
        n: &[Arc<Input>],
        c: &Certificate<NoiseListCert>,
    ) -> Result<CheckValue, Refusal> {
        Member::check_values(self, n, c)
    }
    fn deal_fallback_masks(&mut self, nd: &Hash, n: usize) -> Result<MaskDeal, Refusal> {
        Member::deal_fallback_masks(self, nd, n)
    }
    fn vote_dealers(&mut self, nd: &Hash, d: &[MaskDeal]) -> Result<Vote, Refusal> {
        Member::vote_dealers(self, nd, d)
    }
    fn per_input_values(
        &mut self,
        nd: &Hash,
        d: &[MaskDeal],
        c: &Certificate<DealerSetCert>,
    ) -> Result<PerInputValues, Refusal> {
        Member::per_input_values(self, nd, d, c)
    }
    fn exclude_noise(&mut self, e: &[MisfitEvidence]) -> Result<(), Refusal> {
        Member::exclude_noise(self, e)
    }
    fn prepare_in(&mut self, r: &ReleaseRecord, view: u64) -> Result<Vote, Refusal> {
        Member::prepare_in(self, r, view)
    }
    fn prepare_with(
        &mut self,
        r: &ReleaseRecord,
        view: u64,
        j: Option<&Certificate<PrepareCert>>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        Member::prepare_with(self, r, view, j, inputs)
    }
    fn finalize(&mut self, r: &Hash, c: &Certificate<CommitCert>) -> Result<(), Refusal> {
        Member::finalize(self, r, c)
    }
    fn catch_up(
        &mut self,
        r: &ReleaseRecord,
        c: &Certificate<CommitCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<(), Refusal> {
        Member::catch_up(self, r, c, inputs)
    }
    fn commit_with(
        &mut self,
        r: &ReleaseRecord,
        c: &Certificate<PrepareCert>,
        inputs: Option<&RecordInputs>,
    ) -> Result<Vote, Refusal> {
        Member::commit_with(self, r, c, inputs)
    }
    fn enter_view(&mut self, view: u64) {
        Member::enter_view(self, view)
    }
    fn vote_status(&mut self) -> (u64, bool) {
        Member::vote_status(self)
    }
    fn pending_commit(&mut self) -> Option<PendingCommit> {
        Member::pending_commit(self)
    }
    fn open(
        &mut self,
        r: &Hash,
        c: &Certificate<CommitCert>,
    ) -> Result<Option<OpeningResponse>, Refusal> {
        Member::open(self, r, c)
    }
    fn state(&mut self) -> Hash {
        self.state
    }
    fn expected_successor(&mut self) -> Option<Hash> {
        Member::expected_successor(self)
    }
    fn admitted_sigma(&mut self) -> Option<u64> {
        Member::admitted_sigma(self)
    }
}

pub struct Committee<M = Member> {
    pub public: Arc<Public>,
    pub members: Vec<M>,
    /// Members that respond in this release (offline ones are skipped).
    pub online: Vec<bool>,
    /// Post-commit aborts attributed to each member: it was online, committed, and sent no
    /// opening response. Attribution is sound only when the relay is honest.
    pub aborts: Vec<u32>,
    /// The directory's eviction record: attributed aborts of every member of any earlier roster,
    /// keyed by its signing key. A handoff carries it forward, so a member that stays on, or is
    /// readmitted under the same key, keeps its count (Appendix B of the paper).
    pub abort_history: BTreeMap<[u8; 32], u32>,
}

impl<M> Committee<M> {
    /// The abort counts for the successor roster `next`: this roster's counts are folded into
    /// the history, and each incoming member starts from the count recorded for its key.
    pub fn carried_aborts(&self, next: &Public) -> (Vec<u32>, BTreeMap<[u8; 32], u32>) {
        let mut history = self.abort_history.clone();
        for (entry, &count) in self.public.roster.iter().zip(&self.aborts) {
            history.insert(entry.verifying.to_bytes(), count);
        }
        let aborts = next
            .roster
            .iter()
            .map(|e| history.get(&e.verifying.to_bytes()).copied().unwrap_or(0))
            .collect();
        (aborts, history)
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Metrics {
    pub admission_ms: f64,
    pub noise_ms: f64,
    pub check_ms: f64,
    pub fallback_ms: f64,
    pub prepare_commit_ms: f64,
    pub open_ms: f64,
    pub reconstruct_ms: f64,
    pub total_ms: f64,
    pub upload_bytes: usize,
    pub noise_input_bytes: usize,
    pub check_value_bytes: usize,
    pub response_bytes: usize,
    pub attempts: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Status {
    Released,
    /// Stopped before any prepare certificate: nothing was charged.
    AbortedBeforeCommit(&'static str),
    /// Committed but not opened: charges are kept; a retry can complete it.
    AbortedAfterCommit,
    /// Committed by `commit_only`; opening is left to the caller.
    Committed,
}

pub struct Outcome {
    pub status: Status,
    pub aggregate: Option<Vec<i64>>,
    pub record: Option<ReleaseRecord>,
    pub commit_certificate: Option<Certificate>,
    pub inputs: Vec<Arc<Input>>,
    /// Buffer positions of client uploads dropped by the consistency check.
    pub dropped_clients: Vec<usize>,
    pub dropped_noise_members: Vec<u64>,
    pub metrics: Metrics,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl<M: MemberApi> Committee<M> {
    fn online_members(&mut self) -> impl ParallelIterator<Item = &mut M> {
        let online = self.online.clone();
        self.members
            .par_iter_mut()
            .enumerate()
            .filter(move |(i, _)| online[*i])
            .map(|(_, m)| m)
    }

    /// The view an honest server proposes in: the highest view of the online members, or the
    /// next one if a member has already voted in it. A member that voted in an earlier view
    /// may vote again, so a state whose votes were split stays live.
    fn fresh_view(&mut self) -> u64 {
        let status: Vec<(u64, bool)> = self.online_members().map(|m| m.vote_status()).collect();
        let view = status.iter().map(|s| s.0).max().unwrap_or(0);
        if status.iter().any(|&(v, voted)| voted && v == view) {
            view + 1
        } else {
            view
        }
    }

    /// Finishes the record that some online member committed without a commit certificate,
    /// taking the one whose lock is from the highest view, and certifies it again in a fresh
    /// view. Members locked on it vote for it again, members locked on a record of an earlier
    /// view are released by its certificate, and members still on the state rebuild it from its
    /// inputs. Everyone then commits in that view, and the record is opened once a commit
    /// certificate forms. An honest server calls this after a relay that misbehaved or lost
    /// certificates.
    pub fn complete_pending(&mut self) -> Option<Outcome> {
        let q = self.public.cfg.quorum();
        let pending: Vec<PendingCommit> =
            self.online_members().filter_map(|m| m.pending_commit()).collect();
        let best = pending.into_iter().max_by_key(|p| p.certificate.view)?;
        let digest = best.record.digest();
        let view = self.fresh_view();
        let votes: Vec<Vote> = self
            .online_members()
            .filter_map(|m| {
                m.prepare_with(&best.record, view, Some(&best.certificate), Some(&best.inputs))
                    .ok()
            })
            .collect();
        let acks: Vec<Vote> = match Certificate::from_votes_in(&digest, view, votes, q) {
            Some(prepare_cert) => self
                .online_members()
                .filter_map(|m| m.commit_with(&best.record, &prepare_cert, Some(&best.inputs)).ok())
                .collect(),
            None => Vec::new(),
        };
        let inputs: Vec<Arc<Input>> = best
            .inputs
            .uploads
            .iter()
            .chain(best.inputs.noise.iter())
            .cloned()
            .collect();
        let Some(cert) = Certificate::from_votes_in(&digest, view, acks, q) else {
            return Some(Outcome {
                status: Status::AbortedAfterCommit,
                aggregate: None,
                record: Some(best.record),
                commit_certificate: None,
                inputs,
                dropped_clients: Vec::new(),
                dropped_noise_members: Vec::new(),
                metrics: Metrics::default(),
            });
        };
        Some(self.open(&best.record, &cert, &inputs, Metrics::default()))
    }

    /// Brings every online member that has not committed `record` up to date from its commit
    /// certificate, so that members a misbehaving relay left behind take part again. Returns
    /// how many members are now on the record's successor.
    pub fn catch_up(
        &mut self,
        record: &ReleaseRecord,
        cert: &Certificate<CommitCert>,
        inputs: &RecordInputs,
    ) -> usize {
        self.online_members()
            .filter_map(|m| m.catch_up(record, cert, Some(inputs)).ok())
            .count()
    }

    fn any_online(&mut self) -> &mut M {
        let i = self.online.iter().position(|o| *o).unwrap();
        &mut self.members[i]
    }

    /// Runs one release over `uploads` for the members' current state.
    pub fn release(&mut self, label: Hash, uploads: Vec<Arc<Input>>) -> Outcome {
        self.run(label, uploads, true)
    }

    /// Runs a release up to the commit certificate and stops: the outcome carries the record and
    /// certificate, and `open` can be called later, in any order relative to later releases.
    pub fn commit_only(&mut self, label: Hash, uploads: Vec<Arc<Input>>) -> Outcome {
        self.run(label, uploads, false)
    }

    /// Phase 1: Propose a buffer and collect a quorum certificate `b_t`.
    fn admit_buffer(
        &mut self,
        proposal: &BufferProposal,
        metrics: &mut Metrics,
    ) -> Result<(Hash, Certificate<BufferCert>), &'static str> {
        let t = Instant::now();
        let pp = self.public.pp;
        let q = self.public.cfg.quorum();
        let votes: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.admit(proposal).ok())
            .collect();
        let b_t = buffer_digest(&pp, proposal);
        let cert = Certificate::from_votes(&b_t, votes, q).ok_or("no buffer certificate")?;
        metrics.admission_ms += ms(t);
        Ok((b_t, cert))
    }

    /// Phase 2: Collect protected discrete-Gaussian noise shares from online members.
    fn collect_noise(
        &mut self,
        buffer_cert: &Certificate<BufferCert>,
        dropped_noise: &[u64],
        metrics: &mut Metrics,
    ) -> Result<Vec<Arc<Input>>, &'static str> {
        let t = Instant::now();
        let mut noise: Vec<Arc<Input>> = self
            .online_members()
            .filter_map(|m| m.contribute_noise(buffer_cert).ok())
            .collect();
        noise.retain(|x| !matches!(x.meta.role, Role::Noise(j) if dropped_noise.contains(&j)));
        noise.sort_by_key(|x| x.meta.role);
        metrics.noise_ms += ms(t);
        let cfg = &self.public.cfg;
        metrics.noise_input_bytes = noise.first().map_or(0, |x| x.wire_bytes(cfg));
        if noise.len() < cfg.m - cfg.d_p {
            return Err("too few noise inputs");
        }
        Ok(noise)
    }

    /// Phase 3: Certify the noise list and run the masked consistency check.
    /// Returns `(noise_digest, check_certificate, is_complete_across_all_responders)`.
    fn run_masked_check(
        &mut self,
        b_t: &Hash,
        noise: &[Arc<Input>],
        metrics: &mut Metrics,
    ) -> Result<(Hash, Option<Vec<CheckValue>>, bool), &'static str> {
        let t = Instant::now();
        let pp = self.public.pp;
        let q = self.public.cfg.quorum();
        let nd = noise_digest(&pp, noise);
        let noise_votes: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.vote_noise(noise).ok())
            .collect();
        let noise_cert = Certificate::from_votes(&noise_list_message(b_t, &nd), noise_votes, q)
            .ok_or("no noise-list certificate")?;
        let values: Vec<CheckValue> = self
            .online_members()
            .filter_map(|m| m.check_values(noise, &noise_cert).ok())
            .collect();
        metrics.check_value_bytes = values.first().map_or(0, |v| 8 + v.values.len() * 16 + 64);
        let check = find_check_certificate(&self.public.cfg, &values);
        let complete = check.as_ref().map_or(false, |c| c.len() == values.len());
        metrics.check_ms += ms(t);
        Ok((nd, check, complete))
    }

    /// Phase 4 (Fallback): Deal per-input masks, certify one dealer set, and find inconsistent inputs.
    fn run_per_input_fallback(
        &mut self,
        b_t: &Hash,
        nd: &Hash,
        inputs: usize,
        metrics: &mut Metrics,
    ) -> Result<Vec<MisfitEvidence>, &'static str> {
        let t = Instant::now();
        let q = self.public.cfg.quorum();
        let deals: Vec<MaskDeal> = self
            .online_members()
            .filter_map(|m| m.deal_fallback_masks(nd, inputs).ok())
            .collect();
        let dv: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.vote_dealers(nd, &deals).ok())
            .collect();
        let set = dealer_set_digest(b_t, nd, &deals);
        let dealer_cert = Certificate::from_votes(&set, dv, q).ok_or("no dealer certificate")?;
        let per: Vec<PerInputValues> = self
            .online_members()
            .filter_map(|m| m.per_input_values(nd, &deals, &dealer_cert).ok())
            .collect();
        let misfits = find_misfits(&self.public.cfg, &per);
        metrics.fallback_ms += ms(t);
        Ok(misfits)
    }

    /// Phase 5: Build the release record, certify `prepare`, and collect `commit` acknowledgements.
    fn prepare_and_commit(
        &mut self,
        b_t: Hash,
        label: Hash,
        uploads: &[Arc<Input>],
        noise: &[Arc<Input>],
        check: Vec<CheckValue>,
        metrics: &mut Metrics,
    ) -> Result<(ReleaseRecord, Option<Certificate<CommitCert>>), &'static str> {
        let t = Instant::now();
        let public = Arc::clone(&self.public);
        let q = public.cfg.quorum();
        // Query any online member that admitted this buffer (one that refused has no successor).
        let (successor, sigma) = (0..self.members.len())
            .filter(|&i| self.online[i])
            .find_map(|i| {
                let m = &mut self.members[i];
                Some((m.expected_successor()?, m.admitted_sigma()?))
            })
            .ok_or("no admitted member")?;
        let record = release_record(&public, successor, b_t, noise, check, sigma, uploads);
        let digest = record.digest();
        let view = self.fresh_view();
        let votes: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.prepare_in(&record, view).ok())
            .collect();
        let prepare_cert = Certificate::from_votes_in(&digest, view, votes, q)
            .ok_or("no prepare certificate")?;
        // Members that left this buffer, or never admitted it, commit from the inputs.
        let inputs = RecordInputs {
            label,
            uploads: uploads.to_vec(),
            noise: noise.to_vec(),
        };
        let acks: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.commit_with(&record, &prepare_cert, Some(&inputs)).ok())
            .collect();
        let commit_cert = Certificate::from_votes_in(&digest, view, acks, q);
        metrics.prepare_commit_ms += ms(t);
        Ok((record, commit_cert))
    }

    fn run(&mut self, label: Hash, uploads: Vec<Arc<Input>>, open: bool) -> Outcome {
        let start = Instant::now();
        let mut metrics = Metrics {
            upload_bytes: uploads
                .first()
                .map_or(0, |u| u.wire_bytes(&self.public.cfg)),
            ..Default::default()
        };
        // Each attempt starts in a fresh view, so earlier prepare votes on this state bind no one.
        let view = self.fresh_view();
        self.online_members().for_each(|m| m.enter_view(view));
        let predecessor = self.any_online().state();
        let mut proposal = BufferProposal {
            predecessor,
            label,
            uploads,
            reduces: None,
        };
        let mut dropped_clients = Vec::new();
        let mut dropped_noise = Vec::new();
        let fail = |status, metrics, dropped_clients, dropped_noise| Outcome {
            status,
            aggregate: None,
            record: None,
            commit_certificate: None,
            inputs: vec![],
            dropped_clients,
            dropped_noise_members: dropped_noise,
            metrics,
        };
        loop {
            metrics.attempts += 1;
            if metrics.attempts > 4 {
                return fail(
                    Status::AbortedBeforeCommit("too many failed checks"),
                    metrics,
                    dropped_clients,
                    dropped_noise,
                );
            }
            let (b_t, buffer_cert) = match self.admit_buffer(&proposal, &mut metrics) {
                Ok(v) => v,
                Err(why) => {
                    return fail(
                        Status::AbortedBeforeCommit(why),
                        metrics,
                        dropped_clients,
                        dropped_noise,
                    )
                }
            };
            'noise: loop {
                let noise = match self.collect_noise(&buffer_cert, &dropped_noise, &mut metrics) {
                    Ok(n) => n,
                    Err(why) => {
                        return fail(
                            Status::AbortedBeforeCommit(why),
                            metrics,
                            dropped_clients,
                            dropped_noise,
                        )
                    }
                };
                let (nd, check, complete) = match self.run_masked_check(&b_t, &noise, &mut metrics)
                {
                    Ok(res) => res,
                    Err(why) => {
                        return fail(
                            Status::AbortedBeforeCommit(why),
                            metrics,
                            dropped_clients,
                            dropped_noise,
                        )
                    }
                };
                // A certificate that leaves out a member whose check value arrived may hide an
                // input shared inconsistently at that member, so that a withholding corrupt
                // certificate member could later block the opening. Run the per-input fallback
                // first; if it finds nothing, the left-out member lied and the certificate stands.
                let check = if complete {
                    check.unwrap()
                } else {
                    let k = proposal.uploads.len();
                    let misfits =
                        match self.run_per_input_fallback(&b_t, &nd, k + noise.len(), &mut metrics)
                        {
                            Ok(m) => m,
                            Err(why) => {
                                return fail(
                                    Status::AbortedBeforeCommit(why),
                                    metrics,
                                    dropped_clients,
                                    dropped_noise,
                                )
                            }
                        };
                    let (client_ev, noise_ev): (Vec<_>, Vec<_>) =
                        misfits.into_iter().partition(|e| e.input < k);
                    if !client_ev.is_empty() {
                        let removed: Vec<usize> = client_ev.iter().map(|e| e.input).collect();
                        dropped_clients.extend(removed.iter().copied());
                        let kept: Vec<Arc<Input>> = proposal
                            .uploads
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !removed.contains(i))
                            .map(|(_, u)| Arc::clone(u))
                            .collect();
                        proposal = BufferProposal {
                            predecessor,
                            label,
                            uploads: kept,
                            reduces: Some((b_t, client_ev)),
                        };
                        break 'noise;
                    }
                    if !noise_ev.is_empty() {
                        for e in &noise_ev {
                            if let Role::Noise(j) = noise[e.input - k].meta.role {
                                dropped_noise.push(j);
                            }
                        }
                        self.online_members().for_each(|m| {
                            let _ = m.exclude_noise(&noise_ev);
                        });
                        continue 'noise;
                    }
                    match check {
                        Some(c) => c,
                        None => {
                            return fail(
                                Status::AbortedBeforeCommit("check failed without misfit evidence"),
                                metrics,
                                dropped_clients,
                                dropped_noise,
                            )
                        }
                    }
                };
                let (record, commit_cert) = match self.prepare_and_commit(
                    b_t,
                    label,
                    &proposal.uploads,
                    &noise,
                    check,
                    &mut metrics,
                ) {
                    Ok(res) => res,
                    Err(why) => {
                        return fail(
                            Status::AbortedBeforeCommit(why),
                            metrics,
                            dropped_clients,
                            dropped_noise,
                        )
                    }
                };
                let inputs: Vec<Arc<Input>> = proposal
                    .uploads
                    .iter()
                    .chain(noise.iter())
                    .cloned()
                    .collect();
                let Some(commit_cert) = commit_cert else {
                    return Outcome {
                        status: Status::AbortedAfterCommit,
                        aggregate: None,
                        record: Some(record),
                        commit_certificate: None,
                        inputs,
                        dropped_clients,
                        dropped_noise_members: dropped_noise,
                        metrics,
                    };
                };
                if !open {
                    // The commit certificate makes the record final for every member.
                    let digest = record.digest();
                    self.online_members().for_each(|m| {
                        let _ = m.finalize(&digest, &commit_cert);
                    });
                    return Outcome {
                        status: Status::Committed,
                        aggregate: None,
                        record: Some(record),
                        commit_certificate: Some(commit_cert),
                        inputs,
                        dropped_clients,
                        dropped_noise_members: dropped_noise,
                        metrics,
                    };
                };
                let mut outcome = self.open(&record, &commit_cert, &inputs, metrics);
                outcome.dropped_clients = dropped_clients;
                outcome.dropped_noise_members = dropped_noise;
                outcome.metrics.total_ms = ms(start);
                return outcome;
            }
        }
    }

    /// Members whose attributed post-commit aborts reached the public eviction threshold.
    pub fn evictable(&self, threshold: u32) -> Vec<u64> {
        self.aborts
            .iter()
            .enumerate()
            .filter(|(_, a)| **a >= threshold)
            .map(|(i, _)| i as u64 + 1)
            .collect()
    }

    /// Opening (and retries): collects responses and reconstructs from n_open consistent ones.
    pub fn open(
        &mut self,
        record: &ReleaseRecord,
        commit_cert: &Certificate,
        inputs: &[Arc<Input>],
        mut metrics: Metrics,
    ) -> Outcome {
        let public = Arc::clone(&self.public);
        let digest = record.digest();
        let t = Instant::now();
        let online = self.online.clone();
        let answers: Vec<(usize, Option<OpeningResponse>)> = self
            .members
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| online[*i])
            .map(|(i, m)| (i, m.open(&digest, commit_cert).ok().flatten()))
            .collect();
        let silent: Vec<usize> = answers
            .iter()
            .filter(|(_, r)| r.is_none())
            .map(|(i, _)| *i)
            .collect();
        let responses: Vec<OpeningResponse> = answers.into_iter().filter_map(|(_, r)| r).collect();
        metrics.open_ms += ms(t);
        metrics.response_bytes = responses
            .first()
            .map_or(0, |x| 8 + 32 + x.values.len() * 16 + 64);
        let t = Instant::now();
        let refs: Vec<&Input> = inputs.iter().map(|x| x.as_ref()).collect();
        let check_members: Vec<u64> = record.check.iter().map(|v| v.member).collect();
        let aggregate =
            reconstruct_aggregate(&public, &digest, &check_members, &responses, &refs).ok();
        metrics.reconstruct_ms += ms(t);
        if aggregate.is_none() {
            for i in silent {
                self.aborts[i] += 1;
            }
        }
        Outcome {
            status: if aggregate.is_some() {
                Status::Released
            } else {
                Status::AbortedAfterCommit
            },
            aggregate,
            record: Some(record.clone()),
            commit_certificate: Some(commit_cert.clone()),
            inputs: inputs.to_vec(),
            dropped_clients: vec![],
            dropped_noise_members: vec![],
            metrics,
        }
    }
}

impl Committee<Member> {
    /// Hands the committed state to a successor committee with public parameters `next`
    /// (a new roster: rotation, or the old one minus evicted members plus replacements).
    /// The outgoing committee certifies the handoff with the same prepare and commit quorums
    /// as a release; each incoming member checks that certificate before taking over.
    pub fn hand_off(
        &mut self,
        next: Arc<Public>,
        identities: Vec<Identity>,
        epoch: u64,
    ) -> Result<Committee, &'static str> {
        let old = Arc::clone(&self.public);
        let q = old.cfg.quorum();
        let any = self.any_online();
        let snap = any.snapshot();
        let h = Handoff {
            epoch,
            predecessor: any.state,
            snapshot: snap.digest(),
            old_pp: old.pp,
            new_pp: next.pp,
        };
        let view = self.fresh_view();
        let votes: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.prepare_handoff_in(&h, &next, view).ok())
            .collect();
        let prep = Certificate::from_votes_in(&h.digest(), view, votes, q)
            .ok_or("no handoff prepare certificate")?;
        let acks: Vec<Vote> = self
            .online_members()
            .filter_map(|m| m.commit_handoff(&h, &prep).ok())
            .collect();
        let cert = Certificate::from_votes_in(&h.digest(), view, acks, q)
            .ok_or("no handoff commit certificate")?;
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
