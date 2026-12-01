//! Voting views: a state whose prepare votes a malicious server splits stays live, and a member
//! that committed a record alone returns to the state when a later view certifies another one.
//! A member acknowledges only in its current view or a later one, and a member that committed
//! is locked on its record until a later view certifies another. Once a record has a commit
//! certificate, no later view can certify another record for its state, so no rollback can
//! undo it, and a member left behind catches up from that certificate. A member for which a
//! record is final resends its commit vote and signs none in another view.

use pace::crypto;
use pace::lwr::Structure;
use pace::protocol::*;
use pace::server::{Committee, Metrics, Status};
use pace::setup::{build, label, Profile, Setup};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::sync::Arc;

fn updates(k: usize, d: usize, round: u64) -> Vec<Vec<i64>> {
    (0..k).map(|i| (0..d).map(|j| ((i * 31 + j * 7 + round as usize * 13) % 41) as i64 - 20).collect()).collect()
}

fn expected_sum(ups: &[Vec<i64>], keep: &[usize]) -> Vec<i64> {
    let d = ups[0].len();
    let wrap = |x: i64| { let r = x.rem_euclid(65537); if r > 65537 / 2 { r - 65537 } else { r } };
    (0..d).map(|j| wrap(keep.iter().map(|&i| ups[i][j]).sum::<i64>())).collect()
}

fn uploads(c: &Committee, clients: &[Client], ups: &[Vec<i64>], round: u64, rng: &mut ChaCha20Rng) -> Vec<Arc<Input>> {
    clients.iter().zip(ups).map(|(cl, u)| Arc::new(cl.upload(&c.public, label(round), round, u, rng))).collect()
}

/// A list run through admission, noise and the consistency check by every member, with two
/// valid release records that differ only in which check values they list.
struct Checked {
    inputs: RecordInputs,
    a: ReleaseRecord,
    b: ReleaseRecord,
}

fn checked_list(c: &mut Committee, batch: Vec<Arc<Input>>, sigma: u64) -> Checked {
    let q = c.public.cfg.quorum();
    let p = BufferProposal { predecessor: c.members[0].state, label: label(0), uploads: batch, reduces: None };
    let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(&p).unwrap()).collect();
    let b_t = c.members[0].buffer_digest_for(&p);
    let cert = Certificate::from_votes(&b_t, votes, q).unwrap();
    let mut noise: Vec<Arc<Input>> = c.members.iter_mut().map(|m| m.contribute_noise(&cert).unwrap()).collect();
    noise.sort_by_key(|x| x.meta.role);
    let nvotes: Vec<Vote> = c.members.iter_mut().map(|m| m.vote_noise(&noise).unwrap()).collect();
    let nd = noise_digest(&c.public.pp, &noise);
    let ncert = Certificate::from_votes(&noise_list_message(&b_t, &nd), nvotes, q).unwrap();
    let values: Vec<CheckValue> = c.members.iter_mut().map(|m| m.check_values(&noise, &ncert).unwrap()).collect();
    let n_open = c.public.cfg.n_open();
    assert!(values.len() > n_open, "two different check certificates need more than n_open values");
    let successor = c.members[0].expected_successor().unwrap();
    let a = release_record(&c.public, successor, b_t, &noise, values[..n_open].to_vec(), sigma, &p.uploads);
    let b = release_record(&c.public, successor, b_t, &noise, values[1..=n_open].to_vec(), sigma, &p.uploads);
    assert_ne!(a.digest(), b.digest());
    Checked { inputs: RecordInputs { label: label(0), uploads: p.uploads, noise }, a, b }
}

fn charge(c: &Committee, s: &Setup) -> u64 {
    c.public.cfg.accountant.charge(s.policy_sigma_milli)
}

fn successor_parameters(c: &Committee, m: usize, rng: &mut ChaCha20Rng) -> (Arc<Public>, Vec<crypto::Identity>) {
    let ids: Vec<crypto::Identity> = (0..m).map(|_| crypto::Identity::generate(rng)).collect();
    let cfg = Config { m, ..c.public.cfg.clone() };
    let next = Public::new(cfg, ids.iter().map(|i| i.public()).collect(), c.public.clients.clone());
    (Arc::new(next), ids)
}

#[test]
fn split_prepare_votes_on_one_buffer_do_not_halt_the_state() {
    let mut rng = ChaCha20Rng::from_seed([60; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let state = c.members[0].state;
    let x = checked_list(&mut c, batch.clone(), s.policy_sigma_milli);
    // The server shows record A to half the committee and record B to the other half.
    let va: Vec<Vote> = c.members[..4].iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let vb: Vec<Vote> = c.members[4..].iter_mut().map(|m| m.prepare(&x.b).unwrap()).collect();
    assert!(Certificate::<PrepareCert>::from_votes(&x.a.digest(), va, q).is_none());
    assert!(Certificate::<PrepareCert>::from_votes(&x.b.digest(), vb, q).is_none());
    // In view 0 each member refuses the other record, as before.
    assert_eq!(c.members[0].prepare(&x.b).unwrap_err(), Refusal::AlreadyVoted);
    assert_eq!(c.members[4].prepare(&x.a).unwrap_err(), Refusal::AlreadyVoted);
    assert!(c.members.iter().all(|m| m.ledgers.is_empty() && m.state == state), "nothing was charged");
    // An honest server releases the same buffer in view 1, charging each client once.
    let out = c.release(label(0), batch);
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &(0..s.k).collect::<Vec<_>>()));
    let ch = charge(&c, &s);
    for m in &c.members {
        assert!(clients.iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch)));
        assert_eq!(m.state, c.members[0].state);
    }
}

#[test]
fn a_split_across_two_lists_does_not_halt_the_state() {
    let mut rng = ChaCha20Rng::from_seed([61; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
    let ups = updates(2 * s.k, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let state = c.members[0].state;
    let x = checked_list(&mut c, all[..s.k].to_vec(), s.policy_sigma_milli);
    // Half the committee prepares list A. The server then moves the other half to list B,
    // which they may join before their own prepare vote, and which cannot be certified.
    for m in c.members[..4].iter_mut() { m.prepare(&x.a).unwrap(); }
    let list_b = BufferProposal { predecessor: state, label: label(0), uploads: all[s.k..].to_vec(), reduces: None };
    let vb: Vec<Vote> = c.members[4..].iter_mut().map(|m| m.admit(&list_b).unwrap()).collect();
    assert!(vb.len() < q);
    // In view 0 neither half can complete anything: the second half has left list A for good.
    for m in c.members[4..].iter_mut() { assert!(m.prepare(&x.a).is_err()); }
    for m in c.members[..4].iter_mut() { assert_eq!(m.admit(&list_b).unwrap_err(), Refusal::AlreadyVoted); }
    // An honest server proposes list B in view 1, and every member joins it.
    let out = c.release(label(0), all[s.k..].to_vec());
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &(s.k..2 * s.k).collect::<Vec<_>>()));
    let ch = charge(&c, &s);
    for m in &c.members {
        assert!(clients[..s.k].iter().all(|cl| !m.ledgers.contains_key(&cl.id)), "list A charged no one");
        assert!(clients[s.k..].iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch)));
    }
}

#[test]
fn a_member_that_committed_alone_returns_when_a_later_view_certifies_another_record() {
    let mut rng = ChaCha20Rng::from_seed([62; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let state = c.members[0].state;
    let x = checked_list(&mut c, batch, s.policy_sigma_milli);
    // Every member prepares A in view 0, but the server shows the certificate to two members only.
    let va: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let cert_a = Certificate::<PrepareCert>::from_votes(&x.a.digest(), va, q).unwrap();
    for m in c.members[..2].iter_mut() { m.commit(&x.a, &cert_a).unwrap(); }
    assert!(c.members[..2].iter().all(|m| m.state != state && m.pending_commit().is_some()));
    // The six others move to view 1 and certify B, which differs from A in its check values.
    let vb: Vec<Vote> = c.members[2..].iter_mut().map(|m| m.prepare_in(&x.b, 1).unwrap()).collect();
    let cert_b = Certificate::<PrepareCert>::from_votes_in(&x.b.digest(), 1, vb, q).unwrap();
    // The two that committed A cannot vote in this state any more, so B is certified without them.
    assert!(c.members[0].prepare_in(&x.b, 1).is_err());
    // On B's certificate from a later view they return to the state and commit B.
    let acks: Vec<Vote> = c.members.iter_mut().map(|m| m.commit_with(&x.b, &cert_b, Some(&x.inputs)).unwrap()).collect();
    let commit_b = Certificate::<CommitCert>::from_votes_in(&x.b.digest(), 1, acks, q).unwrap();
    let ch = charge(&c, &s);
    let succ = c.members[2].state;
    for m in &c.members {
        assert_eq!(m.state, succ);
        assert!(clients.iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch)), "each client is charged once");
    }
    // A was never opened, and no member will open it.
    let fake = Certificate::<CommitCert>::from_votes(&x.a.digest(), vec![], 0).unwrap();
    for m in c.members.iter_mut() { assert_eq!(m.open(&x.a.digest(), &fake).unwrap_err(), Refusal::NotCommitted); }
    let inputs: Vec<Arc<Input>> = x.inputs.uploads.iter().chain(x.inputs.noise.iter()).cloned().collect();
    let out = c.open(&x.b, &commit_b, &inputs, Metrics::default());
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &(0..s.k).collect::<Vec<_>>()));
    assert!(c.members.iter().all(|m| m.pending_commit().is_none()), "the commit certificate made B final");
}

#[test]
fn an_honest_server_finishes_a_record_that_only_some_members_committed() {
    let mut rng = ChaCha20Rng::from_seed([63; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
    let ups = updates(2 * s.k, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let state = c.members[0].state;
    let x = checked_list(&mut c, all[..s.k].to_vec(), s.policy_sigma_milli);
    let va: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let cert_a = Certificate::<PrepareCert>::from_votes(&x.a.digest(), va, q).unwrap();
    for m in c.members[..3].iter_mut() { m.commit(&x.a, &cert_a).unwrap(); }
    // The server then moves the five others to another list, which they leave A for.
    let other = BufferProposal { predecessor: state, label: label(0), uploads: all[s.k..].to_vec(), reduces: None };
    for m in c.members[3..].iter_mut() { m.enter_view(1); m.admit(&other).unwrap(); }
    // A replacement honest server finishes A: the five commit it from its inputs.
    let out = c.complete_pending().expect("a pending record");
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &(0..s.k).collect::<Vec<_>>()));
    let ch = charge(&c, &s);
    let succ = c.members[0].state;
    for m in &c.members {
        assert_eq!(m.state, succ);
        assert!(clients[..s.k].iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch)));
        assert!(clients[s.k..].iter().all(|cl| !m.ledgers.contains_key(&cl.id)));
    }
    // The next release proceeds normally.
    let next = uploads(&c, &clients[s.k..], &ups[s.k..], 1, &mut rng);
    assert_eq!(c.release(label(1), next).status, Status::Released);
}

#[test]
fn no_later_view_can_replace_a_record_that_has_a_commit_certificate() {
    let mut rng = ChaCha20Rng::from_seed([64; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let x = checked_list(&mut c, batch, s.policy_sigma_milli);
    let va: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let cert_a = Certificate::<PrepareCert>::from_votes(&x.a.digest(), va, q).unwrap();
    // A quorum commits A, so a commit certificate for A exists.
    let acks: Vec<Vote> = c.members[..q].iter_mut().map(|m| m.commit(&x.a, &cert_a).unwrap()).collect();
    let commit_a = Certificate::<CommitCert>::from_votes(&x.a.digest(), acks, q).unwrap();
    // The server tries to certify B in any later view: only the members that did not commit A
    // can still vote in this state, and they are fewer than a quorum.
    for view in 1..4 {
        let vb: Vec<Vote> = c.members.iter_mut().filter_map(|m| m.prepare_in(&x.b, view).ok()).collect();
        assert_eq!(vb.len(), s.m - q, "view {view}");
        assert!(Certificate::<PrepareCert>::from_votes_in(&x.b.digest(), view, vb, q).is_none());
    }
    // A certificate assembled from too few votes is rejected, so no member rolls back.
    let short: Vec<Vote> = c.members[q..].iter_mut().filter_map(|m| m.prepare_in(&x.b, 3).ok()).collect();
    let forged = Certificate::<PrepareCert>::from_votes_in(&x.b.digest(), 3, short, 0).unwrap();
    for m in c.members[..q].iter_mut() {
        assert_eq!(m.commit_with(&x.b, &forged, Some(&x.inputs)).unwrap_err(), Refusal::BadCertificate);
    }
    // The two that voted for B in later views can no longer commit A from its view-0
    // certificate, since a member acknowledges only in its current view or a later one.
    for m in c.members[q..].iter_mut() {
        assert_eq!(m.commit_with(&x.a, &cert_a, Some(&x.inputs)).unwrap_err(), Refusal::StaleView);
    }
    // The two catch up from A's commit certificate, which no other record of the state can
    // ever have, and A opens.
    assert_eq!(c.catch_up(&x.a, &commit_a, &x.inputs), s.m);
    let inputs: Vec<Arc<Input>> = x.inputs.uploads.iter().chain(x.inputs.noise.iter()).cloned().collect();
    let out = c.open(&x.a, &commit_a, &inputs, Metrics::default());
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &(0..s.k).collect::<Vec<_>>()));
    let succ = c.members[0].state;
    assert!(c.members.iter().all(|m| m.state == succ && m.pending_commit().is_none()));
    let ch = charge(&c, &s);
    assert!(c.members.iter().all(|m| clients.iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch))));
}

#[test]
fn a_record_certified_in_an_earlier_view_cannot_commit_once_a_later_view_has_voted() {
    let mut rng = ChaCha20Rng::from_seed([66; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let state = c.members[0].state;
    let x = checked_list(&mut c, batch, s.policy_sigma_milli);
    // The server certifies A in view 0 and keeps the certificate. It then certifies B in view 1.
    let va: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let cert_a = Certificate::<PrepareCert>::from_votes(&x.a.digest(), va, q).unwrap();
    let vb: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare_in(&x.b, 1).unwrap()).collect();
    let cert_b = Certificate::<PrepareCert>::from_votes_in(&x.b.digest(), 1, vb, q).unwrap();
    // Without the view rule it could now collect a commit certificate for A and then roll the
    // members over to B. Every member refuses to commit A from the earlier view.
    for m in c.members.iter_mut() {
        assert_eq!(m.commit_with(&x.a, &cert_a, Some(&x.inputs)).unwrap_err(), Refusal::StaleView);
    }
    assert!(c.members.iter().all(|m| m.state == state && m.ledgers.is_empty()));
    // B commits in view 1, and its commit certificate is the only one for this state.
    let acks: Vec<Vote> = c.members.iter_mut().map(|m| m.commit_with(&x.b, &cert_b, Some(&x.inputs)).unwrap()).collect();
    let commit_b = Certificate::<CommitCert>::from_votes_in(&x.b.digest(), 1, acks, q).unwrap();
    for m in c.members.iter_mut() {
        assert!(m.commit_with(&x.a, &cert_a, Some(&x.inputs)).is_err(), "A can never be committed");
    }
    let inputs: Vec<Arc<Input>> = x.inputs.uploads.iter().chain(x.inputs.noise.iter()).cloned().collect();
    let out = c.open(&x.b, &commit_b, &inputs, Metrics::default());
    assert_eq!(out.status, Status::Released);
    let ch = charge(&c, &s);
    assert!(c.members.iter().all(|m| clients.iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch))));
}

#[test]
fn a_locked_member_votes_only_for_its_record_and_waits_for_the_commit_certificate() {
    let mut rng = ChaCha20Rng::from_seed([67; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
    let ups = updates(2 * s.k, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let state = c.members[0].state;
    let x = checked_list(&mut c, all[..s.k].to_vec(), s.policy_sigma_milli);
    let va: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let cert_a = Certificate::<PrepareCert>::from_votes(&x.a.digest(), va, q).unwrap();
    for m in c.members[..2].iter_mut() { m.commit(&x.a, &cert_a).unwrap(); }
    let succ = c.members[0].state;
    // Until it sees A's commit certificate, a member that committed A takes no part in the
    // next state, so a later view that replaces A cannot leave it behind.
    let next = BufferProposal { predecessor: succ, label: label(1), uploads: all[s.k..].to_vec(), reduces: None };
    assert_eq!(c.members[0].admit(&next).unwrap_err(), Refusal::NotFinal);
    // In a later view it votes for A again, and for B only on a certificate for B from a view
    // after its lock.
    assert_eq!(c.members[0].prepare_in(&x.b, 1).unwrap_err(), Refusal::NotFinal);
    c.members[0].prepare_in(&x.a, 1).unwrap();
    let vb: Vec<Vote> = c.members[2..].iter_mut().map(|m| m.prepare_in(&x.b, 1).unwrap()).collect();
    let cert_b = Certificate::<PrepareCert>::from_votes_in(&x.b.digest(), 1, vb, q).unwrap();
    assert_eq!(c.members[1].prepare_with(&x.b, 2, Some(&cert_a), Some(&x.inputs)).unwrap_err(), Refusal::NotFinal);
    c.members[1].prepare_with(&x.b, 2, Some(&cert_b), Some(&x.inputs)).unwrap();
    assert_eq!(c.members[1].state, state, "the certificate for B returned it to the state");
    assert!(c.members[1].ledgers.is_empty());
}

#[test]
fn a_state_whose_votes_were_split_can_still_be_handed_off() {
    let mut rng = ChaCha20Rng::from_seed([65; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
    let ups = updates(2 * s.k, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let x = checked_list(&mut c, all[..s.k].to_vec(), s.policy_sigma_milli);
    for m in c.members[..4].iter_mut() { m.prepare(&x.a).unwrap(); }
    for m in c.members[4..].iter_mut() { m.prepare(&x.b).unwrap(); }
    // The handoff shares the vote of each view, so it goes ahead in view 1.
    let (next_pp, ids) = successor_parameters(&c, s.m, &mut rng);
    let mut next = c.hand_off(next_pp, ids, 1).expect("handoff after a split");
    assert!(c.members.iter().all(|m| m.handed_off.is_some()));
    // Neither split record was charged, and the new committee releases normally.
    assert!(next.members.iter().all(|m| m.ledgers.is_empty()));
    let fresh = uploads(&next, &clients[s.k..], &ups[s.k..], 1, &mut rng);
    assert_eq!(next.release(label(1), fresh).status, Status::Released);
}

/// Catch-up over several releases (Section 4.8 of the paper). A member that stays silent for three
/// releases, as d_p allows, replays the records it missed in order from their commit certificates.
/// It refuses a later record before an earlier one, and a record that its certificate does not
/// cover. It then holds the same ledgers and state as the others and takes part in the next release.
#[test]
fn a_member_offline_for_several_releases_replays_them_in_order_and_rejoins() {
    let mut rng = ChaCha20Rng::from_seed([71; 32]);
    let s = Setup { m: 8, f_p: 1, d_p: 1, zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let lag = s.m - 1;
    let genesis = c.members[lag].state;
    c.online[lag] = false;
    let mut missed = Vec::new();
    for round in 0..3u64 {
        let ups = updates(s.k, s.d, round);
        let out = c.release(label(round), uploads(&c, &clients, &ups, round, &mut rng));
        assert_eq!(out.status, Status::Released, "round {round}");
        assert!(out.dropped_clients.is_empty());
        let (uploads, noise) = out.inputs.split_at(s.k);
        let inputs = RecordInputs { label: label(round), uploads: uploads.to_vec(), noise: noise.to_vec() };
        missed.push((out.record.unwrap(), out.commit_certificate.unwrap(), inputs));
    }
    let head = c.members[0].state;
    assert!(c.members[..lag].iter().all(|m| m.state == head));
    assert_eq!(c.members[lag].state, genesis, "the silent member took no part");

    // Out of order: the second record extends a state the member has not reached.
    let (r1, c1, i1) = &missed[1];
    assert!(c.members[lag].catch_up(r1, c1, Some(i1)).is_err());
    assert_eq!(c.members[lag].state, genesis);
    // A record that its certificate does not cover is refused.
    let (r0, c0, i0) = &missed[0];
    let mut forged = r0.clone();
    forged.successor[0] ^= 1;
    assert_eq!(c.members[lag].catch_up(&forged, c0, Some(i0)).unwrap_err(), Refusal::BadCertificate);
    assert_eq!(c.members[lag].state, genesis);

    // In order, each record is accepted and the member ends on the others' state and ledgers.
    for (record, cert, inputs) in &missed {
        c.members[lag].catch_up(record, cert, Some(inputs)).unwrap();
    }
    assert_eq!(c.members[lag].state, head);
    assert_eq!(c.members[lag].ledgers, c.members[0].ledgers);
    assert_eq!(c.members[lag].retired, c.members[0].retired);

    // Back online, it takes part in the next release and stays in step.
    c.online[lag] = true;
    let ups = updates(s.k, s.d, 3);
    let out = c.release(label(3), uploads(&c, &clients, &ups, 3, &mut rng));
    assert_eq!(out.status, Status::Released);
    let next = c.members[0].state;
    assert_ne!(next, head);
    assert!(c.members.iter().all(|m| m.state == next && m.ledgers == c.members[0].ledgers));
    assert!(out.inputs.iter().any(|x| x.meta.role == Role::Noise(lag as u64 + 1)),
            "the returning member contributed noise");
}

#[test]
fn a_final_member_resends_its_commit_vote_and_signs_none_in_another_view() {
    let mut rng = ChaCha20Rng::from_seed([72; 32]);
    let s = Setup { zero_noise: true, ..Setup::small() };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let q = c.public.cfg.quorum();
    let x = checked_list(&mut c, batch, s.policy_sigma_milli);
    // A is prepared in view 0, where nobody commits it, and again in view 1, where it commits.
    let v0: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare(&x.a).unwrap()).collect();
    let cert_a0 = Certificate::<PrepareCert>::from_votes(&x.a.digest(), v0, q).unwrap();
    let v1: Vec<Vote> = c.members.iter_mut().map(|m| m.prepare_in(&x.a, 1).unwrap()).collect();
    let cert_a1 = Certificate::<PrepareCert>::from_votes_in(&x.a.digest(), 1, v1, q).unwrap();
    let acks: Vec<Vote> = c.members.iter_mut().map(|m| m.commit_with(&x.a, &cert_a1, Some(&x.inputs)).unwrap()).collect();
    let commit_a = Certificate::<CommitCert>::from_votes_in(&x.a.digest(), 1, acks.clone(), q).unwrap();
    let inputs: Vec<Arc<Input>> = x.inputs.uploads.iter().chain(x.inputs.noise.iter()).cloned().collect();
    assert_eq!(c.open(&x.a, &commit_a, &inputs, Metrics::default()).status, Status::Released);
    assert!(c.members.iter().all(|m| m.pending_commit().is_none()), "A is final at every member");
    // Asked again in view 1, each member resends the vote it sent, not a new signature.
    for (m, sent) in c.members.iter_mut().zip(&acks) {
        let again = m.commit_with(&x.a, &cert_a1, Some(&x.inputs)).unwrap();
        assert_eq!(format!("{again:?}"), format!("{sent:?}"));
    }
    // Shown A's view-0 prepare certificate, no member signs a commit vote in view 0, so the
    // server cannot present A as committed in a view where no member locked on it.
    for m in c.members.iter_mut() {
        assert_eq!(m.commit_with(&x.a, &cert_a0, Some(&x.inputs)).unwrap_err(), Refusal::AlreadyFinal);
    }
    let ch = charge(&c, &s);
    assert!(c.members.iter().all(|m| clients.iter().all(|cl| m.ledgers.get(&cl.id) == Some(&ch))));
}
