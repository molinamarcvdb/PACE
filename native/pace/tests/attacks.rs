//! The active-server attacks of the paper's attack table, mounted against the committee at every
//! committee size of the liveness table, with up to f_p corrupt members colluding with the server.
//!
//! Each attack checks safety at every size: the server never obtains an uncharged aggregate, one
//! with less noise, or a wrong one, and no client is charged twice. Where the liveness conditions
//! of the paper's appendix hold, the release also completes.
//!
//! Each test checks one property of the release layer that the privacy proof uses, or a
//! guarantee of an extension (manuscripts/sp2027/derivations/core_extensions.tex):
//! - P1, one chain and consume-once: `conflicting_proposals_with_f_p_equivocating_members_prepare_at_most_one`,
//!   `replayed_uploads_and_capped_clients_get_no_second_opening_or_charge`,
//!   `split_prepare_votes_certify_at_most_one_record_and_a_later_view_releases_the_state` (the second extension).
//! - P2, charge before response: `no_member_releases_opening_information_before_a_commit_quorum`,
//!   `a_retried_commit_or_interrupted_delivery_returns_the_same_result_without_a_second_charge`.
//! - P3, binding and honest noise: `altered_uploads_and_records_are_refused_before_any_charge`,
//!   `omitted_or_substituted_noise_inputs_get_no_vote`,
//!   `forged_envelopes_of_honest_inputs_are_refused_before_any_charge`, and
//!   `without_the_envelope_binding_a_server_opens_a_noise_free_sum` for why the binding is in the core.
//! - First extension, budget integrity: `altered_opening_responses_never_change_the_result_and_charges_stand`,
//!   `inconsistent_sharings_and_lying_members_are_handled_before_any_charge`.

use pace::lwr::Structure;
use pace::protocol::*;
use pace::server::{Committee, Status};
use pace::setup::{build, label, Profile, Setup};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::sync::Arc;

/// (m, f_p, d_p) with f_p + d_p < m/3: the sizes of the liveness table, each at the largest f_p,
/// and the paper's deployed settings with d_p > 0.
const SIZES: [(usize, usize, usize); 8] =
    [(4, 1, 0), (8, 2, 0), (8, 1, 1), (10, 3, 0), (10, 1, 2), (12, 3, 0), (32, 10, 0), (32, 5, 5)];

fn setup(m: usize, f_p: usize, d_p: usize) -> Setup { Setup { m, f_p, d_p, ..Setup::small() } }

fn updates(k: usize, d: usize, round: u64) -> Vec<Vec<i64>> {
    (0..k).map(|i| (0..d).map(|j| ((i * 31 + j * 7 + round as usize * 13) % 41) as i64 - 20).collect()).collect()
}

fn expected_sum(ups: &[Vec<i64>], keep: &[usize], extra: &[Vec<i64>]) -> Vec<i64> {
    let d = ups[0].len();
    let wrap = |x: i64| { let r = x.rem_euclid(65537); if r > 65537 / 2 { r - 65537 } else { r } };
    (0..d).map(|j| wrap(keep.iter().map(|&i| ups[i][j]).sum::<i64>() + extra.iter().map(|z| z[j]).sum::<i64>())).collect()
}

fn uploads<M>(c: &Committee<M>, clients: &[Client], ups: &[Vec<i64>], round: u64, rng: &mut ChaCha20Rng) -> Vec<Arc<Input>> {
    clients.iter().zip(ups).map(|(cl, u)| Arc::new(cl.upload(&c.public, label(round), round, u, rng))).collect()
}

fn included_noise<M: AsRef<Member>>(c: &Committee<M>, excluded: &[u64]) -> Vec<Vec<i64>> {
    c.members
        .iter()
        .map(|m| m.as_ref())
        .filter(|m| !excluded.contains(&m.index))
        .filter_map(|m| m.last_noise.clone())
        .collect()
}

fn seeded(tag: u8, m: usize, f_p: usize, d_p: usize) -> ChaCha20Rng {
    let mut seed = [tag; 32];
    seed[0] = m as u8;
    seed[1] = f_p as u8;
    seed[2] = d_p as u8;
    ChaCha20Rng::from_seed(seed)
}

/// Every member's ledger holds `charge` for each listed client and nothing for the others.
fn charged_once<M: AsRef<Member>>(c: &Committee<M>, clients: &[Client], charged: &[usize], charge: u64) -> bool {
    c.members.iter().all(|m| clients.iter().enumerate().all(|(i, cl)| {
        let got = m.as_ref().ledgers.get(&cl.id).copied();
        if charged.contains(&i) { got == Some(charge) } else { got.is_none() }
    }))
}

fn admit_all(c: &mut Committee, p: &BufferProposal) -> Certificate<BufferCert> {
    let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(p).unwrap()).collect();
    let b_t = c.members[0].buffer_digest_for(p);
    Certificate::from_votes(&b_t, votes, c.public.cfg.quorum()).unwrap()
}

#[test]
fn honest_release_opens_the_noisy_sum_and_charges_each_client_once() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(1, m, f_p, d_p);
        let s = setup(m, f_p, d_p);
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        assert_eq!(out.status, Status::Released, "m={m}");
        let all: Vec<usize> = (0..s.k).collect();
        assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &included_noise(&c, &[])), "m={m}");
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        assert!(charged_once(&c, &clients, &all, charge), "m={m}");
        assert!(c.members.iter().all(|x| x.state == c.members[0].state), "m={m}");
    }
}

#[test]
fn altered_uploads_and_records_are_refused_before_any_charge() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(2, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let batch = uploads(&c, &clients, &ups, 0, &mut rng);
        let state = c.members[0].state;
        let alterations: [fn(&mut Input); 3] = [|u| u.masked[0] ^= 1, |u| u.masked_digest[0] ^= 1, |u| u.meta.model_version += 1];
        for alter in alterations {
            let mut tampered = batch.clone();
            let mut u = (*tampered[1]).clone();
            alter(&mut u);
            tampered[1] = Arc::new(u);
            let p = BufferProposal { predecessor: state, label: label(0), uploads: tampered, reduces: None };
            // Every honest member refuses; the f_p corrupt ones alone are below a quorum.
            for x in c.members.iter_mut() { assert!(matches!(x.admit(&p), Err(Refusal::BadUpload(1, _))), "m={m}"); }
            assert!(c.public.cfg.quorum() > f_p);
        }
        // An altered protected sum or ledger successor is refused at prepare.
        let p = BufferProposal { predecessor: state, label: label(0), uploads: batch, reduces: None };
        let cert = admit_all(&mut c, &p);
        let b_t = c.members[0].buffer_digest_for(&p);
        let mut noise: Vec<Arc<Input>> = c.members.iter_mut().map(|x| x.contribute_noise(&cert).unwrap()).collect();
        noise.sort_by_key(|x| x.meta.role);
        let nd = noise_digest(&c.public.pp, &noise);
        let nvotes: Vec<Vote> = c.members.iter_mut().filter_map(|x| x.vote_noise(&noise).ok()).collect();
        let ncert = Certificate::from_votes(&noise_list_message(&b_t, &nd), nvotes, c.public.cfg.quorum()).unwrap();
        let values: Vec<CheckValue> = c.members.iter_mut().map(|x| x.check_values(&noise, &ncert).unwrap()).collect();
        let check = find_check_certificate(&c.public.cfg, &values).unwrap();
        let successor = c.members[0].expected_successor().unwrap();
        let good = release_record(&c.public, successor, b_t, &noise, check, s.policy_sigma_milli, &p.uploads);
        let mut bad_aggregate = good.clone();
        bad_aggregate.aggregate_digest[0] ^= 1;
        let mut bad_successor = good.clone();
        bad_successor.successor[0] ^= 1;
        for x in c.members.iter_mut() {
            assert_eq!(x.prepare(&bad_aggregate).unwrap_err(), Refusal::Mismatch("aggregate"), "m={m}");
            assert_eq!(x.prepare(&bad_successor).unwrap_err(), Refusal::Mismatch("successor"), "m={m}");
        }
        assert!(c.members.iter().all(|x| x.ledgers.is_empty()), "nothing charged, m={m}");
    }
}

#[test]
fn omitted_or_substituted_noise_inputs_get_no_vote() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(3, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let p = BufferProposal { predecessor: c.members[0].state, label: label(0), uploads: uploads(&c, &clients, &ups, 0, &mut rng), reduces: None };
        let cert = admit_all(&mut c, &p);
        let mut noise: Vec<Arc<Input>> = c.members.iter_mut().map(|x| x.contribute_noise(&cert).unwrap()).collect();
        noise.sort_by_key(|x| x.meta.role);
        // Omission: a list with fewer than m - d_p noise inputs could carry no honest mask.
        let short = &noise[..m - d_p - 1];
        for x in c.members.iter_mut() { assert_eq!(x.vote_noise(short).unwrap_err(), Refusal::BadNoise("too few noise inputs"), "m={m}"); }
        // Substitution: a noise input altered after its member signed it.
        let mut swapped = noise.clone();
        let mut z = (*swapped[0]).clone();
        z.masked[0] ^= 1;
        swapped[0] = Arc::new(z);
        for x in c.members.iter_mut() { assert!(matches!(x.vote_noise(&swapped), Err(Refusal::BadNoise(_)) | Err(Refusal::BadUpload(..))), "m={m}"); }
        assert!(c.members.iter().all(|x| x.ledgers.is_empty()), "nothing charged, m={m}");
    }
}

#[test]
fn conflicting_proposals_with_f_p_equivocating_members_prepare_at_most_one() {
    for (m, f_p, d_p) in SIZES {
        let q = 2 * m / 3 + 1;
        let mut rng = seeded(4, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
        let mut c = c.into_faulty();
        assert_eq!(c.public.cfg.quorum(), q);
        for x in c.members.iter_mut().rev().take(f_p) { x.behaviour = Behaviour::Equivocate; }
        let ups = updates(2 * s.k, s.d, 0);
        let all = uploads(&c, &clients, &ups, 0, &mut rng);
        let state = c.members[0].as_ref().state;
        // The server takes each list in turn through admission, noise and the consistency check.
        // Before prepare nothing is charged or opened, so honest members follow it to the second
        // list, and both lists end with a complete record.
        let mut records = Vec::new();
        for batch in [all[..s.k].to_vec(), all[s.k..].to_vec()] {
            let p = BufferProposal { predecessor: state, label: label(0), uploads: batch, reduces: None };
            let votes: Vec<Vote> = c.members.iter_mut().map(|x| x.admit(&p).unwrap()).collect();
            let b_t = c.members[0].as_ref().buffer_digest_for(&p);
            let cert = Certificate::from_votes(&b_t, votes, q).unwrap();
            let mut noise: Vec<Arc<Input>> = c.members.iter_mut().map(|x| x.contribute_noise(&cert).unwrap()).collect();
            noise.sort_by_key(|x| x.meta.role);
            let nd = noise_digest(&c.public.pp, &noise);
            let nvotes: Vec<Vote> = c.members.iter_mut().filter_map(|x| x.vote_noise(&noise).ok()).collect();
            let ncert = Certificate::from_votes(&noise_list_message(&b_t, &nd), nvotes, q).unwrap();
            let values: Vec<CheckValue> = c.members.iter_mut().map(|x| x.check_values(&noise, &ncert).unwrap()).collect();
            let check = find_check_certificate(&c.public.cfg, &values).unwrap();
            let successor = c.members[0].as_ref().expected_successor().unwrap();
            records.push((p.clone(), release_record(&c.public, successor, b_t, &noise, check, s.policy_sigma_milli, &p.uploads)));
        }
        let (first, second) = (&records[0], &records[1]);
        // No honest member prepares the record of the list it left, so with the f_p corrupt
        // members alone that record stays below a quorum and can never be committed or opened.
        let votes_first = c.members.iter_mut().filter_map(|x| x.prepare(&first.1).ok()).count();
        assert!(votes_first <= f_p && votes_first < q, "the abandoned list was prepared: m={m} f_p={f_p}");
        let votes_second = c.members.iter_mut().filter_map(|x| x.prepare(&second.1).ok()).count();
        assert!(votes_second >= m - f_p, "the current list was not prepared: m={m} f_p={f_p}");
        // An honest member never returns to the list it left, before or after its prepare vote.
        for (i, x) in c.members.iter_mut().enumerate() {
            if i < m - f_p { assert_eq!(x.admit(&first.0).unwrap_err(), Refusal::AlreadyVoted, "m={m}"); }
        }
        assert!(c.members.iter().all(|x| x.as_ref().ledgers.is_empty()), "nothing charged before commit, m={m}");
    }
}

#[test]
fn replayed_uploads_and_capped_clients_get_no_second_opening_or_charge() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(5, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let batch = uploads(&c, &clients, &ups, 0, &mut rng);
        assert_eq!(c.release(label(0), batch.clone()).status, Status::Released, "m={m}");
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        assert_eq!(c.release(label(0), batch).status, Status::AbortedBeforeCommit("no buffer certificate"), "m={m}");
        let all: Vec<usize> = (0..s.k).collect();
        assert!(charged_once(&c, &clients, &all, charge), "replay charged again, m={m}");

        let mut rng = seeded(6, m, f_p, d_p);
        let s = Setup { zero_noise: true, epsilon_max: 2.2, policy_sigma_milli: 3000, ..setup(m, f_p, d_p) };
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let acc = c.public.cfg.accountant;
        let max_releases = acc.budget() / acc.charge(s.policy_sigma_milli);
        for round in 0..max_releases {
            let ups = updates(s.k, s.d, round);
            assert_eq!(c.release(label(round), uploads(&c, &clients, &ups, round, &mut rng)).status, Status::Released, "m={m}");
        }
        let ups = updates(s.k, s.d, 99);
        assert_eq!(c.release(label(99), uploads(&c, &clients, &ups, 99, &mut rng)).status,
                   Status::AbortedBeforeCommit("no buffer certificate"), "m={m}");
        for x in &c.members { for cl in &clients { assert!(acc.epsilon(x.ledgers[&cl.id]) <= s.epsilon_max, "m={m}"); } }
    }
}

#[test]
fn no_member_releases_opening_information_before_a_commit_quorum() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(7, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let fake = Certificate::raw([0; 32], vec![]);
        let ups = updates(s.k, s.d, 0);
        let out = c.commit_only(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        assert_eq!(out.status, Status::Committed, "m={m}");
        let digest = out.record.unwrap().digest();
        // Without a valid commit certificate, every member refuses; the f_p corrupt members'
        // responses alone are fewer than the r needed to reconstruct.
        for x in &mut c.members { assert_eq!(x.open(&digest, &fake).unwrap_err(), Refusal::BadCertificate, "m={m}"); }
        assert!(c.public.cfg.threshold() > f_p);
    }
}

#[test]
fn altered_opening_responses_never_change_the_result_and_charges_stand() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(8, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let mut c = c.into_faulty();
        for x in c.members.iter_mut().rev().take(f_p) { x.behaviour = Behaviour::WrongOpeningShare; }
        let ups = updates(s.k, s.d, 0);
        let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        let all: Vec<usize> = (0..s.k).collect();
        let n_open = c.public.cfg.n_open();
        if m - f_p >= n_open {
            assert_eq!(out.status, Status::Released, "m={m}");
            assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &[]), "m={m}");
        } else {
            assert_eq!(out.status, Status::AbortedAfterCommit, "m={m}");
            assert!(out.aggregate.is_none());
        }
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        assert!(charged_once(&c, &clients, &all, charge), "m={m}");
    }
}

#[test]
fn a_retried_commit_or_interrupted_delivery_returns_the_same_result_without_a_second_charge() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(9, m, f_p, d_p);
        let s = setup(m, f_p, d_p);
        let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let mut c = c.into_faulty();
        for x in c.members.iter_mut().rev().take(f_p) { x.behaviour = Behaviour::WithholdOpening; }
        let ups = updates(s.k, s.d, 0);
        let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        let n_open = c.public.cfg.n_open();
        let expected = if m - f_p >= n_open { Status::Released } else { Status::AbortedAfterCommit };
        assert_eq!(out.status, expected, "m={m}");
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        let all: Vec<usize> = (0..s.k).collect();
        assert!(charged_once(&c, &clients, &all, charge), "m={m}");
        // The withholding members return; two retries resend cached responses.
        for x in c.members.iter_mut() { x.behaviour = Behaviour::Honest; }
        let (record, cert) = (out.record.unwrap(), out.commit_certificate.unwrap());
        let first = c.open(&record, &cert, &out.inputs, Default::default());
        let second = c.open(&record, &cert, &out.inputs, Default::default());
        assert_eq!(first.status, Status::Released, "m={m}");
        assert_eq!(first.aggregate, second.aggregate, "m={m}");
        assert_eq!(first.aggregate.unwrap(), expected_sum(&ups, &all, &included_noise(&c, &[])), "m={m}");
        if let Some(agg) = out.aggregate { assert_eq!(Some(agg), second.aggregate, "m={m}"); }
        assert!(charged_once(&c, &clients, &all, charge), "retry charged again, m={m}");
    }
}

#[test]
fn inconsistent_sharings_and_lying_members_are_handled_before_any_charge() {
    for (m, f_p, d_p) in SIZES {
        // Inconsistent client sharings are dropped and their clients are not charged.
        let mut rng = seeded(10, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let mut batch = uploads(&c, &clients, &ups, 0, &mut rng);
        for bad in [2usize, 7] {
            batch[bad] = Arc::new(clients[bad].upload_with(&c.public, label(0), 0, &ups[bad], Some(bad % s.m), &mut rng));
        }
        let out = c.release(label(0), batch);
        assert_eq!(out.status, Status::Released, "m={m}");
        let mut dropped = out.dropped_clients.clone();
        dropped.sort();
        assert_eq!(dropped, vec![2, 7], "m={m}");
        let keep: Vec<usize> = (0..s.k).filter(|i| *i != 2 && *i != 7).collect();
        assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &keep, &[]), "m={m}");
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        assert!(charged_once(&c, &clients, &keep, charge), "m={m}");

        // f_p members that lie in the check are left out of its certificate.
        let mut rng = seeded(11, m, f_p, d_p);
        let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let mut c = c.into_faulty();
        for x in c.members.iter_mut().rev().take(f_p) { x.behaviour = Behaviour::LieInCheck; }
        let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        let liars: Vec<u64> = ((m - f_p + 1) as u64..=m as u64).collect();
        match out.status {
            Status::Released => {
                assert!(out.record.unwrap().check.iter().all(|v| !liars.contains(&v.member)), "m={m}");
                let all: Vec<usize> = (0..s.k).collect();
                assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &[]), "m={m}");
            }
            _ => assert!(c.members.iter().all(|x| x.ledgers.is_empty()), "aborted after a charge, m={m}"),
        }

        // f_p members whose noise sharings are inconsistent are excluded; with f_p <= d_p fresh
        // noise from the others still completes the release.
        let mut rng = seeded(12, m, f_p, d_p);
        let s = setup(m, f_p, d_p);
        let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let mut c = c.into_faulty();
        for x in c.members.iter_mut().rev().take(f_p) { x.behaviour = Behaviour::InconsistentNoiseSharing; }
        let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        let bad: Vec<u64> = ((m - f_p + 1) as u64..=m as u64).collect();
        if out.status == Status::Released {
            let mut excluded = out.dropped_noise_members.clone();
            excluded.sort();
            assert_eq!(excluded, bad, "m={m}");
            let all: Vec<usize> = (0..s.k).collect();
            assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &included_noise(&c, &bad)), "m={m}");
        } else {
            assert!(f_p > d_p, "release should complete when f_p <= d_p, m={m}");
            assert!(c.members.iter().all(|x| x.ledgers.is_empty()), "aborted after a charge, m={m}");
        }
    }
}

#[test]
fn split_prepare_votes_certify_at_most_one_record_and_a_later_view_releases_the_state() {
    for (m, f_p, d_p) in SIZES {
        let q = 2 * m / 3 + 1;
        let mut rng = seeded(10, m, f_p, d_p);
        let s = Setup { zero_noise: true, ..setup(m, f_p, d_p) };
        let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let mut c = c.into_faulty();
        for x in c.members.iter_mut().rev().take(f_p) { x.behaviour = Behaviour::Equivocate; }
        let ups = updates(s.k, s.d, 0);
        let batch = uploads(&c, &clients, &ups, 0, &mut rng);
        let state = c.members[0].as_ref().state;
        let p = BufferProposal { predecessor: state, label: label(0), uploads: batch.clone(), reduces: None };
        let votes: Vec<Vote> = c.members.iter_mut().map(|x| x.admit(&p).unwrap()).collect();
        let b_t = c.members[0].as_ref().buffer_digest_for(&p);
        let cert = Certificate::from_votes(&b_t, votes, q).unwrap();
        let mut noise: Vec<Arc<Input>> = c.members.iter_mut().map(|x| x.contribute_noise(&cert).unwrap()).collect();
        noise.sort_by_key(|x| x.meta.role);
        let nd = noise_digest(&c.public.pp, &noise);
        let nvotes: Vec<Vote> = c.members.iter_mut().filter_map(|x| x.vote_noise(&noise).ok()).collect();
        let ncert = Certificate::from_votes(&noise_list_message(&b_t, &nd), nvotes, q).unwrap();
        let values: Vec<CheckValue> = c.members.iter_mut().map(|x| x.check_values(&noise, &ncert).unwrap()).collect();
        let check = values[..c.public.cfg.n_open()].to_vec();
        let mut reordered = check.clone();
        reordered.reverse();
        let successor = c.members[0].as_ref().expected_successor().unwrap();
        // Two valid records for the same buffer that differ only in the order of their check values.
        let a = release_record(&c.public, successor, b_t, &noise, check, s.policy_sigma_milli, &p.uploads);
        let b = release_record(&c.public, successor, b_t, &noise, reordered, s.policy_sigma_milli, &p.uploads);
        assert_ne!(a.digest(), b.digest());
        // The server splits the honest members between the two records, and the corrupt members
        // vote for both. At most one record reaches a quorum in the view.
        let honest = m - f_p;
        let mut va = 0;
        let mut vb = 0;
        for (i, x) in c.members.iter_mut().enumerate() {
            let corrupt = i >= honest;
            if i < honest / 2 || corrupt { va += x.prepare(&a).is_ok() as usize; }
            if i >= honest / 2 { vb += x.prepare(&b).is_ok() as usize; }
        }
        assert!(!(va >= q && vb >= q), "two records certified in one view: m={m} f_p={f_p}");
        assert!(c.members.iter().all(|x| x.as_ref().ledgers.is_empty()), "nothing charged by prepare, m={m}");
        // With honest delivery from then on, and the corrupt members following the protocol, the
        // state is released in a later view. (A corrupt member that keeps deviating can still
        // force aborts before any charge; silent members are covered by the liveness tests.)
        for x in c.members.iter_mut() { x.behaviour = Behaviour::Honest; }
        let out = c.release(label(0), batch);
        assert_eq!(out.status, Status::Released, "m={m} f_p={f_p} d_p={d_p}");
        let all: Vec<usize> = (0..s.k).collect();
        assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &included_noise(&c, &[])), "m={m}");
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        assert!(charged_once(&c, &clients, &all, charge), "m={m}");
    }
}

/// P3, the envelope binding of the core. A server can seal a share of its choice to any member
/// under an input's public context, so only the comparison of each envelope with the digest in
/// the dealer's signed statement stops it from replacing an honest sharing. Every member refuses
/// a forged client upload or forged noise inputs before anything is charged, whether the server
/// keeps the signed digests (the comparison fails) or replaces them (the signature fails).
#[test]
fn forged_envelopes_of_honest_inputs_are_refused_before_any_charge() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(12, m, f_p, d_p);
        let s = setup(m, f_p, d_p);
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let batch = uploads(&c, &clients, &ups, 0, &mut rng);
        let state = c.members[0].state;
        let zeros = vec![0i64; s.d];
        let redigest = |x: &Input| Input { envelope_digests: x.envelopes.iter().map(|e| e.digest()).collect(), ..x.clone() };
        let (sent, _) = forge_envelopes(&c.public, &batch[1], &zeros);
        for (forged, why) in [(redigest(&sent), "signature"), (sent, "envelope")] {
            let mut tampered = batch.clone();
            tampered[1] = Arc::new(forged);
            let p = BufferProposal { predecessor: state, label: label(0), uploads: tampered, reduces: None };
            for x in c.members.iter_mut() { assert_eq!(x.admit(&p).unwrap_err(), Refusal::BadUpload(1, why), "m={m}"); }
        }
        let p = BufferProposal { predecessor: state, label: label(0), uploads: batch, reduces: None };
        let cert = admit_all(&mut c, &p);
        let mut noise: Vec<Arc<Input>> = c.members.iter_mut().map(|x| x.contribute_noise(&cert).unwrap()).collect();
        noise.sort_by_key(|x| x.meta.role);
        let forged: Vec<Input> = noise.iter().map(|x| forge_envelopes(&c.public, x, &zeros).0).collect();
        let kept: Vec<Arc<Input>> = forged.iter().cloned().map(Arc::new).collect();
        let redigested: Vec<Arc<Input>> = forged.iter().map(|x| Arc::new(redigest(x))).collect();
        for (list, why) in [(redigested, "signature"), (kept, "envelope")] {
            for x in c.members.iter_mut() { assert_eq!(x.vote_noise(&list).unwrap_err(), Refusal::BadNoise(why), "m={m}"); }
        }
        assert!(c.members.iter().all(|x| x.ledgers.is_empty()), "nothing charged, m={m}");
    }
}

/// Why the binding belongs to the core. With members that accept any envelope that decrypts, a
/// server with no corrupt privatiser replaces every honest noise sharing by one of its own, and the
/// release opens the buffer's exact sum without noise. The share-consistency check passes, since
/// each forged sharing is consistent, so the first extension does not prevent this.
#[test]
fn without_the_envelope_binding_a_server_opens_a_noise_free_sum() {
    for (m, f_p, d_p) in SIZES {
        let mut rng = seeded(13, m, f_p, d_p);
        let s = setup(m, f_p, d_p);
        let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
        for x in c.members.iter_mut() { x.unbound_envelopes_for_tests = true; }
        let ups = updates(s.k, s.d, 0);
        let p = BufferProposal { predecessor: c.members[0].state, label: label(0), uploads: uploads(&c, &clients, &ups, 0, &mut rng), reduces: None };
        let cert = admit_all(&mut c, &p);
        let b_t = c.members[0].buffer_digest_for(&p);
        let mut honest: Vec<Arc<Input>> = c.members.iter_mut().map(|x| x.contribute_noise(&cert).unwrap()).collect();
        honest.sort_by_key(|x| x.meta.role);
        let zeros = vec![0i64; s.d];
        let (sent, kept): (Vec<Input>, Vec<Input>) = honest.iter().map(|x| forge_envelopes(&c.public, x, &zeros)).unzip();
        let noise: Vec<Arc<Input>> = sent.into_iter().map(Arc::new).collect();
        let q = c.public.cfg.quorum();
        let nd = noise_digest(&c.public.pp, &noise);
        let nvotes: Vec<Vote> = c.members.iter_mut().map(|x| x.vote_noise(&noise).unwrap()).collect();
        let ncert = Certificate::from_votes(&noise_list_message(&b_t, &nd), nvotes, q).unwrap();
        let values: Vec<CheckValue> = c.members.iter_mut().map(|x| x.check_values(&noise, &ncert).unwrap()).collect();
        let check = find_check_certificate(&c.public.cfg, &values).expect("forged sharings pass the degree test");
        let successor = c.members[0].expected_successor().unwrap();
        let record = release_record(&c.public, successor, b_t, &noise, check, s.policy_sigma_milli, &p.uploads);
        let digest = record.digest();
        let view = c.members[0].view;
        let votes: Vec<Vote> = c.members.iter_mut().map(|x| x.prepare(&record).unwrap()).collect();
        let prep = Certificate::from_votes_in(&digest, view, votes, q).unwrap();
        let inputs = RecordInputs { label: label(0), uploads: p.uploads.clone(), noise: noise.clone() };
        let acks: Vec<Vote> = c.members.iter_mut().map(|x| x.commit_with(&record, &prep, Some(&inputs)).unwrap()).collect();
        let commit = Certificate::from_votes_in(&digest, view, acks, q).unwrap();
        let responses: Vec<OpeningResponse> = c.members.iter_mut().map(|x| x.open(&digest, &commit).unwrap().unwrap()).collect();
        // The server decodes with its own copies of the noise inputs, masked under its forged keys.
        let server_inputs: Vec<&Input> = p.uploads.iter().map(|x| x.as_ref()).chain(kept.iter()).collect();
        let ys: Vec<u64> = record.check.iter().map(|v| v.member).collect();
        let opened = reconstruct_aggregate(&c.public, &digest, &ys, &responses, &server_inputs).unwrap();
        let all: Vec<usize> = (0..s.k).collect();
        assert!(included_noise(&c, &[]).iter().flatten().any(|&v| v != 0), "the honest noise is not zero, m={m}");
        assert_eq!(opened, expected_sum(&ups, &all, &[]), "noise-free sum, m={m}");
    }
}
