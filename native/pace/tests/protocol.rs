//! End-to-end and adversarial tests of the PACE committee protocol.

use pace::crypto::{self, Transcript};
use pace::lwr::Structure;
use pace::policy::LedgerRecalibration;
use pace::protocol::*;
use pace::server::{Committee, MemberApi, Status};
use pace::setup::{build, label, Profile, Setup};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::sync::Arc;

fn updates(k: usize, d: usize, round: u64) -> Vec<Vec<i64>> {
    (0..k)
        .map(|i| {
            (0..d)
                .map(|j| ((i * 31 + j * 7 + round as usize * 13) % 41) as i64 - 20)
                .collect()
        })
        .collect()
}

fn expected_sum(ups: &[Vec<i64>], keep: &[usize], extra: &[Vec<i64>]) -> Vec<i64> {
    let d = ups[0].len();
    let wrap = |x: i64| {
        let r = x.rem_euclid(65537);
        if r > 65537 / 2 {
            r - 65537
        } else {
            r
        }
    };
    (0..d)
        .map(|j| {
            wrap(
                keep.iter().map(|&i| ups[i][j]).sum::<i64>()
                    + extra.iter().map(|z| z[j]).sum::<i64>(),
            )
        })
        .collect()
}

fn uploads<M>(
    c: &Committee<M>,
    clients: &[Client],
    ups: &[Vec<i64>],
    round: u64,
    rng: &mut ChaCha20Rng,
) -> Vec<Arc<Input>> {
    clients
        .iter()
        .zip(ups)
        .map(|(cl, u)| Arc::new(cl.upload(&c.public, label(round), round, u, rng)))
        .collect()
}

fn honest_noise<M: AsRef<Member>>(c: &Committee<M>) -> Vec<Vec<i64>> {
    c.members
        .iter()
        .filter_map(|m| m.as_ref().last_noise.clone())
        .collect()
}

#[test]
fn honest_release_opens_exactly_the_noisy_sum_for_both_structures() {
    for structure in [Structure::Ring, Structure::Uniform] {
        let mut rng = ChaCha20Rng::from_seed([20; 32]);
        let s = Setup::small();
        let (mut c, clients) = build(&Profile::toy(structure), &s, s.k, &mut rng);
        let ups = updates(s.k, s.d, 0);
        let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
        assert_eq!(out.status, Status::Released, "{structure:?}");
        let noise = honest_noise(&c);
        assert_eq!(noise.len(), s.m);
        assert!(
            noise.iter().any(|z| z.iter().any(|&x| x != 0)),
            "noise must be present"
        );
        let all: Vec<usize> = (0..s.k).collect();
        assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &noise));
        // Every member charged every buffered client once and agrees on the state.
        let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
        for m in &c.members {
            assert!(clients
                .iter()
                .all(|cl| m.ledgers.get(&cl.id) == Some(&charge)));
            assert_eq!(m.state, c.members[0].state);
        }
    }
}

#[test]
fn consumed_upload_cannot_be_released_again() {
    let mut rng = ChaCha20Rng::from_seed([21; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    assert_eq!(c.release(label(0), batch.clone()).status, Status::Released);
    let again = c.release(label(0), batch);
    assert_eq!(
        again.status,
        Status::AbortedBeforeCommit("no buffer certificate")
    );
}

#[test]
fn clients_retire_at_the_cap_and_are_refused() {
    let mut rng = ChaCha20Rng::from_seed([22; 32]);
    let s = Setup {
        zero_noise: true,
        epsilon_max: 2.2,
        policy_sigma_milli: 3000,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let acc = c.public.cfg.accountant;
    let max_releases = acc.budget() / acc.charge(s.policy_sigma_milli);
    assert!(max_releases >= 1 && max_releases < 10);
    for round in 0..max_releases {
        let ups = updates(s.k, s.d, round);
        assert_eq!(
            c.release(label(round), uploads(&c, &clients, &ups, round, &mut rng))
                .status,
            Status::Released
        );
    }
    assert!(clients
        .iter()
        .all(|cl| c.members.iter().all(|m| m.retired.contains(&cl.id))));
    for m in &c.members {
        for cl in &clients {
            assert!(acc.epsilon(m.ledgers[&cl.id]) <= s.epsilon_max);
        }
    }
    let ups = updates(s.k, s.d, 99);
    let out = c.release(label(99), uploads(&c, &clients, &ups, 99, &mut rng));
    assert_eq!(
        out.status,
        Status::AbortedBeforeCommit("no buffer certificate")
    );
}

#[test]
fn inconsistent_client_sharing_is_dropped_before_any_charge() {
    let mut rng = ChaCha20Rng::from_seed([23; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let mut batch = uploads(&c, &clients, &ups, 0, &mut rng);
    // Clients 2 and 7 send shares that pass each recipient's own checks but do not fit one polynomial.
    for bad in [2usize, 7] {
        batch[bad] = Arc::new(clients[bad].upload_with(
            &c.public,
            label(0),
            0,
            &ups[bad],
            Some(bad % s.m),
            &mut rng,
        ));
    }
    let out = c.release(label(0), batch);
    assert_eq!(out.status, Status::Released);
    let mut dropped = out.dropped_clients.clone();
    dropped.sort();
    assert_eq!(dropped, vec![2, 7]);
    let keep: Vec<usize> = (0..s.k).filter(|i| *i != 2 && *i != 7).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &keep, &[]));
    for m in &c.members {
        assert!(
            !m.ledgers.contains_key(&clients[2].id) && !m.ledgers.contains_key(&clients[7].id),
            "dropped clients are not charged"
        );
        assert!(m.ledgers.contains_key(&clients[0].id));
    }
}

#[test]
fn inconsistent_noise_sharing_is_excluded_with_fresh_noise() {
    let mut rng = ChaCha20Rng::from_seed([24; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    c.members[4].behaviour = Behaviour::InconsistentNoiseSharing;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.dropped_noise_members, vec![5]);
    let noise: Vec<Vec<i64>> = c
        .members
        .iter()
        .filter(|m| m.index != 5)
        .filter_map(|m| m.last_noise.clone())
        .collect();
    let all: Vec<usize> = (0..s.k).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &noise));
}

#[test]
fn a_lying_member_is_left_out_of_the_check_certificate() {
    let mut rng = ChaCha20Rng::from_seed([25; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        zero_noise: true,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    c.members[3].behaviour = Behaviour::LieInCheck;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    assert!(out.record.unwrap().check.iter().all(|v| v.member != 4));
}

#[test]
fn withheld_openings_after_commit_keep_charges_and_a_retry_returns_the_same_aggregate() {
    let mut rng = ChaCha20Rng::from_seed([26; 32]);
    let s = Setup {
        m: 4,
        zero_noise: false,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    // m = 4, r = 3, f_p = 1: opening needs all r + f_p = 4 members, so one withholding member blocks it.
    assert_eq!(c.public.cfg.n_open(), 4);
    c.members[2].behaviour = Behaviour::WithholdOpening;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::AbortedAfterCommit);
    let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
    assert!(
        c.members
            .iter()
            .all(|m| m.ledgers.get(&clients[0].id) == Some(&charge)),
        "charges survive the abort"
    );
    // The member returns; the retry resends cached responses and draws no new noise or charge.
    c.members[2].behaviour = Behaviour::Honest;
    let (record, cert) = (out.record.unwrap(), out.commit_certificate.unwrap());
    let first = c.open(&record, &cert, &out.inputs, Default::default());
    let second = c.open(&record, &cert, &out.inputs, Default::default());
    assert_eq!(first.status, Status::Released);
    assert_eq!(first.aggregate, second.aggregate);
    let all: Vec<usize> = (0..s.k).collect();
    let noise: Vec<Vec<i64>> = c
        .members
        .iter()
        .filter_map(|m| m.last_noise.clone())
        .collect();
    assert_eq!(first.aggregate.unwrap(), expected_sum(&ups, &all, &noise));
    assert!(c
        .members
        .iter()
        .all(|m| m.ledgers.get(&clients[0].id) == Some(&charge)));
}

#[test]
fn a_wrong_opening_share_cannot_change_the_result() {
    let mut rng = ChaCha20Rng::from_seed([27; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        zero_noise: true,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    c.members[9].behaviour = Behaviour::WrongOpeningShare;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    let all: Vec<usize> = (0..s.k).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &[]));
}

#[test]
fn a_copied_envelope_is_rejected_at_admission() {
    let mut rng = ChaCha20Rng::from_seed([28; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let mut batch = uploads(&c, &clients, &ups, 0, &mut rng);
    // Corrupt client 1 reuses honest client 0's masked vector and envelopes under its own identity.
    let mut copy = (*batch[0]).clone();
    copy.meta.role = Role::Client(clients[1].id);
    copy.meta.upload_id = [9; 16];
    let st = copy.statement(&c.public.pp);
    copy.signature = ed25519_dalek::Signer::sign(
        &clients[1].key,
        &Transcript::new("pace-input-signature").bytes(&st).finish(),
    );
    batch[1] = Arc::new(copy);
    let p = BufferProposal {
        predecessor: c.members[0].state,
        label: label(0),
        uploads: batch,
        reduces: None,
    };
    let refusal = c.members[0].admit(&p).unwrap_err();
    assert!(matches!(refusal, Refusal::BadUpload(1, _)), "{refusal:?}");
}

#[test]
fn an_upload_altered_after_signing_is_rejected_at_admission() {
    let mut rng = ChaCha20Rng::from_seed([27; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let state = c.members[0].state;
    // The server changes client 1's masked vector or its digest, which the statement binds, or its
    // signed metadata: every member refuses the buffer.
    let alterations: [fn(&mut Input); 3] = [
        |u| u.masked[0] ^= 1,
        |u| u.masked_digest[0] ^= 1,
        |u| u.meta.model_version += 1,
    ];
    let with_upload = |u: Input| {
        let mut tampered = batch.clone();
        tampered[1] = Arc::new(u);
        BufferProposal {
            predecessor: state,
            label: label(0),
            uploads: tampered,
            reduces: None,
        }
    };
    for alter in alterations {
        let mut u = (*batch[1]).clone();
        alter(&mut u);
        let p = with_upload(u);
        for m in c.members.iter_mut() {
            let refusal = m.admit(&p).unwrap_err();
            assert!(matches!(refusal, Refusal::BadUpload(1, _)), "{refusal:?}");
        }
    }
    // Swapping two envelopes leaves the bound digests intact, so only the two members whose
    // envelope changed can tell; they refuse it. Inconsistent sharings that reach a certified
    // buffer are dropped by the consistency check before any charge (tested below).
    let mut u = (*batch[1]).clone();
    u.envelopes.swap(0, 1);
    let p = with_upload(u);
    for m in c.members.iter_mut() {
        let r = m.admit(&p);
        if m.index <= 2 {
            assert!(matches!(r, Err(Refusal::BadUpload(1, "envelope"))), "{r:?}");
        }
    }
    // The unaltered buffer is still admitted: nothing was charged or consumed.
    let p = BufferProposal {
        predecessor: state,
        label: label(0),
        uploads: batch,
        reduces: None,
    };
    assert!(c.members.iter_mut().all(|m| m.admit(&p).is_ok()));
}

#[test]
fn a_member_may_move_to_another_list_before_prepare_but_never_back() {
    let mut rng = ChaCha20Rng::from_seed([29; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
    let ups = updates(2 * s.k, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let state = c.members[0].state;
    let a = BufferProposal {
        predecessor: state,
        label: label(0),
        uploads: all[..s.k].to_vec(),
        reduces: None,
    };
    let b = BufferProposal {
        predecessor: state,
        label: label(0),
        uploads: all[s.k..].to_vec(),
        reduces: None,
    };
    for (i, m) in c.members.iter_mut().enumerate() {
        // The server shows A to some members first and B to others, then the other one to everybody.
        let (first, second) = if i < 4 { (&a, &b) } else { (&b, &a) };
        m.admit(first).unwrap();
        // Nothing is charged or opened before prepare, so the member follows the server to the other list.
        m.admit(second).unwrap();
        // It does not return to the list it left: its noise vote and check values there stay single-use.
        assert_eq!(m.admit(first).unwrap_err(), Refusal::AlreadyVoted);
        // Asking again for the list it is on returns the same vote.
        m.admit(second).unwrap();
    }
    assert!(
        c.members.iter().all(|m| m.ledgers.is_empty()),
        "nothing is charged by admission"
    );
}

#[test]
fn two_certified_buffers_for_one_state_yield_at_most_one_prepared_record() {
    let mut rng = ChaCha20Rng::from_seed([30; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 2 * s.k, &mut rng);
    let ups = updates(2 * s.k, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let state = c.members[0].state;
    let q = c.public.cfg.quorum();
    // Runs one list through admission, noise and the consistency check, and returns its record.
    let record_for = |c: &mut Committee, batch: Vec<Arc<Input>>| {
        let p = BufferProposal {
            predecessor: state,
            label: label(0),
            uploads: batch,
            reduces: None,
        };
        let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(&p).unwrap()).collect();
        let b_t = c.members[0].buffer_digest_for(&p);
        let cert = Certificate::from_votes(&b_t, votes, q).unwrap();
        let mut noise: Vec<Arc<Input>> = c
            .members
            .iter_mut()
            .map(|m| m.contribute_noise(&cert).unwrap())
            .collect();
        noise.sort_by_key(|x| x.meta.role);
        let ncert = noise_certificate(c, &b_t, &noise);
        let values: Vec<CheckValue> = c
            .members
            .iter_mut()
            .map(|m| m.check_values(&noise, &ncert).unwrap())
            .collect();
        let check = find_check_certificate(&c.public.cfg, &values).unwrap();
        let successor = c.members[0].expected_successor().unwrap();
        release_record(
            &c.public,
            successor,
            b_t,
            &noise,
            check,
            s.policy_sigma_milli,
            &p.uploads,
        )
    };
    // The server certifies list A up to its check certificate, then moves every member to list B.
    let record_a = record_for(&mut c, all[..s.k].to_vec());
    let record_b = record_for(&mut c, all[s.k..].to_vec());
    // No member prepares the record of the list it left, so that record gets no prepare vote at all.
    let prepared_a = c
        .members
        .iter_mut()
        .filter_map(|m| m.prepare(&record_a).ok())
        .count();
    assert_eq!(prepared_a, 0);
    let prepared_b = c
        .members
        .iter_mut()
        .filter_map(|m| m.prepare(&record_b).ok())
        .count();
    assert!(prepared_b >= q);
    // After prepare the state admits no other list, and the first record stays unprepared.
    let other = BufferProposal {
        predecessor: state,
        label: label(0),
        uploads: all[1..s.k + 1].to_vec(),
        reduces: None,
    };
    for m in c.members.iter_mut() {
        assert_eq!(m.admit(&other).unwrap_err(), Refusal::AlreadyVoted);
        assert!(m.prepare(&record_a).is_err());
    }
    assert!(
        c.members.iter().all(|m| m.ledgers.is_empty()),
        "prepare does not charge"
    );
}

#[test]
fn a_list_that_misses_its_certificate_does_not_stall_the_state() {
    let mut rng = ChaCha20Rng::from_seed([31; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k + 1, &mut rng);
    let ups = updates(s.k + 1, s.d, 0);
    let all = uploads(&c, &clients, &ups, 0, &mut rng);
    let state = c.members[0].state;
    let q = c.public.cfg.quorum();
    // One upload reaches three members with an envelope that does not match its signed digest, as
    // when a client seals garbage to them. Those three refuse the list and the other five sign it.
    let mut bad = (*all[1]).clone();
    for j in 0..3 {
        bad.envelopes[j].ciphertext[0] ^= 1;
    }
    let mut batch = all[..s.k].to_vec();
    batch[1] = Arc::new(bad);
    let stuck = BufferProposal {
        predecessor: state,
        label: label(0),
        uploads: batch,
        reduces: None,
    };
    let votes: Vec<Vote> = c
        .members
        .iter_mut()
        .filter_map(|m| m.admit(&stuck).ok())
        .collect();
    assert_eq!(votes.len(), s.m - 3);
    let b_stuck = c.members[3].buffer_digest_for(&stuck);
    assert!(
        Certificate::<BufferCert>::from_votes(&b_stuck, votes, q).is_none(),
        "five votes are below the quorum of six"
    );
    // The server replaces the bad upload by another client's. Every member signs the new list,
    // including the five that signed the first one, and the release completes.
    let mut good = all[..s.k].to_vec();
    good[1] = all[s.k].clone();
    let fresh = BufferProposal {
        predecessor: state,
        label: label(0),
        uploads: good.clone(),
        reduces: None,
    };
    assert!(c.members.iter_mut().all(|m| m.admit(&fresh).is_ok()));
    // The five signers of the first list do not go back to it.
    for m in c.members.iter_mut().skip(3) {
        assert_eq!(m.admit(&stuck).unwrap_err(), Refusal::AlreadyVoted);
    }
    let out = c.release(label(0), good);
    assert_eq!(out.status, Status::Released);
    let keep: Vec<usize> = (0..=s.k).filter(|i| *i != 1).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &keep, &[]));
    for m in &c.members {
        assert!(
            !m.ledgers.contains_key(&clients[1].id),
            "the client of the bad upload is not charged"
        );
        assert!(m.ledgers.contains_key(&clients[s.k].id));
    }
}

#[test]
fn members_refuse_to_open_before_commit_and_to_prepare_a_wrong_record() {
    let mut rng = ChaCha20Rng::from_seed([30; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let fake = Certificate::raw([0; 32], vec![]);
    assert_eq!(
        c.members[0].open(&[0; 32], &fake).unwrap_err(),
        Refusal::NotCommitted
    );
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    // A forged commit certificate does not unlock a response.
    let record = out.record.unwrap();
    assert_eq!(
        c.members[0].open(&record.digest(), &fake).unwrap_err(),
        Refusal::BadCertificate
    );
    let _ = crypto::Transcript::new("unused");
}

#[test]
fn offline_members_within_d_p_do_not_block_a_release() {
    let mut rng = ChaCha20Rng::from_seed([31; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Uniform), &s, s.k, &mut rng);
    c.online[11] = false;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    let all: Vec<usize> = (0..s.k).collect();
    assert_eq!(
        out.aggregate.unwrap(),
        expected_sum(&ups, &all, &honest_noise(&c))
    );
}

#[test]
fn any_two_passing_response_sets_open_the_same_aggregate() {
    let mut rng = ChaCha20Rng::from_seed([32; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    let (record, cert) = (out.record.unwrap(), out.commit_certificate.unwrap());
    let digest = record.digest();
    let responses: Vec<OpeningResponse> = c
        .members
        .iter_mut()
        .map(|m| m.open(&digest, &cert).unwrap().unwrap())
        .collect();
    let inputs: Vec<&Input> = out.inputs.iter().map(|x| x.as_ref()).collect();
    let n_open = c.public.cfg.n_open();
    let ys: Vec<u64> = record.check.iter().map(|v| v.member).collect();
    assert!(ys.len() >= n_open);
    let from_check: Vec<OpeningResponse> = responses
        .iter()
        .filter(|x| ys.contains(&x.member))
        .cloned()
        .collect();
    let k = from_check.len();
    let first =
        reconstruct_aggregate(&c.public, &digest, &ys, &from_check[..n_open], &inputs).unwrap();
    let second =
        reconstruct_aggregate(&c.public, &digest, &ys, &from_check[k - n_open..], &inputs).unwrap();
    assert_eq!(first, second);
    assert_eq!(Some(first), out.aggregate);
    // Fewer than r + f_p responses never open, and responses from outside the certificate do not count.
    assert!(
        reconstruct_aggregate(&c.public, &digest, &ys, &from_check[..n_open - 1], &inputs).is_err()
    );
    assert!(reconstruct_aggregate(&c.public, &digest, &[], &responses, &inputs).is_err());
}

/// Every member votes on the noise list; a quorum of votes certifies it.
fn noise_certificate<M: MemberApi>(
    c: &mut Committee<M>,
    b_t: &[u8; 32],
    noise: &[Arc<Input>],
) -> Certificate<NoiseListCert> {
    let votes: Vec<Vote> = c
        .members
        .iter_mut()
        .filter_map(|m| m.vote_noise(noise).ok())
        .collect();
    let nd = noise_digest(&c.public.pp, noise);
    Certificate::from_votes(&noise_list_message(b_t, &nd), votes, c.public.cfg.quorum()).unwrap()
}

#[test]
fn check_values_are_released_for_at_most_one_noise_set_per_buffer() {
    let mut rng = ChaCha20Rng::from_seed([33; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let p = BufferProposal {
        predecessor: c.members[0].state,
        label: label(0),
        uploads: uploads(&c, &clients, &ups, 0, &mut rng),
        reduces: None,
    };
    let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(&p).unwrap()).collect();
    let b_t = c.members[0].buffer_digest_for(&p);
    let cert = Certificate::from_votes(&b_t, votes, c.public.cfg.quorum()).unwrap();
    let noise: Vec<Arc<Input>> = c
        .members
        .iter_mut()
        .map(|m| m.contribute_noise(&cert).unwrap())
        .collect();
    // A first noise set of 11 inputs, then a different one of 11: the second request is refused,
    // since honest check masks must never enter two different combinations.
    let first: Vec<Arc<Input>> = noise[..11].to_vec();
    let second: Vec<Arc<Input>> = noise[1..].to_vec();
    let ncert = noise_certificate(&mut c, &b_t, &first);
    let v1 = c.members[0].check_values(&first, &ncert).unwrap();
    assert_eq!(
        c.members[0].check_values(&first, &ncert).unwrap().values,
        v1.values,
        "a retry returns the same values"
    );
    assert_eq!(
        c.members[0].vote_noise(&second).unwrap_err(),
        Refusal::AlreadyVoted
    );
    // A certificate for one list does not release values for another.
    assert!(c.members[0].check_values(&second, &ncert).is_err());
}

#[test]
fn prepare_refuses_a_record_with_a_wrong_ledger_successor_or_aggregate() {
    let mut rng = ChaCha20Rng::from_seed([34; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let p = BufferProposal {
        predecessor: c.members[0].state,
        label: label(0),
        uploads: uploads(&c, &clients, &ups, 0, &mut rng),
        reduces: None,
    };
    let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(&p).unwrap()).collect();
    let b_t = c.members[0].buffer_digest_for(&p);
    let cert = Certificate::from_votes(&b_t, votes, c.public.cfg.quorum()).unwrap();
    let mut noise: Vec<Arc<Input>> = c
        .members
        .iter_mut()
        .map(|m| m.contribute_noise(&cert).unwrap())
        .collect();
    noise.sort_by_key(|x| x.meta.role);
    let ncert = noise_certificate(&mut c, &b_t, &noise);
    let values: Vec<CheckValue> = c
        .members
        .iter_mut()
        .map(|m| m.check_values(&noise, &ncert).unwrap())
        .collect();
    let check = find_check_certificate(&c.public.cfg, &values).unwrap();
    let successor = c.members[0].expected_successor().unwrap();
    let good = release_record(
        &c.public,
        successor,
        b_t,
        &noise,
        check,
        s.policy_sigma_milli,
        &p.uploads,
    );
    let mut bad_successor = good.clone();
    bad_successor.successor[0] ^= 1;
    assert_eq!(
        c.members[0].prepare(&bad_successor).unwrap_err(),
        Refusal::Mismatch("successor")
    );
    let mut bad_aggregate = good.clone();
    bad_aggregate.aggregate_digest[0] ^= 1;
    assert_eq!(
        c.members[0].prepare(&bad_aggregate).unwrap_err(),
        Refusal::Mismatch("aggregate")
    );
    assert!(c.members[0].prepare(&good).is_ok());
    // After voting for one record, the member refuses any other record for the same state.
    let mut other = good.clone();
    other.sigma_milli += 1;
    assert!(c.members[0].prepare(&other).is_err());
}

// ---------------------------------------------------------------- committee rotation and eviction

fn successor_parameters<M>(
    c: &Committee<M>,
    m: usize,
    rng: &mut ChaCha20Rng,
) -> (Arc<Public>, Vec<crypto::Identity>) {
    let ids: Vec<crypto::Identity> = (0..m).map(|_| crypto::Identity::generate(rng)).collect();
    let cfg = Config {
        m,
        ..c.public.cfg.clone()
    };
    let next = Public::new(
        cfg,
        ids.iter().map(|i| i.public()).collect(),
        c.public.clients.clone(),
    );
    (Arc::new(next), ids)
}

#[test]
fn recalibration_uses_commits_and_preserves_the_plan_across_retries_and_handoff() {
    let mut rng = ChaCha20Rng::from_seed([79; 32]);
    let s = Setup {
        k: 2,
        alpha: 3,
        sampling_rate: 0.5,
        zero_noise: true,
        improved_conversion: true,
        recalibration: Some(LedgerRecalibration {
            horizon: 20,
            warmup_releases: 2,
            max_sigma_milli: 8000,
        }),
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 10, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let acc = c.public.cfg.accountant;
    let initial_charge = acc.charge(s.policy_sigma_milli);
    assert_eq!(c.members[0].policy_floor(), s.policy_sigma_milli);
    let first = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(first.record.unwrap().sigma_milli, s.policy_sigma_milli);
    assert_eq!(c.members[0].policy_floor(), s.policy_sigma_milli);
    let second = c.commit_only(label(1), uploads(&c, &clients, &ups, 1, &mut rng));
    assert_eq!(second.status, Status::Committed);
    let (record, cert) = (second.record.unwrap(), second.commit_certificate.unwrap());
    assert_eq!(record.sigma_milli, s.policy_sigma_milli);
    let recalibrated = c.members[0].planning();
    assert!(recalibrated.0 < s.policy_sigma_milli);
    for _ in 0..2 {
        assert_eq!(
            c.open(&record, &cert, &second.inputs, Default::default())
                .status,
            Status::Released
        );
        assert!(c
            .members
            .iter()
            .all(|m| m.planning() == recalibrated && m.ledgers[&0] == 2 * initial_charge));
    }

    let third = c.release(label(2), uploads(&c, &clients, &ups, 2, &mut rng));
    assert_eq!(third.status, Status::Released);
    let third_sigma = third.record.unwrap().sigma_milli;
    assert_eq!(third_sigma, recalibrated.0);
    let expected = 2 * initial_charge + acc.charge(third_sigma);
    let next_plan = c.members[0].planning();
    assert!(
        next_plan.0 >= recalibrated.0,
        "floor may only rise after the first recalibration"
    );
    assert!(c
        .members
        .iter()
        .all(|m| m.planning() == next_plan && m.ledgers[&0] == expected));

    let (next_pp, ids) = successor_parameters(&c, s.m, &mut rng);
    let mut next = c.hand_off(next_pp, ids, 1).expect("handoff");
    assert!(next
        .members
        .iter()
        .all(|m| m.planning() == next_plan && m.ledgers[&0] == expected));
    let fourth = next.release(label(3), uploads(&next, &clients, &ups, 3, &mut rng));
    assert_eq!(fourth.status, Status::Released);
    assert_eq!(fourth.record.unwrap().sigma_milli, next_plan.0);
    assert!(next
        .members
        .iter()
        .all(|m| m.ledgers[&0] == expected + acc.charge(next_plan.0)));
}

#[test]
fn recalibration_cannot_admit_a_client_with_no_remaining_budget() {
    let mut rng = ChaCha20Rng::from_seed([80; 32]);
    let s = Setup {
        k: 2,
        zero_noise: true,
        recalibration: Some(LedgerRecalibration {
            horizon: 20,
            warmup_releases: 0,
            max_sigma_milli: 8000,
        }),
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 10, &mut rng);
    let budget = c.public.cfg.accountant.budget();
    for m in &mut c.members {
        m.ledgers.insert(0, budget);
    }
    assert!(!c.members[0].planning().1.contains(&0));
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(
        out.status,
        Status::AbortedBeforeCommit("no buffer certificate")
    );
    assert!(c
        .members
        .iter()
        .all(|m| m.round == 0 && m.ledgers.len() == 1));
}

#[test]
fn an_unaffordable_at_floor_client_raises_the_certified_multiplier() {
    let mut rng = ChaCha20Rng::from_seed([81; 32]);
    let s = Setup {
        k: 2,
        zero_noise: true,
        alpha: 3,
        sampling_rate: 0.5,
        recalibration: Some(LedgerRecalibration {
            horizon: 20,
            warmup_releases: 0,
            max_sigma_milli: 8000,
        }),
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, 10, &mut rng);
    let acc = c.public.cfg.accountant;
    let spent = acc.budget() - acc.charge(3500);
    for m in &mut c.members {
        m.ledgers.insert(0, spent);
    }
    let (floor, eligible) = c.members[0].planning();
    assert!(!eligible.contains(&0));
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    let sigma = out.record.unwrap().sigma_milli;
    assert!(sigma > floor);
    assert_eq!(Some(sigma), acc.min_noise(spent));
    assert!(c
        .members
        .iter()
        .all(|m| m.ledgers[&0] == spent + acc.charge(sigma)));
    assert!(
        c.members[0].policy_floor() < sigma,
        "a one-buffer override is not the next policy floor"
    );
}

#[test]
fn a_handoff_moves_the_ledgers_and_retires_the_old_committee() {
    let mut rng = ChaCha20Rng::from_seed([40; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut old, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    assert_eq!(
        old.release(label(0), uploads(&old, &clients, &ups, 0, &mut rng))
            .status,
        Status::Released
    );
    let charge = old.public.cfg.accountant.charge(s.policy_sigma_milli);
    let (next_pp, ids) = successor_parameters(&old, s.m, &mut rng);
    let mut next = old.hand_off(next_pp, ids, 1).expect("handoff");
    // The successor starts from the certified ledgers and keeps charging them.
    for m in &next.members {
        assert!(clients
            .iter()
            .all(|cl| m.ledgers.get(&cl.id) == Some(&charge)));
    }
    let ups1 = updates(s.k, s.d, 1);
    let out = next.release(label(1), uploads(&next, &clients, &ups1, 1, &mut rng));
    assert_eq!(out.status, Status::Released);
    let all: Vec<usize> = (0..s.k).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups1, &all, &[]));
    for m in &next.members {
        assert!(clients
            .iter()
            .all(|cl| m.ledgers.get(&cl.id) == Some(&(2 * charge))));
    }
    // The retired committee serves nothing further, and uploads protected for it do not open here.
    let late = uploads(&old, &clients, &ups1, 1, &mut rng);
    assert_eq!(
        old.release(label(1), late.clone()).status,
        Status::AbortedBeforeCommit("no buffer certificate")
    );
    assert_eq!(
        next.release(label(2), late).status,
        Status::AbortedBeforeCommit("no buffer certificate")
    );
    let (pp2, ids2) = successor_parameters(&old, s.m, &mut rng);
    assert!(
        old.hand_off(pp2, ids2, 2).is_err(),
        "a retired committee cannot hand off twice"
    );
}

#[test]
fn a_state_is_either_released_or_handed_off_never_both() {
    let mut rng = ChaCha20Rng::from_seed([41; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let (next_pp, _) = successor_parameters(&c, s.m, &mut rng);
    let snap = c.members[0].snapshot();
    let predecessor = c.members[0].state;
    let h = Handoff {
        epoch: 1,
        predecessor,
        snapshot: snap.digest(),
        old_pp: c.public.pp,
        new_pp: next_pp.pp,
    };
    // Every member votes prepare on the handoff in view 0, but the server never completes it.
    let votes: Vec<Vote> = c
        .members
        .iter_mut()
        .map(|m| m.prepare_handoff(&h, &next_pp).unwrap())
        .collect();
    // The vote binds only view 0: an honest server releases the state in a later view.
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    assert!(
        c.members.iter().all(|m| m.state != predecessor),
        "every member left the state"
    );
    // The handoff can still be certified in view 0, but no member commits it: each has
    // committed the release in a later view and left the state.
    let q = c.public.cfg.quorum();
    let prep = Certificate::<HandoffPrepareCert>::from_votes(&h.digest(), votes, q).unwrap();
    assert!(c
        .members
        .iter_mut()
        .all(|m| m.commit_handoff(&h, &prep).is_err()));
    assert!(c.members.iter().all(|m| m.handed_off.is_none()));
    // A forged handoff with a different snapshot is refused.
    let mut forged = h.clone();
    forged.snapshot = Transcript::new("forged").finish();
    assert!(c
        .members
        .iter_mut()
        .all(|m| m.prepare_handoff(&forged, &next_pp).is_err()));
}

#[test]
fn a_withholding_member_is_evicted_after_k_aborts_and_the_drain_is_bounded() {
    let mut rng = ChaCha20Rng::from_seed([42; 32]);
    let s = Setup {
        m: 4,
        zero_noise: true,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    assert_eq!(
        c.public.cfg.n_open(),
        s.m,
        "m = 4, f_p = 1: every member must respond"
    );
    c.members[2].behaviour = Behaviour::WithholdOpening;
    let k = 2;
    let mut round = 0;
    while c.evictable(k).is_empty() {
        let ups = updates(s.k, s.d, round);
        assert_eq!(
            c.release(label(round), uploads(&c, &clients, &ups, round, &mut rng))
                .status,
            Status::AbortedAfterCommit
        );
        round += 1;
    }
    assert_eq!(c.evictable(k), vec![3]);
    assert_eq!(round, k as u64);
    // Rotate to a roster without the withholding member; releases then succeed.
    let (next_pp, ids) = successor_parameters(&c, s.m, &mut rng);
    let mut next = c.hand_off(next_pp, ids, 1).expect("handoff");
    let ups = updates(s.k, s.d, round);
    assert_eq!(
        next.release(
            label(round),
            uploads(&next, &clients, &ups, round, &mut rng)
        )
        .status,
        Status::Released
    );
    // Each client lost exactly k charges to forced aborts, and paid one for the release.
    let charge = next.public.cfg.accountant.charge(s.policy_sigma_milli);
    for m in &next.members {
        assert!(clients
            .iter()
            .all(|cl| m.ledgers.get(&cl.id) == Some(&((k as u64 + 1) * charge))));
    }
}

#[test]
fn abort_counts_survive_rotation_and_readmission() {
    let mut rng = ChaCha20Rng::from_seed([44; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, _) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    // Member j has j attributed post-commit aborts.
    c.aborts = (0..s.m as u32).collect();
    // The next roster keeps the first m-1 members and replaces the last with a new key.
    let mut roster: Vec<crypto::PublicIdentity> = c.public.roster[..s.m - 1].to_vec();
    roster.push(crypto::Identity::generate(&mut rng).public());
    let next = Arc::new(Public::new(
        c.public.cfg.clone(),
        roster,
        c.public.clients.clone(),
    ));
    let (aborts, history) = c.carried_aborts(&next);
    let mut expected: Vec<u32> = (0..s.m as u32 - 1).collect();
    expected.push(0);
    assert_eq!(
        aborts, expected,
        "members that stay keep their counts, a new key starts at zero"
    );
    // A later roster readmits the replaced member under its old key: its count comes back.
    let c2: Committee = Committee {
        public: next,
        members: Vec::new(),
        online: Vec::new(),
        aborts,
        abort_history: history,
    };
    let third = Public::new(
        c.public.cfg.clone(),
        c.public.roster.to_vec(),
        c.public.clients.clone(),
    );
    let (again, _) = c2.carried_aborts(&third);
    assert_eq!(again, (0..s.m as u32).collect::<Vec<_>>());
}

#[test]
fn at_m8_one_withholding_member_no_longer_blocks_the_opening() {
    let mut rng = ChaCha20Rng::from_seed([43; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    assert_eq!(
        c.public.cfg.n_open(),
        7,
        "m = 8: r + f_p = 7 of the 8 certificate members suffice"
    );
    c.members[5].behaviour = Behaviour::WithholdOpening;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    let all: Vec<usize> = (0..s.k).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &all, &[]));
    assert_eq!(
        c.aborts.iter().sum::<u32>(),
        0,
        "a release that opens attributes no abort"
    );
}

#[test]
fn a_client_cannot_steer_the_certificate_so_a_withholding_member_blocks_the_opening() {
    // The reviewer's attack at m = 8, f_p = 1: a client shares consistently on every member but
    // one honest member, so the largest check certificate leaves that member out; the corrupt
    // certificate member then withholds. Without the rule, only 6 < r + f_p = 7 eligible
    // responses would remain after commit. With it, the per-input fallback drops the client first.
    let mut rng = ChaCha20Rng::from_seed([44; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    c.members[0].behaviour = Behaviour::WithholdOpening;
    let ups = updates(s.k, s.d, 0);
    let mut batch = uploads(&c, &clients, &ups, 0, &mut rng);
    batch[3] = Arc::new(clients[3].upload_with_one_bad_share(
        &c.public,
        label(0),
        0,
        &ups[3],
        6,
        &mut rng,
    ));
    let out = c.release(label(0), batch);
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.dropped_clients, vec![3]);
    let keep: Vec<usize> = (0..s.k).filter(|&i| i != 3).collect();
    assert_eq!(out.aggregate.unwrap(), expected_sum(&ups, &keep, &[]));
}

/// Admits a buffer at m = 12 and collects every member's noise input, sorted by sender.
fn admitted_with_noise(
    seed: u8,
) -> (
    Committee,
    Vec<Client>,
    Vec<Vec<i64>>,
    [u8; 32],
    Vec<Arc<Input>>,
) {
    let mut rng = ChaCha20Rng::from_seed([seed; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let p = BufferProposal {
        predecessor: c.members[0].state,
        label: label(0),
        uploads: uploads(&c, &clients, &ups, 0, &mut rng),
        reduces: None,
    };
    let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(&p).unwrap()).collect();
    let b_t = c.members[0].buffer_digest_for(&p);
    let cert = Certificate::from_votes(&b_t, votes, c.public.cfg.quorum()).unwrap();
    let mut noise: Vec<Arc<Input>> = c
        .members
        .iter_mut()
        .map(|m| m.contribute_noise(&cert).unwrap())
        .collect();
    noise.sort_by_key(|x| x.meta.role);
    (c, clients, ups, b_t, noise)
}

#[test]
fn an_empty_or_undersized_noise_list_gets_no_vote_and_no_check_value() {
    // With fewer than m - d_p noise inputs a check value could carry no honest mask, so it would
    // reveal a linear function of the inputs' shares. Both the vote and the release refuse it.
    let (mut c, _, _, b_t, noise) = admitted_with_noise(50);
    let full = noise_certificate(&mut c, &b_t, &noise);
    for short in [&noise[..0], &noise[..10]] {
        assert_eq!(
            c.members[1].vote_noise(short).unwrap_err(),
            Refusal::BadNoise("too few noise inputs")
        );
        assert_eq!(
            c.members[1].check_values(short, &full).unwrap_err(),
            Refusal::BadNoise("too few noise inputs")
        );
    }
}

/// Runs the masked check for the full noise list and every member's fallback dealing.
fn checked_with_deals<M: MemberApi>(
    c: &mut Committee<M>,
    b_t: &[u8; 32],
    noise: &[Arc<Input>],
) -> ([u8; 32], Vec<MaskDeal>) {
    let ncert = noise_certificate(c, b_t, noise);
    for m in c.members.iter_mut() {
        m.check_values(noise, &ncert).unwrap();
    }
    let nd = noise_digest(&c.public.pp, noise);
    let inputs = c.public.cfg.k + noise.len();
    let deals: Vec<MaskDeal> = c
        .members
        .iter_mut()
        .map(|m| m.deal_fallback_masks(&nd, inputs).unwrap())
        .collect();
    (nd, deals)
}

fn dealer_certificate<M: MemberApi>(
    c: &mut Committee<M>,
    b_t: &[u8; 32],
    nd: &[u8; 32],
    deals: &[MaskDeal],
) -> Certificate<DealerSetCert> {
    let votes: Vec<Vote> = c
        .members
        .iter_mut()
        .filter_map(|m| m.vote_dealers(nd, deals).ok())
        .collect();
    let set = dealer_set_digest(b_t, nd, deals);
    Certificate::from_votes(&set, votes, c.public.cfg.quorum()).unwrap()
}

#[test]
fn fallback_values_need_a_certified_dealer_set_of_m_minus_d_p_dealings_and_are_released_once() {
    let (mut c, _, _, b_t, noise) = admitted_with_noise(51);
    let (nd, deals) = checked_with_deals(&mut c, &b_t, &noise);
    let inputs = c.public.cfg.k + noise.len();
    assert_eq!(
        c.members[0]
            .deal_fallback_masks(&nd, inputs)
            .unwrap()
            .signature,
        deals[0].signature,
        "one dealing per list"
    );
    // No dealing, fewer than m - d_p = 11 dealers, a relabelled dealing or another list: no vote.
    assert_eq!(
        c.members[2].vote_dealers(&nd, &[]).unwrap_err(),
        Refusal::Mismatch("too few dealers")
    );
    assert_eq!(
        c.members[2].vote_dealers(&nd, &deals[..10]).unwrap_err(),
        Refusal::Mismatch("too few dealers")
    );
    let mut forged = deals[..11].to_vec();
    forged[0].dealer = 12;
    assert!(c.members[2].vote_dealers(&nd, &forged).is_err());
    let other = Transcript::new("other").finish();
    assert_eq!(
        c.members[2].vote_dealers(&other, &deals).unwrap_err(),
        Refusal::Mismatch("noise list")
    );
    // The server shows half the committee one dealer set and half another: neither reaches a
    // quorum, so no honest member releases values (this is what stops the server framing inputs).
    let (a, b) = (deals[..11].to_vec(), deals[1..].to_vec());
    let va: Vec<Vote> = c.members[..6]
        .iter_mut()
        .map(|m| m.vote_dealers(&nd, &a).unwrap())
        .collect();
    let vb: Vec<Vote> = c.members[6..]
        .iter_mut()
        .map(|m| m.vote_dealers(&nd, &b).unwrap())
        .collect();
    assert!(va.len() < c.public.cfg.quorum() && vb.len() < c.public.cfg.quorum());
    assert_eq!(
        c.members[0].vote_dealers(&nd, &b).unwrap_err(),
        Refusal::AlreadyVoted,
        "one dealer set per list"
    );
    let partial = Certificate::raw(
        VoteKind::Dealers.message(&dealer_set_digest(&b_t, &nd, &a)),
        va,
    );
    assert_eq!(
        c.members[2]
            .per_input_values(&nd, &a, &partial)
            .unwrap_err(),
        Refusal::BadCertificate
    );
}

#[test]
fn a_certified_dealer_set_releases_values_once_and_a_retry_returns_them() {
    let (mut c, _, _, b_t, noise) = admitted_with_noise(55);
    let (nd, deals) = checked_with_deals(&mut c, &b_t, &noise);
    let cert = dealer_certificate(&mut c, &b_t, &nd, &deals[..11]);
    let v = c.members[2]
        .per_input_values(&nd, &deals[..11], &cert)
        .unwrap();
    assert_eq!(
        c.members[2]
            .per_input_values(&nd, &deals[..11], &cert)
            .unwrap()
            .values,
        v.values
    );
    // The certificate covers one set only.
    assert_eq!(
        c.members[2]
            .per_input_values(&nd, &deals, &cert)
            .unwrap_err(),
        Refusal::BadCertificate
    );
    // Honest values for a consistent buffer fit, so the server cannot build misfit evidence.
    let per: Vec<PerInputValues> = c
        .members
        .iter_mut()
        .map(|m| m.per_input_values(&nd, &deals[..11], &cert).unwrap())
        .collect();
    assert!(find_misfits(&c.public.cfg, &per).is_empty());
}

#[test]
fn no_other_buffer_is_admitted_after_prepare() {
    let mut rng = ChaCha20Rng::from_seed([56; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let batch = uploads(&c, &clients, &ups, 0, &mut rng);
    let p = BufferProposal {
        predecessor: c.members[0].state,
        label: label(0),
        uploads: batch.clone(),
        reduces: None,
    };
    let votes: Vec<Vote> = c.members.iter_mut().map(|m| m.admit(&p).unwrap()).collect();
    let b_t = c.members[0].buffer_digest_for(&p);
    let cert = Certificate::from_votes(&b_t, votes, c.public.cfg.quorum()).unwrap();
    let mut noise: Vec<Arc<Input>> = c
        .members
        .iter_mut()
        .map(|m| m.contribute_noise(&cert).unwrap())
        .collect();
    noise.sort_by_key(|x| x.meta.role);
    let ncert = noise_certificate(&mut c, &b_t, &noise);
    let values: Vec<CheckValue> = c
        .members
        .iter_mut()
        .map(|m| m.check_values(&noise, &ncert).unwrap())
        .collect();
    let check = find_check_certificate(&c.public.cfg, &values).unwrap();
    let successor = c.members[0].expected_successor().unwrap();
    let record = release_record(
        &c.public,
        successor,
        b_t,
        &noise,
        check,
        s.policy_sigma_milli,
        &p.uploads,
    );
    c.members[0].prepare(&record).unwrap();
    // A reduced buffer for the same state, even with evidence, is refused once prepare is signed.
    let reduced = BufferProposal {
        predecessor: p.predecessor,
        label: label(0),
        uploads: batch[1..].to_vec(),
        reduces: Some((b_t, vec![])),
    };
    assert_eq!(
        c.members[0].admit(&reduced).unwrap_err(),
        Refusal::AlreadyVoted
    );
    // Commit checks the record against what was prepared instead of trusting it: a forged prepare
    // certificate (or buffer certificate message) is rejected.
    let mut wrong = record.clone();
    wrong.successor[0] ^= 1;
    let fake_prep = Certificate::raw(cert.message, cert.votes);
    assert!(c.members[0].commit(&wrong, &fake_prep).is_err());
}

#[test]
fn old_noise_inputs_cannot_be_reused_after_an_exclusion() {
    // Member 5 shares its noise inconsistently, so the fallback produces real evidence against it.
    let mut rng = ChaCha20Rng::from_seed([58; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        zero_noise: true,
        ..Setup::small()
    };
    let (c2, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c2 = c2.into_faulty();
    c2.members[4].behaviour = Behaviour::InconsistentNoiseSharing;
    let ups = updates(s.k, s.d, 0);
    let p = BufferProposal {
        predecessor: c2.members[0].state,
        label: label(0),
        uploads: uploads(&c2, &clients, &ups, 0, &mut rng),
        reduces: None,
    };
    let votes: Vec<Vote> = c2
        .members
        .iter_mut()
        .map(|m| m.admit(&p).unwrap())
        .collect();
    let b2 = c2.members[0].buffer_digest_for(&p);
    let bc = Certificate::from_votes(&b2, votes, c2.public.cfg.quorum()).unwrap();
    let mut n1: Vec<Arc<Input>> = c2
        .members
        .iter_mut()
        .map(|m| m.contribute_noise(&bc).unwrap())
        .collect();
    n1.sort_by_key(|x| x.meta.role);
    let (nd1, deals1) = checked_with_deals(&mut c2, &b2, &n1);
    let dc = dealer_certificate(&mut c2, &b2, &nd1, &deals1);
    let per: Vec<PerInputValues> = c2
        .members
        .iter_mut()
        .map(|m| m.per_input_values(&nd1, &deals1, &dc).unwrap())
        .collect();
    let ev = find_misfits(&c2.public.cfg, &per);
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].input, s.k + 4, "member 5's noise input is the misfit");
    for m in c2.members.iter_mut() {
        m.exclude_noise(&ev).unwrap();
    }
    // The old list minus member 5: honest masks in it already entered a released check.
    let reused: Vec<Arc<Input>> = n1
        .iter()
        .filter(|x| x.meta.role != Role::Noise(5))
        .cloned()
        .collect();
    assert_eq!(
        c2.members[0].vote_noise(&reused).unwrap_err(),
        Refusal::BadNoise("reused after exclusion")
    );
    // Fresh noise from the remaining members is accepted.
    let mut fresh: Vec<Arc<Input>> = c2
        .members
        .iter_mut()
        .filter(|m| m.index != 5)
        .map(|m| m.contribute_noise(&bc).unwrap())
        .collect();
    fresh.sort_by_key(|x| x.meta.role);
    assert!(c2.members[0].vote_noise(&fresh).is_ok());
}

#[test]
fn a_dealer_that_shares_only_its_check_masks_inconsistently_is_excluded() {
    let mut rng = ChaCha20Rng::from_seed([59; 32]);
    let s = Setup {
        m: 12,
        f_p: 1,
        d_p: 1,
        ..Setup::small()
    };
    let (c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let mut c = c.into_faulty();
    c.members[4].behaviour = Behaviour::InconsistentCheckMasks;
    let ups = updates(s.k, s.d, 0);
    let out = c.release(label(0), uploads(&c, &clients, &ups, 0, &mut rng));
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.dropped_noise_members, vec![5]);
}

#[test]
fn members_prepare_at_most_t_c_records() {
    let mut rng = ChaCha20Rng::from_seed([60; 32]);
    let s = Setup {
        zero_noise: true,
        max_records: 1,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    assert_eq!(
        c.release(
            label(0),
            uploads(&c, &clients, &updates(s.k, s.d, 0), 0, &mut rng)
        )
        .status,
        Status::Released
    );
    let second = c.release(
        label(1),
        uploads(&c, &clients, &updates(s.k, s.d, 1), 1, &mut rng),
    );
    assert_eq!(
        second.status,
        Status::AbortedBeforeCommit("no prepare certificate")
    );
}

#[test]
fn uploads_that_survive_a_reduction_are_released_and_consumed_once() {
    let mut rng = ChaCha20Rng::from_seed([52; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ups = updates(s.k, s.d, 0);
    let mut batch = uploads(&c, &clients, &ups, 0, &mut rng);
    batch[3] = Arc::new(clients[3].upload_with_one_bad_share(
        &c.public,
        label(0),
        0,
        &ups[3],
        6,
        &mut rng,
    ));
    let out = c.release(label(0), batch.clone());
    assert_eq!(out.status, Status::Released);
    assert_eq!(out.dropped_clients, vec![3]);
    assert!(out.metrics.attempts >= 2, "the buffer was reduced");
    let keep: Vec<usize> = (0..s.k).filter(|&i| i != 3).collect();
    // The surviving uploads are the original ones, unchanged, and each is charged exactly once.
    for i in &keep {
        assert!(out.inputs.iter().any(|x| Arc::ptr_eq(x, &batch[*i])));
    }
    let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
    for m in &c.members {
        assert!(keep
            .iter()
            .all(|&i| m.ledgers.get(&clients[i].id) == Some(&charge)));
        assert!(!m.ledgers.contains_key(&clients[3].id));
    }
    let again: Vec<Arc<Input>> = keep.iter().map(|&i| Arc::clone(&batch[i])).collect();
    assert_eq!(
        c.release(label(0), again).status,
        Status::AbortedBeforeCommit("no buffer certificate")
    );
}

#[test]
fn a_record_that_never_opens_keeps_its_charges_and_does_not_block_the_next() {
    let mut rng = ChaCha20Rng::from_seed([53; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let first = c.commit_only(
        label(0),
        uploads(&c, &clients, &updates(s.k, s.d, 0), 0, &mut rng),
    );
    assert_eq!(first.status, Status::Committed);
    let ups = updates(s.k, s.d, 1);
    let second = c.release(label(1), uploads(&c, &clients, &ups, 1, &mut rng));
    assert_eq!(second.status, Status::Released);
    let all: Vec<usize> = (0..s.k).collect();
    assert_eq!(second.aggregate.unwrap(), expected_sum(&ups, &all, &[]));
    let charge = c.public.cfg.accountant.charge(s.policy_sigma_milli);
    for m in &c.members {
        assert!(clients
            .iter()
            .all(|cl| m.ledgers.get(&cl.id) == Some(&(2 * charge))));
    }
}

#[test]
fn two_records_open_correctly_in_reverse_commit_order() {
    let mut rng = ChaCha20Rng::from_seed([54; 32]);
    let s = Setup {
        zero_noise: true,
        ..Setup::small()
    };
    let (mut c, clients) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let (u0, u1) = (updates(s.k, s.d, 0), updates(s.k, s.d, 1));
    let a = c.commit_only(label(0), uploads(&c, &clients, &u0, 0, &mut rng));
    let b = c.commit_only(label(1), uploads(&c, &clients, &u1, 1, &mut rng));
    assert_eq!(a.status, Status::Committed);
    assert_eq!(b.status, Status::Committed);
    let all: Vec<usize> = (0..s.k).collect();
    let open = |c: &mut Committee, o: &pace::server::Outcome| {
        c.open(
            o.record.as_ref().unwrap(),
            o.commit_certificate.as_ref().unwrap(),
            &o.inputs,
            Default::default(),
        )
    };
    let ob = open(&mut c, &b);
    let oa = open(&mut c, &a);
    assert_eq!(ob.aggregate.unwrap(), expected_sum(&u1, &all, &[]));
    assert_eq!(oa.aggregate.unwrap(), expected_sum(&u0, &all, &[]));
    // A retry of the first record returns the same aggregate.
    assert_eq!(
        open(&mut c, &a).aggregate.unwrap(),
        expected_sum(&u0, &all, &[])
    );
}

#[test]
fn a_handoff_cannot_change_the_security_configuration() {
    // A rotation may change the roster, not the noise, the check, the accountant or T_c.
    let mut rng = ChaCha20Rng::from_seed([61; 32]);
    let s = Setup {
        zero_noise: false,
        max_records: 1,
        ..Setup::small()
    };
    let (mut c, _) = build(&Profile::toy(Structure::Ring), &s, s.k, &mut rng);
    let ids: Vec<crypto::Identity> = (0..s.m)
        .map(|_| crypto::Identity::generate(&mut rng))
        .collect();
    let snap = c.members[0].snapshot();
    for bad in [
        Config {
            zero_noise_for_tests: true,
            ..c.public.cfg.clone()
        },
        Config {
            max_records: 1_000_000,
            ..c.public.cfg.clone()
        },
        Config {
            kappa: 1,
            ..c.public.cfg.clone()
        },
        Config {
            sensitivity: 0,
            ..c.public.cfg.clone()
        },
    ] {
        let next = Public::new(
            bad,
            ids.iter().map(|i| i.public()).collect(),
            c.public.clients.clone(),
        );
        let h = Handoff {
            epoch: 1,
            predecessor: c.members[0].state,
            snapshot: snap.digest(),
            old_pp: c.public.pp,
            new_pp: next.pp,
        };
        assert_eq!(
            c.members[0].prepare_handoff(&h, &next).unwrap_err(),
            Refusal::Mismatch("parameters")
        );
    }
    // The roster alone may change.
    let next = Public::new(
        c.public.cfg.clone(),
        ids.iter().map(|i| i.public()).collect(),
        c.public.clients.clone(),
    );
    let h = Handoff {
        epoch: 1,
        predecessor: c.members[0].state,
        snapshot: snap.digest(),
        old_pp: c.public.pp,
        new_pp: next.pp,
    };
    assert!(c.members[0].prepare_handoff(&h, &next).is_ok());
}
