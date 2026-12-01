//! The networked release over TCP opens exactly what the in-process release opens.

use pace::lwr::Structure;
use pace::net::{serve, RemoteMember};
use pace::server::{Committee, Status};
use pace::setup::{build, label, Profile, Setup};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::net::TcpListener;
use std::sync::Arc;
use std::thread;

#[test]
fn a_release_over_tcp_opens_the_same_sum_as_in_process() { run(false) }

#[test]
fn digest_admission_opens_the_same_sum_without_vectors_at_the_members() { run(true) }

fn run(digest: bool) {
    let s = Setup { zero_noise: true, ..Setup::small() };
    let profile = Profile::toy(Structure::Ring);
    let seed = 7;
    // Member servers: each derives the same setup from the seed and keeps one member.
    let mut addrs = Vec::new();
    let mut handles = Vec::new();
    for j in 0..s.m {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        addrs.push(l.local_addr().unwrap().to_string());
        let (profile, s) = (profile.clone(), s.clone());
        handles.push(thread::spawn(move || {
            let (mut c, _) = build(&profile, &s, s.k, &mut ChaCha20Rng::seed_from_u64(seed));
            let mut member = c.members.swap_remove(j);
            let (stream, _) = l.accept().unwrap();
            serve(&mut member, stream).unwrap();
        }));
    }
    let (local, clients) = build(&profile, &s, s.k, &mut ChaCha20Rng::seed_from_u64(seed));
    let public = Arc::clone(&local.public);
    let members: Vec<RemoteMember> = addrs.iter().enumerate().map(|(j, a)| {
        let mut x = RemoteMember::connect(a).unwrap();
        if digest { x.digest_admission = Some(j as u64 + 1); }
        x
    }).collect();
    let mut net = Committee { public: Arc::clone(&public), members, online: vec![true; s.m], aborts: vec![0; s.m], abort_history: Default::default() };
    let mut inproc = local;
    let mut rng = ChaCha20Rng::from_seed([9; 32]);
    for round in 0..2u64 {
        let ups: Vec<Vec<i64>> = (0..s.k).map(|i| (0..s.d).map(|j| ((i * 5 + j * 3 + round as usize) % 17) as i64 - 8).collect()).collect();
        let uploads: Vec<Arc<_>> = clients.iter().zip(&ups).map(|(c, u)| Arc::new(c.upload(&public, label(round), round, u, &mut rng))).collect();
        let a = net.release(label(round), uploads.clone());
        let b = inproc.release(label(round), uploads);
        assert_eq!(a.status, Status::Released);
        assert_eq!(b.status, Status::Released);
        // Zero noise and every client sampled (q = 1): both open the exact sum.
        let exact: Vec<i64> = (0..s.d).map(|j| ups.iter().map(|u| u[j]).sum()).collect();
        assert_eq!(a.aggregate.unwrap(), exact);
        assert_eq!(b.aggregate.unwrap(), exact);
    }
    assert!(net.members.iter().all(|m| m.sent > 0 && m.received > 0));
    for m in &mut net.members { m.shutdown(); }
    for h in handles { h.join().unwrap(); }
}
