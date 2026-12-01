//! Networked release: spawns m member processes, optionally behind link emulators, and drives
//! K-upload releases over TCP. Reports wall-clock time per phase and bytes per member.
//!
//!   netbench --m 8 --d 45054 --k 200 --delay-ms 25 --mbit 100 --reps 3
use pace::net::RemoteMember;
use pace::server::{Committee, Status};
use pace::setup::{build, label};
use rand_chacha::ChaCha20Rng;
use rand_core::{OsRng, RngCore, SeedableRng};
use rayon::prelude::*;
use serde_json::json;
use std::process::{Child, Command};
use std::sync::Arc;
use std::time::Instant;
include!("shared/args.rs");

fn main() {
    let (profile, setup, seed) = net_setup();
    let (m, k, d) = (setup.m, setup.k, setup.d);
    let reps: usize = arg("--reps", "3").parse().unwrap();
    let delay: f64 = arg("--delay-ms", "0").parse().unwrap();
    let mbit: f64 = arg("--mbit", "0").parse().unwrap();
    let base: u16 = arg("--base-port", "7100").parse().unwrap();
    rayon::ThreadPoolBuilder::new().num_threads((2 * m).max(16)).build_global().unwrap();
    let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let pass: Vec<String> = ["--profile", "--m-app", "--m", "--f-p", "--d-p", "--k", "--d", "--seed", "--zero-noise"].iter()
        .flat_map(|f| [f.to_string(), arg(f, match *f { "--profile" => "pace128-ring", "--m-app" => "16777216", "--m" => "8",
            "--f-p" => "1", "--k" => "200", "--d" => "45054", "--seed" => "1", _ => "0" })]).collect();
    let shaped = delay > 0.0 || mbit > 0.0;
    let mut children: Vec<Child> = Vec::new();
    for j in 1..=m {
        let member_addr = format!("127.0.0.1:{}", base + j as u16);
        children.push(Command::new(dir.join("pace-member")).args(&pass)
            .args(["--index", &j.to_string(), "--listen", &member_addr]).spawn().expect("spawn member"));
        if shaped {
            children.push(Command::new(dir.join("pace-link"))
                .args(["--listen", &format!("127.0.0.1:{}", base + 1000 + j as u16), "--target", &member_addr,
                       "--delay-ms", &delay.to_string(), "--mbit", &(if mbit > 0.0 { mbit } else { 1e6 }).to_string()])
                .spawn().expect("spawn link"));
        }
    }
    // The server derives the same public setup (and the clients' keys, to produce uploads).
    let (local, clients) = build(&profile, &setup, k, &mut ChaCha20Rng::seed_from_u64(seed));
    let public = Arc::clone(&local.public);
    let digest = arg("--digest-admission", "0") == "1";
    let members: Vec<RemoteMember> = (1..=m).map(|j| {
        let port = if shaped { base + 1000 + j as u16 } else { base + j as u16 };
        let mut x = RemoteMember::connect(&format!("127.0.0.1:{port}")).expect("connect");
        if digest { x.digest_admission = Some(j as u64); }
        x
    }).collect();
    // --offline N: the last N members stay silent (they run but are never asked), as d_p allows.
    let offline: usize = arg("--offline", "0").parse().unwrap();
    assert!(offline <= setup.d_p, "--offline must not exceed --d-p");
    let mut online = vec![true; m];
    for o in online.iter_mut().skip(m - offline) { *o = false; }
    let mut c = Committee { public: Arc::clone(&public), members, online, aborts: vec![0; m], abort_history: Default::default() };
    for (x, on) in c.members.iter_mut().zip(&c.online) { if *on { let _ = pace::server::MemberApi::state(x); } } // learn the genesis state once
    for rep in 0..reps {
        let mut rng = OsRng;
        let ups: Vec<Vec<i64>> = (0..k).map(|_| (0..d).map(|_| (rng.next_u32() % 2001) as i64 - 1000).collect()).collect();
        let lab = label(rep as u64);
        let uploads: Vec<Arc<_>> = clients.par_iter().zip(&ups).map(|(cl, u)| Arc::new(cl.upload(&public, lab, rep as u64, u, &mut OsRng))).collect();
        let (s0, r0): (u64, u64) = (c.members.iter().map(|x| x.sent).sum(), c.members.iter().map(|x| x.received).sum());
        let t = Instant::now();
        let out = c.release(lab, uploads);
        let wall = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(out.status, Status::Released, "networked release failed");
        let sent = c.members.iter().map(|x| x.sent).sum::<u64>() - s0;
        let received = c.members.iter().map(|x| x.received).sum::<u64>() - r0;
        let mt = &out.metrics;
        println!("{}", json!({
            "profile": profile.name, "digest_admission": digest, "m": m, "f_p": setup.f_p, "d_p": setup.d_p, "offline": offline, "k": k, "d": d, "rep": rep, "delay_ms": delay, "mbit": mbit,
            "log2_p": (public.cfg.lwr.p as f64).log2(),
            "wall_ms": wall,
            "phase_ms": { "admission": mt.admission_ms, "noise": mt.noise_ms, "check": mt.check_ms,
                          "prepare_commit": mt.prepare_commit_ms, "open": mt.open_ms, "reconstruct": mt.reconstruct_ms },
            "to_each_member_mib": sent as f64 / m as f64 / (1 << 20) as f64,
            "from_each_member_mib": received as f64 / m as f64 / (1 << 20) as f64,
            "attempts": mt.attempts,
        }));
    }
    for x in &mut c.members { x.shutdown(); }
    drop(c); // close the server's sockets so the link emulators see end of stream
    for mut ch in children { let _ = ch.wait(); }
}
