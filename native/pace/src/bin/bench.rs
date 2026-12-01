//! Cost of one PACE release at secure-size parameters.
//!
//!   cargo run --release --bin bench -- --profile pace128-ring --m 8,16,32 --d 1024,10766,45054 --k 200 --reps 3
//!
//! Members run one after another on one thread, so each member-side phase time divided by
//! m is the per-member compute time a deployment with one machine per member would see
//! (network latency excluded). Client time is timed per upload on a sample of clients.
//! Output: one JSON object per configuration and repetition on stdout.

use pace::server::Status;
use pace::setup::{build, label, Profile, Setup};
use rand_core::{OsRng, RngCore};
use rayon::prelude::*;
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).map(|i| a[i + 1].clone()).unwrap_or(default.into())
}
fn list(name: &str, default: &str) -> Vec<usize> { arg(name, default).split(',').map(|v| v.parse().unwrap()).collect() }

fn main() {
    let profile = match arg("--profile", "pace128-ring").as_str() {
        "pace128-ring" => Profile::pace128_ring(),
        "pace128-ring-large" => Profile::pace128_ring_large(),
        "opa-uniform" => Profile::opa_uniform(),
        other => panic!("unknown profile {other}"),
    }.with_app_modulus(arg("--m-app", "65537").parse().unwrap());
    let k: usize = arg("--k", "200").parse().unwrap();
    let reps: usize = arg("--reps", "3").parse().unwrap();
    let timed_clients: usize = arg("--timed-clients", "20").parse().unwrap();
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for &m in &list("--m", "8,16,32") {
        for &d in &list("--d", "1024,10766,45054") {
            let setup = Setup { m, f_p: 1, d_p: 0, k, d, kappa: 3, sampling_rate: 0.5, epsilon_max: 10.0, alpha: 8, delta: 1e-5,
                                improved_conversion: false, policy_sigma_milli: 2045, recalibration: None,
                                sensitivity: 1000, zero_noise: false, max_records: 100 };
            let mut rng = OsRng;
            let (mut c, clients) = build(&profile, &setup, k, &mut rng);
            for rep in 0..reps {
                let ups: Vec<Vec<i64>> = (0..k).map(|_| (0..d).map(|_| (rng.next_u32() % 2001) as i64 - 1000).collect()).collect();
                let public = Arc::clone(&c.public);
                let lab = label(rep as u64);
                // Time a sample of uploads one at a time, then build the rest in parallel.
                let mut client_ms: Vec<f64> = clients[..timed_clients.min(k)].iter().zip(&ups).map(|(cl, u)| {
                    let t = Instant::now();
                    let x = cl.upload(&public, lab, rep as u64, u, &mut OsRng);
                    std::hint::black_box(x);
                    t.elapsed().as_secs_f64() * 1e3
                }).collect();
                let uploads: Vec<Arc<_>> = clients.par_iter().zip(&ups).map(|(cl, u)| Arc::new(cl.upload(&public, lab, rep as u64, u, &mut OsRng))).collect();
                client_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let t = Instant::now();
                let out = one.install(|| c.release(lab, uploads));
                let wall = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(out.status, Status::Released, "release failed");
                let mt = &out.metrics;
                let per_member = (mt.admission_ms + mt.noise_ms + mt.check_ms + mt.prepare_commit_ms + mt.open_ms) / m as f64;
                println!("{}", json!({
                    "profile": profile.name, "structure": format!("{:?}", profile.structure), "n": profile.n,
                    "log2_p": (c.public.cfg.lwr.p as f64).log2(), "m_app": profile.m_app.to_string(), "m": m, "r": c.public.cfg.threshold(), "n_open": c.public.cfg.n_open(),
                    "k": k, "d": d, "rep": rep,
                    "client_ms_median": client_ms[client_ms.len() / 2], "client_ms_p95": client_ms[(client_ms.len() * 95 / 100).min(client_ms.len() - 1)],
                    "upload_kib": mt.upload_bytes as f64 / 1024.0,
                    "masked_kib": (d * c.public.cfg.masked_bytes()) as f64 / 1024.0,
                    "per_member_ms": {
                        "admission": mt.admission_ms / m as f64, "noise": mt.noise_ms / m as f64, "check": mt.check_ms / m as f64,
                        "prepare_commit": mt.prepare_commit_ms / m as f64, "open": mt.open_ms / m as f64, "total": per_member },
                    "server_reconstruct_ms": mt.reconstruct_ms,
                    "post_upload_estimate_ms": per_member + mt.reconstruct_ms,
                    "sequential_wall_ms": wall,
                    "noise_input_kib": mt.noise_input_bytes as f64 / 1024.0,
                    "check_value_bytes": mt.check_value_bytes, "response_kib": mt.response_bytes as f64 / 1024.0,
                }));
            }
        }
    }
}
