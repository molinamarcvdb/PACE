//! PyO3 interface: a whole PACE committee that a Python training loop drives one release at a time.
//!
//! Python passes each buffered client's value v = z x (the coin z already applied, as int64
//! little-endian bytes) and gets back the opened noisy sum. Everything in between runs here:
//! client protection, admission, noise, the consistency check, commit and opening.

use crate::protocol::Client;
use crate::server::{Committee as Core, Status};
use crate::setup::{build, label, Profile, Setup};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand_core::OsRng;
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::sync::Arc;

#[pyclass(name = "Committee", module = "pace_native")]
struct Committee {
    core: Core,
    clients: Vec<Client>,
    profile: Profile,
    releases: u64,
}

fn profile(name: &str) -> PyResult<Profile> {
    match name {
        "pace128-ring" => Ok(Profile::pace128_ring()),
        "pace128-ring-large" => Ok(Profile::pace128_ring_large()),
        "opa-uniform" => Ok(Profile::opa_uniform()),
        "toy-ring" => Ok(Profile::toy(crate::lwr::Structure::Ring)),
        other => Err(PyValueError::new_err(format!("unknown profile {other}"))),
    }
}

#[pymethods]
impl Committee {
    #[new]
    #[pyo3(signature = (*, m, k, d, n_clients, sampling_rate, epsilon_max, delta, alpha, sigma_milli,
                        sensitivity, app_modulus, f_p = 1, d_p = 0, kappa = 3, profile_name = "pace128-ring", max_records = 100,
                        improved_conversion = false, recalibration_horizon = None,
                        recalibration_warmup = 10, recalibration_max_sigma_milli = 50_000))]
    fn new(py: Python<'_>, m: usize, k: usize, d: usize, n_clients: usize, sampling_rate: f64, epsilon_max: f64,
           delta: f64, alpha: u32, sigma_milli: u64, sensitivity: u64, app_modulus: u128, f_p: usize, d_p: usize,
           kappa: usize, profile_name: &str, max_records: u64, improved_conversion: bool,
           recalibration_horizon: Option<u64>, recalibration_warmup: u64,
           recalibration_max_sigma_milli: u64) -> PyResult<Self> {
        let profile = profile(profile_name)?.with_app_modulus(app_modulus);
        if d > profile.d_max || (k + m) as u128 > profile.n_max {
            return Err(PyValueError::new_err("dimension or input count exceeds the profile's padding bound"));
        }
        if alpha < 2 || !(0.0..=1.0).contains(&sampling_rate) || !(delta > 0.0 && delta < 1.0) {
            return Err(PyValueError::new_err("invalid accountant parameters"));
        }
        let recalibration = recalibration_horizon.map(|horizon| crate::policy::LedgerRecalibration {
            horizon, warmup_releases: recalibration_warmup, max_sigma_milli: recalibration_max_sigma_milli,
        });
        let setup = Setup { m, f_p, d_p, k, d, kappa, sampling_rate, epsilon_max, alpha, delta, improved_conversion,
                            policy_sigma_milli: sigma_milli, recalibration, sensitivity, zero_noise: false, max_records };
        let (core, clients) = py.detach(|| std::panic::catch_unwind(|| build(&profile, &setup, n_clients, &mut OsRng)))
            .map_err(|_| PyValueError::new_err("invalid committee configuration"))?;
        Ok(Committee { core, clients, profile, releases: 0 })
    }

    /// Runs one release. `values` holds len(clients) rows of d int64 (little-endian).
    /// Returns (status, aggregate bytes or None, metrics JSON).
    fn release<'py>(&mut self, py: Python<'py>, clients: Vec<u64>, values: &[u8], model_versions: Vec<u64>)
                    -> PyResult<(String, Option<Bound<'py, PyBytes>>, String)> {
        let d = self.core.public.cfg.lwr.d;
        if values.len() != clients.len() * d * 8 || model_versions.len() != clients.len() {
            return Err(PyValueError::new_err("values must be len(clients) x d int64 and one version per client"));
        }
        if clients.iter().any(|&c| c as usize >= self.clients.len()) {
            return Err(PyValueError::new_err("unknown client"));
        }
        let rows: Vec<Vec<i64>> = values.chunks_exact(d * 8)
            .map(|row| row.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()).collect();
        let round = self.releases;
        let (status, aggregate, metrics) = py.detach(|| {
            let public = Arc::clone(&self.core.public);
            let lab = label(round);
            let uploads: Vec<_> = clients.par_iter().zip(&rows).zip(&model_versions)
                .map(|((&c, v), &ver)| Arc::new(self.clients[c as usize].upload_value(&public, lab, ver, v, &mut OsRng)))
                .collect();
            let out = self.core.release(lab, uploads);
            let status = match out.status {
                Status::Released => "released".to_string(),
                Status::AbortedBeforeCommit(why) => format!("aborted_before_commit: {why}"),
                Status::AbortedAfterCommit => "aborted_after_commit".to_string(),
                Status::Committed => "committed".to_string(),
            };
            let mut metrics = serde_json::to_value(&out.metrics).unwrap();
            metrics["dropped_clients"] = serde_json::json!(out.dropped_clients);
            metrics["dropped_noise_members"] = serde_json::json!(out.dropped_noise_members);
            let online = self.core.online.iter().filter(|o| **o).count();
            metrics["noise_inputs"] = serde_json::json!(online - out.dropped_noise_members.len());
            if let Some(record) = out.record {
                metrics["sigma_milli"] = serde_json::json!(record.sigma_milli);
                metrics["rdp_charge"] = serde_json::json!(public.cfg.accountant.charge(record.sigma_milli));
            }
            (status, out.aggregate, metrics.to_string())
        });
        if status == "released" { self.releases += 1; }
        let bytes = aggregate.map(|a| {
            let raw: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
            PyBytes::new(py, &raw)
        });
        Ok((status, bytes, metrics))
    }

    /// The retired set, after checking that every member holds the same one.
    fn retired(&self) -> PyResult<Vec<u64>> {
        let sets: BTreeSet<Vec<u64>> = self.core.members.iter().map(|m| m.retired.iter().copied().collect()).collect();
        if sets.len() != 1 { return Err(PyRuntimeError::new_err("members disagree on the retired set")); }
        Ok(sets.into_iter().next().unwrap())
    }

    /// One client's ledger in units of 1e-12 (member 1's copy; all members are checked equal).
    fn ledger(&self, client: u64) -> PyResult<u64> {
        let values: BTreeSet<u64> = self.core.members.iter().map(|m| m.ledgers.get(&client).copied().unwrap_or(0)).collect();
        if values.len() != 1 { return Err(PyRuntimeError::new_err("members disagree on a ledger")); }
        Ok(values.into_iter().next().unwrap())
    }

    /// The certified epsilon of one client's ledger.
    fn epsilon(&self, client: u64) -> PyResult<f64> { Ok(self.core.public.cfg.accountant.epsilon(self.ledger(client)?)) }

    /// Next public policy floor and the clients that can afford it on the honest path.
    fn planning(&self) -> PyResult<(u64, Vec<u64>)> {
        let first = &self.core.members[0];
        let plan = first.planning();
        if self.core.members[1..].iter().any(|m| m.state != first.state || m.planning() != plan) {
            return Err(PyRuntimeError::new_err("members disagree on the planning state"));
        }
        Ok(plan)
    }

    /// Charge at the configured initial multiplier, in ledger units.
    #[getter]
    fn policy_charge(&self) -> u64 {
        let cfg = &self.core.public.cfg;
        cfg.accountant.charge(cfg.policy_sigma_milli)
    }

    /// Public parameters as JSON: profile, p, thresholds, codec.
    #[getter]
    fn parameters(&self) -> String {
        let cfg = &self.core.public.cfg;
        serde_json::json!({
            "profile": self.profile, "lwr_n": cfg.lwr.n, "d": cfg.lwr.d, "p": cfg.lwr.p.to_string(),
            "log2_p": (cfg.lwr.p as f64).log2(), "q": crate::field::Q.to_string(),
            "app_modulus": cfg.codec.m_app.to_string(), "padding": cfg.codec.b.to_string(),
            "m": cfg.m, "f_p": cfg.f_p, "d_p": cfg.d_p, "k": cfg.k, "kappa": cfg.kappa,
            "threshold": cfg.threshold(), "n_open": cfg.n_open(), "h_min": cfg.h_min(),
            "accountant": cfg.accountant, "policy_sigma_milli": cfg.policy_sigma_milli,
            "recalibration": cfg.recalibration,
            "sensitivity": cfg.sensitivity, "ledger_budget": cfg.accountant.budget(),
        }).to_string()
    }
}

#[pymodule]
fn pace_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Committee>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("SECURITY_STATUS", "Proof-free reference implementation; variable time, single process, not audited")?;
    Ok(())
}
