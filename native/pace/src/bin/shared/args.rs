// Shared command-line handling for the networked binaries (included with `include!`).
#[allow(dead_code)]
fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).map(|i| a[i + 1].clone()).unwrap_or(default.into())
}

#[allow(dead_code)]
fn net_setup() -> (pace::setup::Profile, pace::setup::Setup, u64) {
    use pace::setup::{Profile, Setup};
    let profile = match arg("--profile", "pace128-ring").as_str() {
        "pace128-ring" => Profile::pace128_ring(),
        "pace128-ring-large" => Profile::pace128_ring_large(),
        "toy" => Profile::toy(pace::lwr::Structure::Ring),
        other => panic!("unknown profile {other}"),
    }.with_app_modulus(arg("--m-app", "16777216").parse().unwrap());
    let m: usize = arg("--m", "8").parse().unwrap();
    let setup = Setup { m, f_p: arg("--f-p", "1").parse().unwrap(), d_p: arg("--d-p", "0").parse().unwrap(), k: arg("--k", "200").parse().unwrap(),
                        d: arg("--d", "45054").parse().unwrap(), kappa: 3, sampling_rate: 0.5, epsilon_max: 10.0,
                        alpha: 8, delta: 1e-5, improved_conversion: false, policy_sigma_milli: 2045, sensitivity: 1000,
                        recalibration: None, zero_noise: arg("--zero-noise", "0") == "1", max_records: 100 };
    (profile, setup, arg("--seed", "1").parse().unwrap())
}
