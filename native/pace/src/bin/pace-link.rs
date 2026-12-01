//! A user-space link emulator between the server and one member: one-way delay and a rate
//! limit in each direction (the role of Toxiproxy or `tc netem`).
//!
//!   pace-link --listen 127.0.0.1:7201 --target 127.0.0.1:7101 --delay-ms 25 --mbit 100
include!("shared/args.rs");

fn main() {
    let spec = pace::net::LinkSpec { delay_ms: arg("--delay-ms", "0").parse().unwrap(), mbit_per_s: arg("--mbit", "1000").parse().unwrap() };
    pace::net::run_link(&arg("--listen", "127.0.0.1:7201"), &arg("--target", "127.0.0.1:7101"), spec).expect("link");
}
