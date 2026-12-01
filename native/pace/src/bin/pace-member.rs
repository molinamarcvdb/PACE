//! One privatiser in its own process. Every process derives the same public setup from a
//! shared seed and keeps only its own member, then serves the server over one TCP connection.
//!
//!   pace-member --index 3 --listen 127.0.0.1:7103 --seed 1 --m 8 --d 45054 --k 200
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::net::TcpListener;
include!("shared/args.rs");

fn main() {
    let (profile, setup, seed) = net_setup();
    let index: usize = arg("--index", "1").parse().unwrap();
    let listener = TcpListener::bind(arg("--listen", "127.0.0.1:7101")).expect("bind");
    let (mut committee, _) = pace::setup::build(&profile, &setup, setup.k, &mut ChaCha20Rng::seed_from_u64(seed));
    let mut member = committee.members.swap_remove(index - 1);
    let (stream, _) = listener.accept().expect("accept");
    pace::net::serve(&mut member, stream).expect("serve");
}
