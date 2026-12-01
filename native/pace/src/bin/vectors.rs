//! Emits JSON test vectors for independent recomputation (sage/check_vectors.sage).
//! Usage: cargo run --release --bin vectors > vectors.json

use pace::accountant::AccountantConfig;
use pace::codec::Codec;
use pace::field::{fq, Q};
use pace::hashmask;
use pace::lwr::{LwrParams, MaskGenerator, Structure};
use pace::noise::DiscreteGaussian;
use pace::setup::Profile;
use pace::shamir::{self, random_element};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};
use serde_json::{json, Value};

fn s(x: u128) -> String { x.to_string() }
fn sv(v: &[u128]) -> Vec<String> { v.iter().map(|&x| s(x)).collect() }

fn main() {
    let f = fq();
    let mut rng = ChaCha20Rng::from_seed([77; 32]);
    let mut out = serde_json::Map::new();
    out.insert("q".into(), json!(s(Q)));

    // Field products and inverses.
    let field: Vec<Value> = (0..50).map(|_| {
        let (a, b) = (random_element(&mut rng), random_element(&mut rng));
        json!({"a": s(a), "b": s(b), "ab": s(f.mul(a, b)), "a_inv": s(f.inv(a))})
    }).collect();
    out.insert("field".into(), json!(field));

    // Shamir sharing with the PACE threshold for m = 8 and m = 32.
    let shares: Vec<Value> = [(8usize, 6usize), (32, 22)].iter().map(|&(m, r)| {
        let secret: Vec<u128> = (0..3).map(|_| random_element(&mut rng)).collect();
        let sh = shamir::share_vector(&secret, r, m, &mut rng);
        json!({"m": m, "r": r, "secret": sv(&secret), "shares": sh.iter().map(|x| sv(x)).collect::<Vec<_>>()})
    }).collect();
    out.insert("shamir".into(), json!(shares));

    // LWR masks: uniform and ring, with a non-power-of-two p from a real codec.
    let codec = Codec::new(65537, 40, 1 << 20);
    for (name, structure, n, d) in [("uniform", Structure::Uniform, 8usize, 6usize), ("ring", Structure::Ring, 16, 40)] {
        let mut ms = [0u8; 32];
        rng.fill_bytes(&mut ms);
        let g = MaskGenerator::new(LwrParams { structure, n, d, p: codec.p(), matrix_seed: ms });
        let seed: Vec<u128> = (0..n).map(|_| random_element(&mut rng)).collect();
        let public: Vec<Vec<String>> = match structure {
            Structure::Uniform => g.uniform_rows().iter().map(|r| sv(r)).collect(),
            Structure::Ring => g.ring_blocks().iter().map(|r| sv(r)).collect(),
        };
        out.insert(format!("lwr_{name}"), json!({"n": n, "d": d, "p": s(codec.p()), "public": public,
                                                   "seed": sv(&seed), "mask": sv(&g.expand(&seed))}));
    }

    // Second mask.
    let p = codec.p();
    let hm: Vec<Value> = (0..3).map(|i| {
        let ctx = format!("context-{i}").into_bytes();
        let b = random_element(&mut rng);
        json!({"ctx_hex": ctx.iter().map(|x| format!("{x:02x}")).collect::<String>(), "secret": s(b), "p": s(p), "d": 20,
               "mask": sv(&hashmask::expand(&ctx, b, p, 20))})
    }).collect();
    out.insert("hash_mask".into(), json!(hm));

    // Full arithmetic pipeline: N inputs with both masks, open from the summed seed and the secrets, decode.
    let (n, d, inputs) = (8usize, 12usize, 30usize);
    let codec = Codec::new(65537, 32, 1 << 24);
    let mut ms = [0u8; 32];
    rng.fill_bytes(&mut ms);
    let g = MaskGenerator::new(LwrParams { structure: Structure::Uniform, n, d, p: codec.p(), matrix_seed: ms });
    let mut items = Vec::new();
    let mut seed_sum = vec![0u128; n];
    let mut opened = vec![0u128; d];
    let mut want = vec![0i64; d];
    for a in 0..inputs {
        let values: Vec<i64> = (0..d).map(|_| (rng.next_u32() % 2001) as i64 - 1000).collect();
        for (w, v) in want.iter_mut().zip(&values) { *w += v; }
        let seed: Vec<u128> = (0..n).map(|_| random_element(&mut rng)).collect();
        let b = random_element(&mut rng);
        let ctx = format!("input-{a}").into_bytes();
        let enc = codec.encode(&values, &mut rng);
        let masked: Vec<u128> = (0..d).map(|i| (enc[i] + g.expand(&seed)[i] + hashmask::expand(&ctx, b, codec.p(), d)[i]) % codec.p()).collect();
        for (t, x) in seed_sum.iter_mut().zip(&seed) { *t = f.add(*t, *x); }
        for (o, x) in opened.iter_mut().zip(&masked) { *o = (*o + x) % codec.p(); }
        items.push(json!({"values": values, "masked": sv(&masked), "hash_secret": s(b),
                          "ctx_hex": ctx.iter().map(|x| format!("{x:02x}")).collect::<String>()}));
    }
    let p = codec.p();
    let gm = g.expand(&seed_sum);
    let mut residual = opened.clone();
    for (o, x) in residual.iter_mut().zip(&gm) { *o = (*o + p - x) % p; }
    for it in &items {
        let ctx: Vec<u8> = (0..it["ctx_hex"].as_str().unwrap().len() / 2)
            .map(|i| u8::from_str_radix(&it["ctx_hex"].as_str().unwrap()[2 * i..2 * i + 2], 16).unwrap()).collect();
        let b: u128 = it["hash_secret"].as_str().unwrap().parse().unwrap();
        for (o, h) in residual.iter_mut().zip(hashmask::expand(&ctx, b, p, d)) { *o = (*o + p - h) % p; }
    }
    let decoded: Vec<i64> = codec.decode(&residual, inputs as u128).unwrap().into_iter().map(|r| codec.center(r)).collect();
    out.insert("pipeline".into(), json!({"n": n, "d": d, "M": 65537, "n_max": 32, "B": s(1 << 24), "p": s(p),
        "public": g.uniform_rows().iter().map(|r| sv(r)).collect::<Vec<_>>(), "inputs": items,
        "seed_sum": sv(&seed_sum), "decoded": decoded, "plain_sum": want}));

    // Discrete Gaussian samples.
    let dg = DiscreteGaussian::new(19, 2);
    out.insert("discrete_gaussian".into(), json!({"s2_num": 19, "s2_den": 2, "samples": dg.sample_vec(200_000, &mut rng)}));

    // Accountant values.
    let acc: Vec<Value> = [(1.0, 2.045), (0.5, 2.045), (0.5, 1.537), (0.2, 0.9), (0.05, 3.0)].iter().map(|&(q, sigma)| {
        let c = AccountantConfig { alpha: 8, sampling_rate: q, epsilon_max: 10.0, delta: 1e-5, sigma_milli_min: 300, sigma_milli_max: 50_000, zeta: 0.0, improved_conversion: false };
        json!({"alpha": 8, "q": q, "sigma": sigma, "rdp": c.rdp(sigma)})
    }).collect();
    out.insert("accountant".into(), json!(acc));

    // Parameter profiles.
    // The EMNIST bridge sizes M = 2^24 for K = 200 quantised updates of 2^15 levels plus noise.
    let emnist = Profile { name: "pace128-ring-emnist".into(), ..Profile::pace128_ring().with_app_modulus(1 << 24) };
    let large_m24 = Profile { name: "pace128-ring-large-m24".into(), ..Profile::pace128_ring_large().with_app_modulus(1 << 24) };
    let profiles: Vec<Value> = [Profile::pace128_ring(), emnist, Profile::pace128_ring_large(), large_m24, Profile::opa_uniform()].iter().map(|pr| {
        let c = pr.codec();
        json!({"name": pr.name, "structure": format!("{:?}", pr.structure), "n": pr.n, "d_max": pr.d_max,
               "n_max": s(c.n_max), "M": s(c.m_app), "B": s(c.b), "p": s(c.p()), "lambda_s": pr.lambda_s})
    }).collect();
    out.insert("profiles".into(), json!(profiles));
    println!("{}", serde_json::to_string(&Value::Object(out)).unwrap());
}
