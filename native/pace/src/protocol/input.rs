//! Client uploads and protected-input construction (OPA-style LWR + hash masking + Shamir envelopes).

use super::{Config, Public};
use crate::crypto::{self, Envelope, Hash, Transcript};
use crate::field::{fq, read_elements, write_elements, ELEMENT_BYTES};
use crate::hashmask;
use crate::shamir::{self, random_element};
use ed25519_dalek::{Signature, SigningKey};
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};

/// Masked vectors travel at their real width: each element in the fewest bytes that hold the
/// largest one (the rounding modulus's width), not as 16-byte integers.
mod packed {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(v: &[u128], s: S) -> Result<S::Ok, S::Error> {
        let width = v
            .iter()
            .map(|x| (128 - x.leading_zeros()).div_ceil(8) as usize)
            .max()
            .unwrap_or(1)
            .max(1);
        let mut out = Vec::with_capacity(1 + v.len() * width);
        out.push(width as u8);
        for x in v {
            out.extend_from_slice(&x.to_le_bytes()[..width]);
        }
        serde_bytes_compat(&out).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u128>, D::Error> {
        let raw: Vec<u8> = Vec::deserialize(d)?;
        let (&width, body) = raw.split_first().ok_or_else(|| D::Error::custom("empty"))?;
        let width = width as usize;
        if width == 0 || width > 16 || body.len() % width != 0 {
            return Err(D::Error::custom("bad width"));
        }
        Ok(body
            .chunks_exact(width)
            .map(|c| {
                let mut b = [0u8; 16];
                b[..width].copy_from_slice(c);
                u128::from_le_bytes(b)
            })
            .collect())
    }
    fn serde_bytes_compat(b: &[u8]) -> Vec<u8> {
        b.to_vec()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Role {
    Client(u64),
    Noise(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputMeta {
    pub role: Role,
    pub upload_id: [u8; 16],
    /// Committee-approved instance label (clients) or buffer digest b_t (noise).
    pub label: Hash,
    pub model_version: u64,
    pub sigma_milli: u64,
}

impl InputMeta {
    fn digest(&self) -> Hash {
        let (tag, id) = match self.role {
            Role::Client(i) => (0, i),
            Role::Noise(j) => (1, j),
        };
        Transcript::new("pace-input-meta")
            .u64(tag)
            .u64(id)
            .bytes(&self.upload_id)
            .bytes(&self.label)
            .u64(self.model_version)
            .u64(self.sigma_milli)
            .finish()
    }
}

/// A protected input: the masked vector, one envelope per privatiser, and a signature.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Input {
    pub meta: InputMeta,
    /// The masked vector. A member may receive it empty: it needs only `masked_digest`, which the
    /// statement binds, and its own envelope (digest admission).
    #[serde(with = "packed")]
    pub masked: Vec<u128>,
    pub masked_digest: Hash,
    pub envelopes: Vec<Envelope>,
    /// Digests of all m envelopes. The statement binds them, so every recipient's ciphertext is
    /// fixed before any check challenge, even when a member receives only its own envelope.
    pub envelope_digests: Vec<Hash>,
    pub signature: Signature,
}

impl Input {
    pub fn statement(&self, pp: &Hash) -> Hash {
        statement(pp, &self.meta, &self.masked_digest, &self.envelope_digests)
    }
    /// The copy a member needs: no masked vector and only its own envelope (index from 1).
    pub fn for_member(&self, j: u64) -> Input {
        let envelopes = self
            .envelopes
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if i as u64 + 1 == j {
                    e.clone()
                } else {
                    Envelope {
                        ephemeral: [0; 32],
                        ciphertext: vec![],
                    }
                }
            })
            .collect();
        Input {
            meta: self.meta.clone(),
            masked: vec![],
            masked_digest: self.masked_digest,
            envelopes,
            envelope_digests: self.envelope_digests.clone(),
            signature: self.signature,
        }
    }
    pub fn wire_bytes(&self, cfg: &Config) -> usize {
        16 + 32
            + 32
            + 16
            + self.masked.len() * cfg.masked_bytes()
            + self.envelopes.iter().map(|e| e.len()).sum::<usize>()
            + 64
    }
    pub(super) fn hash_context(&self, pp: &Hash) -> Vec<u8> {
        hash_context(pp, &self.meta)
    }
    /// Pre-ciphertext context that envelopes are sealed to: fixed before the masked vector exists.
    pub(super) fn envelope_context(&self, pp: &Hash) -> Hash {
        envelope_context(pp, &self.meta)
    }
}

fn masked_digest(masked: &[u128]) -> Hash {
    Transcript::new("masked").elements(masked).finish()
}

fn statement(pp: &Hash, meta: &InputMeta, masked_digest: &Hash, envelope_digests: &[Hash]) -> Hash {
    let mut t = Transcript::new("pace-statement");
    t.bytes(pp).bytes(&meta.digest()).bytes(masked_digest);
    for d in envelope_digests {
        t.bytes(d);
    }
    t.finish()
}

fn envelope_context(pp: &Hash, meta: &InputMeta) -> Hash {
    Transcript::new("pace-envelope-context")
        .bytes(pp)
        .bytes(&meta.digest())
        .finish()
}

fn hash_context(pp: &Hash, meta: &InputMeta) -> Vec<u8> {
    Transcript::new("pace-hash-mask-context")
        .bytes(pp)
        .bytes(&meta.digest())
        .finish()
        .to_vec()
}

pub(super) fn signed_message(statement: &Hash) -> Hash {
    Transcript::new("pace-input-signature")
        .bytes(statement)
        .finish()
}

/// One recipient's plaintext: shares of the LWR seed and second-mask secret, and check masks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputShare {
    pub seed: Vec<u128>,
    pub hash_secret: u128,
    pub check_masks: Vec<u128>,
}

impl InputShare {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity((self.seed.len() + 1 + self.check_masks.len()) * ELEMENT_BYTES);
        write_elements(&mut out, &self.seed);
        write_elements(&mut out, &[self.hash_secret]);
        write_elements(&mut out, &self.check_masks);
        out
    }
    pub(super) fn decode(bytes: &[u8], n: usize, masks: usize) -> Option<Self> {
        let v = read_elements(bytes, n + 1 + masks)?;
        Some(InputShare {
            seed: v[..n].to_vec(),
            hash_secret: v[n],
            check_masks: v[n + 1..].to_vec(),
        })
    }
}

/// How a protected input is built; the faulty variant lets tests send an inconsistent sharing.
/// `corrupt_coord` is the shared coordinate a faulty sharing shifts (0: first seed coordinate).
pub struct ProtectOptions {
    pub check_masks: usize,
    pub corrupt_share_of: Option<usize>,
    pub corrupt_one: bool,
    pub corrupt_coord: usize,
}

pub(super) fn protect<R: RngCore + CryptoRng>(
    public: &Public,
    meta: InputMeta,
    values: &[i64],
    key: &SigningKey,
    opts: &ProtectOptions,
    rng: &mut R,
) -> Input {
    let cfg = &public.cfg;
    let f = fq();
    let (n, d, p, r, m) = (cfg.lwr.n, cfg.lwr.d, cfg.lwr.p, cfg.threshold(), cfg.m);
    assert_eq!(values.len(), d);
    let seed: Vec<u128> = (0..n).map(|_| random_element(rng)).collect();
    let hash_secret = random_element(rng);
    let encoded = cfg.codec.encode(values, rng);
    let lwr_mask = public.gen.expand(&seed);
    let ctx = hash_context(&public.pp, &meta);
    let second = hashmask::expand(&ctx, hash_secret, p, d);
    let masked: Vec<u128> = (0..d)
        .map(|i| (encoded[i] + lwr_mask[i] + second[i]) % p)
        .collect();
    let mut secret = seed;
    secret.push(hash_secret);
    let masks: Vec<u128> = (0..opts.check_masks).map(|_| random_element(rng)).collect();
    secret.extend_from_slice(&masks);
    let mut shares = shamir::share_vector(&secret, r, m, rng);
    // Faulty sharing for tests: shift two recipients' shares of the first coordinate. A sharing
    // that is off at no more than m - n_open recipients still fits on n_open members and is used.
    // With `corrupt_one`, only recipient j's share is shifted: the sharing is then consistent on
    // every other member, the shape that lets a corrupt client steer the check certificate.
    if let Some(j) = opts.corrupt_share_of {
        let targets: Vec<usize> = if opts.corrupt_one {
            vec![j]
        } else {
            vec![j, (j + 1) % m]
        };
        for t in targets {
            shares[t][opts.corrupt_coord] = f.add(shares[t][opts.corrupt_coord], 1 + t as u128);
        }
    }
    let md = masked_digest(&masked);
    let ctx = envelope_context(&public.pp, &meta);
    let envelopes: Vec<Envelope> = shares
        .iter()
        .enumerate()
        .map(|(j, s)| {
            let share = InputShare {
                seed: s[..n].to_vec(),
                hash_secret: s[n],
                check_masks: s[n + 1..].to_vec(),
            };
            crypto::seal(
                &public.roster[j].kem,
                j as u64 + 1,
                &ctx,
                &share.encode(),
                rng,
            )
        })
        .collect();
    let envelope_digests: Vec<Hash> = envelopes.iter().map(|e| e.digest()).collect();
    let st = statement(&public.pp, &meta, &md, &envelope_digests);
    let signature = ed25519_dalek::Signer::sign(key, &signed_message(&st));
    Input {
        meta,
        masked,
        masked_digest: md,
        envelopes,
        envelope_digests,
        signature,
    }
}

/// An input's vector is either absent (digest admission) or well-formed and matching its digest.
pub(super) fn vector_matches(cfg: &Config, x: &Input) -> bool {
    x.masked.is_empty()
        || (x.masked.len() == cfg.lwr.d
            && x.masked.iter().all(|&v| v < cfg.lwr.p)
            && masked_digest(&x.masked) == x.masked_digest)
}

// ---------------------------------------------------------------- clients

pub struct Client {
    pub id: u64,
    pub key: SigningKey,
}

impl Client {
    pub fn generate<R: RngCore + CryptoRng>(id: u64, rng: &mut R) -> Self {
        Client {
            id,
            key: SigningKey::generate(rng),
        }
    }

    /// Trains (outside), then draws the sampling coin, and protects v = z x in the same format either way.
    pub fn upload<R: RngCore + CryptoRng>(
        &self,
        public: &Public,
        label: Hash,
        model_version: u64,
        update: &[i64],
        rng: &mut R,
    ) -> Input {
        self.upload_with(public, label, model_version, update, None, rng)
    }

    pub fn upload_with<R: RngCore + CryptoRng>(
        &self,
        public: &Public,
        label: Hash,
        model_version: u64,
        update: &[i64],
        corrupt_share_of: Option<usize>,
        rng: &mut R,
    ) -> Input {
        let q = public.cfg.accountant.sampling_rate;
        let coin = (rng.next_u64() as f64 / u64::MAX as f64) < q;
        let values: Vec<i64> = update.iter().map(|&x| if coin { x } else { 0 }).collect();
        self.protect_value(public, label, model_version, &values, corrupt_share_of, rng)
    }

    /// Test hook: an upload whose sharing is inconsistent at recipient `j` only.
    pub fn upload_with_one_bad_share<R: RngCore + CryptoRng>(
        &self,
        public: &Public,
        label: Hash,
        model_version: u64,
        update: &[i64],
        j: usize,
        rng: &mut R,
    ) -> Input {
        let mut upload_id = [0u8; 16];
        rng.fill_bytes(&mut upload_id);
        let meta = InputMeta {
            role: Role::Client(self.id),
            upload_id,
            label,
            model_version,
            sigma_milli: 0,
        };
        protect(
            public,
            meta,
            update,
            &self.key,
            &ProtectOptions {
                check_masks: 0,
                corrupt_share_of: Some(j),
                corrupt_one: true,
                corrupt_coord: 0,
            },
            rng,
        )
    }

    /// Protects v = z x for a coin z the caller drew after training (a simulator's coupled trace).
    pub fn upload_value<R: RngCore + CryptoRng>(
        &self,
        public: &Public,
        label: Hash,
        model_version: u64,
        value: &[i64],
        rng: &mut R,
    ) -> Input {
        self.protect_value(public, label, model_version, value, None, rng)
    }

    fn protect_value<R: RngCore + CryptoRng>(
        &self,
        public: &Public,
        label: Hash,
        model_version: u64,
        values: &[i64],
        corrupt_share_of: Option<usize>,
        rng: &mut R,
    ) -> Input {
        let mut upload_id = [0u8; 16];
        rng.fill_bytes(&mut upload_id);
        let meta = InputMeta {
            role: Role::Client(self.id),
            upload_id,
            label,
            model_version,
            sigma_milli: 0,
        };
        protect(
            public,
            meta,
            values,
            &self.key,
            &ProtectOptions {
                check_masks: 0,
                corrupt_share_of,
                corrupt_one: false,
                corrupt_coord: 0,
            },
            rng,
        )
    }
}
