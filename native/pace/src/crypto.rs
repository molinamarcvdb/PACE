//! Signatures, recipient encryption and transcript hashing.
//!
//! Signatures are Ed25519 (EUF-CMA; verified with `verify_strict`).
//! Envelopes are DHIES over X25519 with HKDF-SHA256 and ChaCha20-Poly1305,
//! an IND-CCA2 KEM-DEM in the random-oracle model; the associated data binds
//! the sender's statement and the recipient index, so a share is usable only
//! with the submission it was created for.

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::ChaCha20Poly1305;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use hkdf::Hkdf;
use rand_core::{CryptoRng, RngCore};
use sha2::{Digest, Sha256};
use x25519_dalek::{PublicKey, StaticSecret};

pub type Hash = [u8; 32];

/// Length-prefixed, domain-separated SHA-256 transcript.
pub struct Transcript(Sha256);

impl Transcript {
    pub fn new(domain: &str) -> Self {
        let mut t = Transcript(Sha256::new());
        t.bytes(domain.as_bytes());
        t
    }
    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        self.0.update((data.len() as u64).to_be_bytes());
        self.0.update(data);
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self { self.bytes(&v.to_be_bytes()) }
    pub fn u128(&mut self, v: u128) -> &mut Self { self.bytes(&v.to_be_bytes()) }
    pub fn elements(&mut self, v: &[u128]) -> &mut Self {
        self.u64(v.len() as u64);
        for x in v { self.0.update(x.to_be_bytes()); }
        self
    }
    pub fn finish(&self) -> Hash { self.0.clone().finalize().into() }
}

pub struct Identity {
    pub signing: SigningKey,
    pub kem: StaticSecret,
}

#[derive(Clone, Debug)]
pub struct PublicIdentity {
    pub verifying: VerifyingKey,
    pub kem: PublicKey,
}

impl Identity {
    pub fn generate<R: RngCore + CryptoRng>(rng: &mut R) -> Self {
        Identity { signing: SigningKey::generate(rng), kem: StaticSecret::random_from_rng(rng) }
    }
    pub fn public(&self) -> PublicIdentity {
        PublicIdentity { verifying: self.signing.verifying_key(), kem: PublicKey::from(&self.kem) }
    }
    pub fn sign(&self, message: &Hash) -> Signature { self.signing.sign(message) }
}

pub fn verify(key: &VerifyingKey, message: &Hash, signature: &Signature) -> bool {
    key.verify_strict(message, signature).is_ok()
}

/// An encrypted share for one recipient.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Envelope {
    pub ephemeral: [u8; 32],
    pub ciphertext: Vec<u8>,
}

impl Envelope {
    pub fn len(&self) -> usize { 32 + self.ciphertext.len() }
    pub fn digest(&self) -> Hash {
        Transcript::new("pace-envelope-digest").bytes(&self.ephemeral).bytes(&self.ciphertext).finish()
    }
}

fn envelope_key(shared: &[u8; 32], ephemeral: &[u8; 32], recipient: &[u8; 32]) -> ChaCha20Poly1305 {
    let hk = Hkdf::<Sha256>::new(None, shared);
    let mut info = Vec::with_capacity(80);
    info.extend_from_slice(b"pace-envelope-v1");
    info.extend_from_slice(ephemeral);
    info.extend_from_slice(recipient);
    let mut key = [0u8; 32];
    hk.expand(&info, &mut key).expect("HKDF output length");
    ChaCha20Poly1305::new(&key.into())
}

fn aad(statement: &Hash, recipient_index: u64) -> Vec<u8> {
    let mut a = statement.to_vec();
    a.extend_from_slice(&recipient_index.to_be_bytes());
    a
}

pub fn seal<R: RngCore + CryptoRng>(recipient: &PublicKey, recipient_index: u64, statement: &Hash,
                                    plaintext: &[u8], rng: &mut R) -> Envelope {
    let eph = StaticSecret::random_from_rng(rng);
    let eph_pub = PublicKey::from(&eph).to_bytes();
    let shared = eph.diffie_hellman(recipient).to_bytes();
    let cipher = envelope_key(&shared, &eph_pub, recipient.as_bytes());
    let ciphertext = cipher.encrypt(&[0u8; 12].into(), Payload { msg: plaintext, aad: &aad(statement, recipient_index) })
        .expect("encryption cannot fail");
    Envelope { ephemeral: eph_pub, ciphertext }
}

/// Decrypts only if the envelope was made for this recipient index and statement.
pub fn open(identity: &Identity, recipient_index: u64, statement: &Hash, env: &Envelope) -> Option<Vec<u8>> {
    let shared = identity.kem.diffie_hellman(&PublicKey::from(env.ephemeral)).to_bytes();
    let cipher = envelope_key(&shared, &env.ephemeral, PublicKey::from(&identity.kem).as_bytes());
    cipher.decrypt(&[0u8; 12].into(), Payload { msg: &env.ciphertext, aad: &aad(statement, recipient_index) }).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn envelopes_bind_statement_and_index() {
        let mut rng = ChaCha20Rng::from_seed([10; 32]);
        let id = Identity::generate(&mut rng);
        let st = Transcript::new("s").bytes(b"a").finish();
        let other = Transcript::new("s").bytes(b"b").finish();
        let env = seal(&id.public().kem, 3, &st, b"share", &mut rng);
        assert_eq!(open(&id, 3, &st, &env).unwrap(), b"share");
        assert!(open(&id, 4, &st, &env).is_none());
        assert!(open(&id, 3, &other, &env).is_none());
        let mut tampered = env.clone();
        tampered.ciphertext[0] ^= 1;
        assert!(open(&id, 3, &st, &tampered).is_none());
    }
}
