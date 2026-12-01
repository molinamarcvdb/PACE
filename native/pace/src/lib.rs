//! PACE reference implementation (no zero-knowledge proofs).
//!
//! Layers: `field`, `shamir`, `ntt`, `lwr`, `hashmask`, `codec` and `noise`
//! implement OPA-style LWR secure aggregation with exact discrete-Gaussian
//! noise; `accountant` keeps per-client RDP ledgers; `crypto` provides
//! signatures and recipient encryption; `protocol` runs the PACE committee:
//! buffer admission, noise, the masked consistency check, certified
//! release with commit-before-open, retries and aborts.

pub mod accountant;
pub mod codec;
pub mod crypto;
pub mod field;
pub mod hashmask;
pub mod lwr;
pub mod noise;
pub mod ntt;
pub mod policy;
pub mod shamir;
pub mod protocol;
pub mod server;
pub mod setup;
pub mod net;
#[cfg(feature = "python")]
mod python;
