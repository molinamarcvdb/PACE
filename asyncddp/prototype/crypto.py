"""Authenticated envelopes and quorum signatures for the prototype."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import struct
from typing import Sequence

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


_INFO = b"asyncddp-privatiser-prototype-v1"
_EPHEMERAL_BYTES = 32
_NONCE_BYTES = 12


@dataclass(frozen=True)
class PublicIdentity:
    member_id: int
    encryption_key: bytes
    verification_key: bytes


@dataclass(frozen=True)
class PrivateIdentity:
    member_id: int
    decryption_key: bytes
    signing_key: bytes


def roster_digest(
    roster: Sequence[PublicIdentity], threshold: int, sampling_probability: float
) -> bytes:
    """Canonical digest of the committee keys and client sampling policy."""
    digest = hashlib.sha256()
    digest.update(b"committee-roster-v2")
    digest.update(struct.pack(">Q", len(roster)))
    digest.update(struct.pack(">Qd", threshold, sampling_probability))
    for identity in roster:
        digest.update(struct.pack(">Q", identity.member_id))
        digest.update(identity.encryption_key)
        digest.update(identity.verification_key)
    return digest.digest()


def generate_signing_keypair() -> tuple[bytes, bytes]:
    """Return an Ed25519 verification key and its private signing key."""
    private = ed25519.Ed25519PrivateKey.generate()
    public_bytes = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    private_bytes = private.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    return public_bytes, private_bytes


def generate_identity(member_id: int) -> tuple[PublicIdentity, PrivateIdentity]:
    encryption_private = x25519.X25519PrivateKey.generate()
    verification_key, signing_key = generate_signing_keypair()
    public = PublicIdentity(
        member_id=member_id,
        encryption_key=encryption_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        ),
        verification_key=verification_key,
    )
    private = PrivateIdentity(
        member_id=member_id,
        decryption_key=encryption_private.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        ),
        signing_key=signing_key,
    )
    return public, private


def _derive_key(shared_secret: bytes, aad: bytes) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=_INFO + aad
    ).derive(shared_secret)


def seal(recipient_public_key: bytes, plaintext: bytes, *, aad: bytes) -> bytes:
    """Seal one fixed-length client share to a committee member."""
    recipient = x25519.X25519PublicKey.from_public_bytes(recipient_public_key)
    ephemeral = x25519.X25519PrivateKey.generate()
    ephemeral_public = ephemeral.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    nonce = os.urandom(_NONCE_BYTES)
    key = _derive_key(ephemeral.exchange(recipient), aad)
    ciphertext = ChaCha20Poly1305(key).encrypt(nonce, plaintext, aad)
    return ephemeral_public + nonce + ciphertext


def open_envelope(private_key: bytes, envelope: bytes, *, aad: bytes) -> bytes:
    if len(envelope) < _EPHEMERAL_BYTES + _NONCE_BYTES + 16:
        raise ValueError("truncated encrypted envelope")
    private = x25519.X25519PrivateKey.from_private_bytes(private_key)
    ephemeral_public = x25519.X25519PublicKey.from_public_bytes(
        envelope[:_EPHEMERAL_BYTES]
    )
    nonce_start = _EPHEMERAL_BYTES
    ciphertext_start = nonce_start + _NONCE_BYTES
    nonce = envelope[nonce_start:ciphertext_start]
    key = _derive_key(private.exchange(ephemeral_public), aad)
    return ChaCha20Poly1305(key).decrypt(
        nonce, envelope[ciphertext_start:], aad
    )


def sign(signing_key: bytes, message: bytes) -> bytes:
    return ed25519.Ed25519PrivateKey.from_private_bytes(signing_key).sign(message)


def verify(verification_key: bytes, signature: bytes, message: bytes) -> None:
    ed25519.Ed25519PublicKey.from_public_bytes(verification_key).verify(
        signature, message
    )
