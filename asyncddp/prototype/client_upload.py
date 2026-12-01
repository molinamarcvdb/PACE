"""Client-side preparation of an authenticated, round-independent upload.

The server relays the resulting immutable bundle. Committee verification and
one-use receipt enforcement are separate control-plane steps.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
import secrets
import struct
from typing import Any

import numpy as np

from .crypto import (
    PublicIdentity,
    generate_signing_keypair,
    roster_digest,
    seal,
    sign,
    verify,
)
from .shamir import PRIME, share_vector


_UPLOAD_ID_BYTES = 16
_SHARE_HEADER = struct.Struct(">I")


class _SystemRNG:
    """OS-backed randomness for the client's private coin and mask shares."""

    def random(self) -> float:
        return secrets.randbits(53) / (1 << 53)

    def integers(
        self,
        low: int,
        high: int,
        *,
        size: int | tuple[int, ...],
        dtype: type[np.int64],
    ) -> np.ndarray:
        shape = (size,) if isinstance(size, int) else size
        span = high - low
        if span <= 0 or span > 1 << 32:
            raise ValueError("random integer span must be in (0, 2**32]")
        count = math.prod(shape)
        values = np.empty(count, dtype=dtype)
        # Rejection avoids modulo bias; OS-backed bytes give a CSPRNG stream
        # without one Python call per mask/Shamir coordinate.
        limit = (1 << 32) - ((1 << 32) % span)
        filled = 0
        while filled < count:
            words = np.frombuffer(
                secrets.token_bytes(4 * (count - filled + 16)), dtype=np.uint32
            )
            accepted = words[words < limit][: count - filled]
            taken = len(accepted)
            values[filled : filled + taken] = low + accepted.astype(np.int64) % span
            filled += taken
        return values.reshape(shape)


def client_share_aad(upload_id: bytes, client_id: int, member_id: int) -> bytes:
    if len(upload_id) != _UPLOAD_ID_BYTES:
        raise ValueError("upload ID must have 16 bytes")
    return b"asyncddp-client-share-v1" + upload_id + struct.pack(
        ">QQ", client_id, member_id
    )


@dataclass(frozen=True)
class ClientRoster:
    public_identities: tuple[PublicIdentity, ...]
    threshold: int
    sampling_probability: float
    setup_signature: bytes

    @property
    def digest(self) -> bytes:
        return roster_digest(
            self.public_identities, self.threshold, self.sampling_probability
        )

    def verify(self, trusted_setup_verification_key: bytes) -> None:
        verify(trusted_setup_verification_key, self.setup_signature, self.digest)
        if any(
            identity.member_id != index
            for index, identity in enumerate(self.public_identities)
        ):
            raise ValueError("committee roster has missing or repeated members")
        if not 1 <= self.threshold <= len(self.public_identities):
            raise ValueError("committee roster has invalid threshold")
        if not 0.0 <= self.sampling_probability <= 1.0:
            raise ValueError("committee roster has invalid sampling probability")


@dataclass(frozen=True)
class ClientUpload:
    client_id: int
    upload_id: bytes
    model_version: int
    model_digest: bytes
    roster_digest: bytes
    sampling_probability: float
    masked_update: bytes
    envelopes: tuple[bytes, ...]
    signature: bytes


def _digest_part(digest: Any, value: bytes) -> None:
    digest.update(struct.pack(">Q", len(value)))
    digest.update(value)


def client_upload_digest(upload: ClientUpload) -> bytes:
    """Bind every submitted byte, in a fixed roster order, without the coin."""
    if upload.client_id < 0 or upload.model_version < 0:
        raise ValueError("client ID and model version must be nonnegative")
    if len(upload.upload_id) != _UPLOAD_ID_BYTES:
        raise ValueError("upload ID must have 16 bytes")
    if len(upload.model_digest) != 32 or len(upload.roster_digest) != 32:
        raise ValueError("model and roster digests must have 32 bytes")
    digest = hashlib.sha256()
    digest.update(b"asyncddp-client-upload-v1")
    digest.update(struct.pack(">QQ", upload.client_id, upload.model_version))
    digest.update(upload.upload_id)
    digest.update(upload.model_digest)
    digest.update(upload.roster_digest)
    digest.update(struct.pack(">d", upload.sampling_probability))
    _digest_part(digest, upload.masked_update)
    digest.update(struct.pack(">Q", len(upload.envelopes)))
    for envelope in upload.envelopes:
        _digest_part(digest, envelope)
    return digest.digest()


@dataclass(frozen=True)
class ClientSigner:
    client_id: int
    verification_key: bytes
    signing_key: bytes

    @classmethod
    def generate(cls, client_id: int) -> "ClientSigner":
        if client_id < 0:
            raise ValueError("client ID must be nonnegative")
        verification_key, signing_key = generate_signing_keypair()
        return cls(client_id, verification_key, signing_key)

    def prepare_upload(
        self,
        update: np.ndarray,
        *,
        roster: ClientRoster,
        trusted_setup_verification_key: bytes,
        model_version: int,
        model_digest: bytes,
        rng: np.random.Generator | None = None,
    ) -> ClientUpload:
        """Draw a private coin and sign one upload, without an aggregation ID."""
        roster.verify(trusted_setup_verification_key)
        vector = np.asarray(update)
        if (
            vector.ndim != 1
            or vector.size == 0
            or not np.issubdtype(vector.dtype, np.integer)
        ):
            raise ValueError("client update must be a nonempty integer vector")
        vector = vector.astype(np.int64, copy=False)
        if np.any(vector <= -(PRIME // 2)) or np.any(vector >= PRIME // 2):
            raise ValueError("client update exceeds the prototype field range")
        if model_version < 0 or len(model_digest) != 32:
            raise ValueError("invalid model metadata")

        # A caller may inject a deterministic generator for tests only.
        rng = rng if rng is not None else _SystemRNG()
        selected = rng.random() < roster.sampling_probability
        effective = vector if selected else np.zeros_like(vector)
        mask = rng.integers(0, PRIME, size=vector.size, dtype=np.int64)
        masked_update = ((effective % PRIME + mask) % PRIME).astype(">i8").tobytes()
        shares = share_vector(
            mask,
            threshold=roster.threshold,
            n_shares=len(roster.public_identities),
            rng=rng,
        )
        upload_id = secrets.token_bytes(_UPLOAD_ID_BYTES)
        envelopes = tuple(
            seal(
                member.encryption_key,
                _SHARE_HEADER.pack(share.size)
                + np.asarray(share, dtype=">i8").tobytes(order="C"),
                aad=client_share_aad(upload_id, self.client_id, member.member_id),
            )
            for member, share in zip(roster.public_identities, shares, strict=True)
        )
        unsigned = ClientUpload(
            client_id=self.client_id,
            upload_id=upload_id,
            model_version=model_version,
            model_digest=model_digest,
            roster_digest=roster.digest,
            sampling_probability=roster.sampling_probability,
            masked_update=masked_update,
            envelopes=envelopes,
            signature=b"",
        )
        return replace(
            unsigned,
            signature=sign(self.signing_key, client_upload_digest(unsigned)),
        )

    def prepare_lwr_upload(
        self, update, *, setup, collection, trusted_setup_verification_key,
        model_version: int, model_digest: bytes,
    ):
        """Protect and sign a fresh input for one certified LWR collection.

        Uses OS-backed sampling, seed, padding and sharing randomness. Public
        setup and collection certificates are verified before input preparation.
        """
        from .opalwr_backend import prepare_client_upload
        return prepare_client_upload(self, update, setup=setup, collection=collection,
                                     trusted_setup_verification_key=trusted_setup_verification_key,
                                     model_version=model_version, model_digest=model_digest)
