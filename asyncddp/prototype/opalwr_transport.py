"""Recipient-encrypted, signed seed delivery for the isolated OPALWR backend.

The server relays LWRSeedUpload objects, not plaintext seeds or seed shares.
Authenticated setup supplies the committee keys and sender verification keys.
The caller supplies the current, independently approved collection label.
Neither setup authentication nor the label-opening handshake is implemented
here. Receiving a private share is not permission to disclose an aggregate
share: input-set agreement and charge-before-opening remain committee duties.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import secrets
import struct
from threading import Lock
from types import MappingProxyType

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import x25519

from .crypto import PrivateIdentity, PublicIdentity, open_envelope, seal, sign, verify
from .opalwr import _integer
from .opalwr_sharing import LWRSeedSharing, PrimeFieldSharing, SeedShare
from .opalwr_seed_proof import (
    NativeSeedProofConfig, SeedProofEvidence, SeedProofStatement, prepare_seed_statement,
)


_ROLES = {"client": b"C", "noise": b"N"}
_SHARE_DOMAIN = b"asyncddp-opalwr-seed-share-v3"
_UPLOAD_DOMAIN = b"asyncddp-opalwr-seed-upload-v3"
_SETUP_DOMAIN = b"asyncddp-opalwr-share-setup-v2"
_ENVELOPE_OVERHEAD = 32 + 12 + 16  # Ephemeral X25519 key, nonce, AEAD tag.


def _uint64(value: int, name: str) -> int:
    value = _integer(value, name)
    if not 0 <= value < 1 << 64:
        raise ValueError(f"{name} must fit an unsigned 64-bit integer")
    return value


def _bytes(value: bytes, length: int, name: str) -> bytes:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be immutable bytes")
    if len(value) != length:
        raise ValueError(f"{name} must have {length} bytes")
    return value


def _sender(role: str, sender_id: int) -> tuple[str, int]:
    if not isinstance(role, str) or role not in _ROLES:
        raise ValueError("sender role must be 'client' or 'noise'")
    return role, _uint64(sender_id, "sender ID")


@dataclass(frozen=True, slots=True)
class LWRSeedUpload:
    """One signed protected input with encrypted shares in committee order.

    The collection label is a 32-byte instance identifier agreed before
    preparing this bundle; it is not the later completed-buffer digest.
    The 16-byte upload ID identifies this sender's individual submission.
    No private inclusion coin, seed, or plaintext share appears here.
    """

    collection_label: bytes
    setup_digest: bytes
    sender_role: str
    sender_id: int
    upload_id: bytes
    masked_input: tuple[int, ...]
    envelopes: tuple[bytes, ...]
    signature: bytes
    metadata_digest: bytes = bytes(32)
    seed_proof: SeedProofEvidence | None = None

    def __post_init__(self) -> None:
        _bytes(self.collection_label, 32, "collection label")
        _bytes(self.setup_digest, 32, "setup digest")
        _bytes(self.upload_id, 16, "upload ID")
        _bytes(self.metadata_digest, 32, "metadata digest")
        _, sender_id = _sender(self.sender_role, self.sender_id)
        vector = tuple(_uint64(value, "masked coordinate") for value in self.masked_input)
        envelopes = tuple(self.envelopes)
        if any(not isinstance(envelope, bytes) for envelope in envelopes):
            raise TypeError("encrypted envelopes must be immutable bytes")
        if not isinstance(self.signature, bytes) or len(self.signature) not in (0, 64):
            raise ValueError("signature must be empty during preparation or have 64 bytes")
        if self.seed_proof is not None and not isinstance(self.seed_proof, SeedProofEvidence):
            raise TypeError("seed proof must be checked immutable evidence")
        object.__setattr__(self, "sender_id", sender_id)
        object.__setattr__(self, "masked_input", vector)
        object.__setattr__(self, "envelopes", envelopes)


@dataclass(frozen=True, slots=True)
class InputSeedShares:
    """Private recipient shares of two independently shared input secrets.

    Only the LWR shares may be added across inputs. Each hash-mask seed must
    be reconstructed individually after the charged opening is authorized.
    This object never travels back to the server during input admission.
    """

    lwr: SeedShare = field(repr=False)
    hash_mask: SeedShare = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lwr, SeedShare) or not isinstance(self.hash_mask, SeedShare):
            raise TypeError("both input secrets require SeedShare objects")
        if (self.lwr.seed_modulus != self.hash_mask.seed_modulus
                or self.lwr.point != self.hash_mask.point or len(self.hash_mask.values) != 1):
            raise ValueError("input secrets must use the same field/recipient and one hash-mask coordinate")


@dataclass(frozen=True, slots=True)
class LWRShareTransport:
    """Prepare a signed bundle for a fixed sharing setup and pinned committee.

    Existing identities use IDs 0..m-1; seed shares use points 1..m.
    Recipient j therefore receives the share evaluated at point j+1.
    Each envelope binds the collection, setup, sender role/ID, upload ID,
    protocol metadata digest, recipient ID/point and recipient key. The signature additionally binds
    the exact masked input and every encrypted envelope in committee order.
    """

    sharing: LWRSeedSharing
    recipients: tuple[PublicIdentity, ...]
    second_mask: bool = False
    seed_proof_config: NativeSeedProofConfig | None = None
    _setup_digest: bytes = field(init=False, repr=False)
    _hash_sharing: PrimeFieldSharing | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sharing, LWRSeedSharing):
            raise TypeError("transport requires an LWRSeedSharing setup")
        if not isinstance(self.second_mask, bool):
            raise TypeError("second-mask configuration must be a boolean")
        recipients = tuple(self.recipients)
        if len(recipients) != self.sharing.committee_size:
            raise ValueError("committee keys must match the configured sharing size")
        for j, recipient in enumerate(recipients):
            if not isinstance(recipient, PublicIdentity):
                raise TypeError("provide pinned PublicIdentity objects")
            if _uint64(recipient.member_id, "recipient ID") != j:
                raise ValueError("committee identities must be ordered 0..m-1")
            _bytes(recipient.encryption_key, 32, "recipient encryption key")
            _bytes(recipient.verification_key, 32, "recipient verification key")
        if len({r.encryption_key for r in recipients}) != len(recipients):
            raise ValueError("committee encryption keys must be distinct")
        if len({r.verification_key for r in recipients}) != len(recipients):
            raise ValueError("committee verification keys must be distinct")
        object.__setattr__(self, "recipients", recipients)
        generator = self.sharing.generator
        if self.seed_proof_config is not None:
            config = self.seed_proof_config
            if (not isinstance(config, NativeSeedProofConfig) or not self.second_mask
                    or (config.spec.seed_modulus, config.spec.seed_dimension,
                        config.spec.threshold, config.spec.committee_size)
                    != (generator.seed_modulus, generator.seed_dimension,
                        self.sharing.threshold, self.sharing.committee_size)):
                raise ValueError("native proof configuration differs from the sharing setup")
        hash_sharing = (PrimeFieldSharing(generator.seed_modulus, 1, self.sharing.threshold,
                                         self.sharing.committee_size) if self.second_mask else None)
        object.__setattr__(self, "_hash_sharing", hash_sharing)
        digest = hashlib.sha256(_SETUP_DOMAIN)
        digest.update(bytes([self.second_mask]))
        digest.update(struct.pack(
            ">6Q", generator.seed_modulus, generator.mask_modulus,
            generator.seed_dimension, generator.output_dimension,
            self.sharing.threshold, self.sharing.committee_size,
        ))
        for row in generator.matrix:
            for value in row:
                digest.update(struct.pack(">Q", value))
        for recipient in recipients:
            digest.update(struct.pack(">Q", recipient.member_id))
            digest.update(recipient.encryption_key)
            digest.update(recipient.verification_key)
        if self.seed_proof_config is not None:
            digest.update(b"native-seed-proof-v1" + self.seed_proof_config.digest)
        object.__setattr__(self, "_setup_digest", digest.digest())

    @property
    def setup_digest(self) -> bytes:
        """Bind the generator, sharing parameters and ordered committee keys.

        This fingerprint is not a certificate. Codec, clipping, sampling,
        model history and budget policy checks belong to protocol admission.
        """
        return self._setup_digest

    @property
    def share_width(self) -> int:
        """Private envelope width fixed by setup, never by a relayed request."""
        return self.sharing.generator.seed_dimension + int(self.second_mask)

    def _input_context(self, upload: LWRSeedUpload) -> bytes:
        return (upload.collection_label + upload.setup_digest + _ROLES[upload.sender_role]
                + struct.pack(">Q", upload.sender_id) + upload.upload_id + upload.metadata_digest)

    def _share_context(self, upload: LWRSeedUpload, recipient_id: int) -> bytes:
        recipient = self.recipients[recipient_id]
        context = (_SHARE_DOMAIN + self._input_context(upload)
                + struct.pack(">QQ", recipient.member_id, recipient.member_id + 1)
                + recipient.encryption_key)
        if self.seed_proof_config is not None:
            public, masked = self.seed_proof_config.statement(upload)
            context += SeedProofStatement(self.seed_proof_config.spec, public, masked,
                                          upload.seed_proof.commitments).public_digest()
        return context

    def _check_input(self, vector: Sequence[int]) -> tuple[int, ...]:
        values = tuple(_uint64(value, "masked coordinate") for value in vector)
        generator = self.sharing.generator
        if len(values) != generator.output_dimension:
            raise ValueError("masked input dimension differs from the generator output")
        if any(value >= generator.mask_modulus for value in values):
            raise ValueError("masked coordinates must be canonical residues modulo p")
        return values

    def _check_upload(self, upload: LWRSeedUpload) -> None:
        if not isinstance(upload, LWRSeedUpload):
            raise TypeError("provide an LWRSeedUpload bundle")
        if upload.setup_digest != self.setup_digest:
            raise ValueError("seed upload belongs to another sharing setup")
        self._check_input(upload.masked_input)
        if (upload.seed_proof is not None) != (self.seed_proof_config is not None):
            raise ValueError("seed proof is missing or unapproved for this setup")
        if len(upload.envelopes) != len(self.recipients):
            raise ValueError("one encrypted share is required per configured recipient")
        plaintext_length = len(self._share_context(upload, 0)) + 16 + 8 * self.share_width
        if self.seed_proof_config is not None:
            plaintext_length += self.seed_proof_config.spec.key.opening_bits
        if any(len(envelope) != plaintext_length + _ENVELOPE_OVERHEAD for envelope in upload.envelopes):
            raise ValueError("encrypted seed shares must have the configured fixed length")

    def upload_digest(self, upload: LWRSeedUpload) -> bytes:
        """Hash every relayed field except the signature, using canonical bytes."""
        self._check_upload(upload)
        digest = hashlib.sha256(_UPLOAD_DOMAIN)
        digest.update(self._input_context(upload))
        digest.update(struct.pack(">Q", len(upload.masked_input)))
        for value in upload.masked_input:
            digest.update(struct.pack(">Q", value))
        digest.update(struct.pack(">Q", len(upload.envelopes)))
        for envelope in upload.envelopes:
            digest.update(struct.pack(">Q", len(envelope)))
            digest.update(envelope)
        if upload.seed_proof is not None:
            digest.update(b"native-seed-proof-v1" + upload.seed_proof.encoded())
        return digest.digest()

    def prepare(
        self, masked_input: Sequence[int], seed: Sequence[int], *,
        collection_label: bytes, sender_id: int, signing_key: bytes,
        sender_role: str = "client", upload_id: bytes | None = None,
        metadata_digest: bytes = bytes(32),
        second_mask_seed: int | None = None,
    ) -> LWRSeedUpload:
        """Share a private seed, encrypt to each recipient, and sign the bundle.

        The caller has already encoded and masked the input. This operation
        authenticates bytes; it does not prove honest sampling, clipping,
        or that the masked vector corresponds to this seed. An explicit
        upload ID is for existing submission identities/tests; ordinary
        calls generate a fresh OS-random 16-byte identifier.
        """
        vector = self._check_input(masked_input)
        _bytes(signing_key, 32, "sender signing key")
        upload = LWRSeedUpload(
            collection_label, self.setup_digest, sender_role, sender_id,
            secrets.token_bytes(16) if upload_id is None else upload_id,
            vector, (), b"", metadata_digest,
        )
        openings = None
        if self.seed_proof_config is not None:
            context, masked = self.seed_proof_config.statement(upload)
            statement, witness = prepare_seed_statement(
                self.seed_proof_config.spec, context, masked, seed, second_mask_seed)
            proof, _ = self.seed_proof_config.backend().prove(statement, witness)
            upload = replace(upload, seed_proof=SeedProofEvidence(statement.commitments, proof))
            shares = tuple(SeedShare(self.sharing.generator.seed_modulus, point, values)
                           for point, values in enumerate(witness.shares, 1))
            openings, hash_shares = witness.openings, None
        elif self._hash_sharing is not None:
            shares = self.sharing.split(seed)
            if second_mask_seed is None:
                raise ValueError("this setup requires an independent second-mask seed")
            hash_shares = self._hash_sharing.split((second_mask_seed,))
        else:
            shares = self.sharing.split(seed)
            if second_mask_seed is not None:
                raise ValueError("a one-mask setup cannot deliver a second-mask seed")
            hash_shares = None
        envelopes = []
        for recipient, share in zip(self.recipients, shares, strict=True):
            aad = self._share_context(upload, recipient.member_id)
            # Context is both AEAD associated data and inside the encrypted
            # auxiliary, so decoding checks the exact expected instance.
            values = share.values
            if hash_shares is not None:
                values += hash_shares[recipient.member_id].values
            plaintext = aad + struct.pack(">QQ", share.seed_modulus, self.share_width)
            plaintext += b"".join(struct.pack(">Q", value) for value in values)
            if openings is not None:
                plaintext += bytes(openings[recipient.member_id])
            envelopes.append(seal(recipient.encryption_key, plaintext, aad=aad))
        upload = replace(upload, envelopes=tuple(envelopes))
        return replace(upload, signature=sign(signing_key, self.upload_digest(upload)))


class LWRShareReceiver:
    """One recipient's private delivery checks and in-memory admission IDs.

    Sender keys must come from authenticated setup, not the relayed packet.
    An ID is recorded only after signature, decryption and payload checks.
    Repeated (role, sender ID, upload ID) is rejected, including across labels.
    Keep the returned share for same-proposal retries; do not admit it twice.
    This local admission record is NOT the committed ledger's consumed set,
    and it neither charges a client nor authorizes releasing an opening share.
    No reset, crash recovery, input-set agreement or active OPA validation is
    supplied by this isolated module.
    """

    def __init__(
        self, transport: LWRShareTransport, identity: PrivateIdentity,
        trusted_senders: Mapping[tuple[str, int], bytes],
    ) -> None:
        if not isinstance(transport, LWRShareTransport) or not isinstance(identity, PrivateIdentity):
            raise TypeError("receiver requires a transport setup and private identity")
        member_id = _uint64(identity.member_id, "recipient ID")
        if member_id >= len(transport.recipients):
            raise ValueError("recipient is not in the configured committee")
        key = _bytes(identity.decryption_key, 32, "recipient decryption key")
        derived_public = x25519.X25519PrivateKey.from_private_bytes(key).public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw,
        )
        if derived_public != transport.recipients[member_id].encryption_key:
            raise ValueError("recipient private key does not match the pinned public key")
        registry = {_sender(*sender): _bytes(vk, 32, "sender verification key")
                    for sender, vk in trusted_senders.items()}
        self._transport = transport
        self._identity = identity
        self._senders = MappingProxyType(registry)
        self._accepted: set[tuple[str, int, bytes]] = set()
        self._lock = Lock()

    def receive(self, upload: LWRSeedUpload, *, collection_label: bytes) -> SeedShare | InputSeedShares:
        """Authenticate/decrypt one delivery under the locally approved label.

        Returns only this recipient's private seed share. It must not be
        relayed back to the server as an individual client's opening share.
        Authentication failures do not insert IDs into the admission record.
        Concurrent duplicate deliveries result in at most one admission.
        """
        _bytes(collection_label, 32, "locally approved collection label")
        self._transport._check_upload(upload)
        if upload.collection_label != collection_label:
            raise ValueError("seed upload is not for the locally approved collection label")
        vk = self._senders.get((upload.sender_role, upload.sender_id))
        if vk is None or len(upload.signature) != 64:
            raise ValueError("seed upload sender is not authenticated")
        try:
            verify(vk, upload.signature, self._transport.upload_digest(upload))
        except (InvalidSignature, ValueError):
            raise ValueError("seed upload signature rejected") from None
        aad = self._transport._share_context(upload, self._identity.member_id)
        try:
            plaintext = open_envelope(
                self._identity.decryption_key, upload.envelopes[self._identity.member_id], aad=aad,
            )
        except (InvalidTag, ValueError):
            raise ValueError("encrypted seed share rejected") from None
        q = self._transport.sharing.generator.seed_modulus
        k = self._transport.sharing.generator.seed_dimension
        width = self._transport.share_width
        extra = (self._transport.seed_proof_config.spec.key.opening_bits
                 if self._transport.seed_proof_config is not None else 0)
        if len(plaintext) != len(aad) + 16 + 8 * width + extra or plaintext[:len(aad)] != aad:
            raise ValueError("seed share payload has invalid length or context")
        if struct.unpack_from(">QQ", plaintext, len(aad)) != (q, width):
            raise ValueError("seed share payload has invalid field or dimension")
        end = len(aad) + 16 + 8 * width
        values = tuple(value[0] for value in struct.iter_unpack(">Q", plaintext[len(aad) + 16:end]))
        config = self._transport.seed_proof_config
        if config is not None:
            config.spec.key.check_opening(upload.seed_proof.commitments[self._identity.member_id],
                                          values, tuple(plaintext[end:]))
            context, masked = config.statement(upload)
            statement = SeedProofStatement(config.spec, context, masked, upload.seed_proof.commitments)
            outcome = config.backend().verify(statement, upload.seed_proof.proof)
            if not outcome["accepted"]:
                raise ValueError("native seed-sharing proof rejected: " + outcome["reason"])
        point = self._identity.member_id + 1
        # Construct/validate both before reserving the upload ID. The one-mask
        # teaching transport remains separate and cannot downgrade this mode.
        share = (InputSeedShares(SeedShare(q, point, values[:k]), SeedShare(q, point, values[k:]))
                 if self._transport.second_mask else SeedShare(q, point, values))
        identifier = (upload.sender_role, upload.sender_id, upload.upload_id)
        with self._lock:
            if identifier in self._accepted:
                raise ValueError("seed upload ID was already admitted by this recipient")
            self._accepted.add(identifier)
        return share
