"""LWR reference data plane attached to PACE's certified-release control plane.

Both masks use independently shared secrets. An opt-in native LaZer
configuration enforces seed-sharing proofs and recipient commitment checks.
The unconfigured reference remains a separate no-proof path. Keys, fixed arithmetic parameters
and client registry are authenticated at setup. Collection and buffer votes
are signed before noise preparation; aggregate seed responses still require
the existing prepare/commit/open gates. Python arithmetic is variable-time.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import secrets
import struct
from typing import Mapping, Sequence

import numpy as np

from ..noise import sample_discrete_gaussian_ints
from .client_upload import ClientRoster, ClientSigner
from .crypto import PrivateIdentity, PublicIdentity, sign, verify
from .opalwr import LWRCodec, LWRMaskGenerator, _integer
from .opalwr_masks import HashMaskGenerator
from .opalwr_sharing import LWRSeedSharing
from .opalwr_transport import InputSeedShares, LWRSeedUpload, LWRShareReceiver, LWRShareTransport
from .opalwr_seed_proof import NativeSeedProofConfig


def pack_vector(values: Sequence[int]) -> bytes:
    return b"".join(struct.pack(">Q", _integer(value, "wire coordinate")) for value in values)


def unpack_vector(data: bytes, dimension: int, modulus: int) -> tuple[int, ...]:
    if not isinstance(data, bytes) or len(data) != dimension * 8:
        raise ValueError("LWR vector has the wrong fixed dimension")
    values = tuple(value[0] for value in struct.iter_unpack(">Q", data))
    if any(value >= modulus for value in values):
        raise ValueError("LWR vector is not canonical for its configured modulus")
    return values


def sum_masked(vectors: Sequence[Sequence[int]], modulus: int) -> tuple[int, ...]:
    if not vectors or any(len(row) != len(vectors[0]) for row in vectors):
        raise ValueError("masked inputs must be nonempty and have equal dimensions")
    # Exact Python sums, not int64 accumulation of large field residues.
    return tuple(sum(row[j] for row in vectors) % modulus for j in range(len(vectors[0])))


@dataclass(frozen=True, slots=True)
class LWRBackend:
    generator: LWRMaskGenerator
    codec: LWRCodec
    seed_proof_config: NativeSeedProofConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.generator, LWRMaskGenerator) or not isinstance(self.codec, LWRCodec):
            raise TypeError("LWR backend requires a generator and codec")
        if self.generator.mask_modulus != self.codec.mask_modulus:
            raise ValueError("generator and codec must use the same mask modulus p")
        if self.codec.application_modulus >= 1 << 63:
            raise ValueError("signed NumPy results require application modulus below 2**63")
        if self.generator.seed_modulus >= 1 << 64:
            raise ValueError("LWR reference sharing requires q below 2**64")
        if self.seed_proof_config is not None and (
            not isinstance(self.seed_proof_config, NativeSeedProofConfig)
            or self.seed_proof_config.spec.seed_modulus != self.generator.seed_modulus
            or self.seed_proof_config.spec.seed_dimension != self.generator.seed_dimension
        ):
            raise ValueError("native seed-proof configuration differs from LWR parameters")

    @property
    def digest(self) -> bytes:
        g, c = self.generator, self.codec
        digest = hashlib.sha256(
            b"pace-lwr-wrapped-two-mask-backend-shake256-v3" + struct.pack(
                ">7Q", g.seed_modulus, g.mask_modulus, g.seed_dimension,
                g.output_dimension, c.application_modulus, c.max_inputs, c.padding_range,
            ) + b"".join(pack_vector(row) for row in g.matrix)
        )
        if self.seed_proof_config is not None:
            digest.update(b"native-seed-proof-v1" + self.seed_proof_config.digest)
        return digest.digest()

    def transport(self, roster: Sequence[PublicIdentity], threshold: int) -> LWRShareTransport:
        return LWRShareTransport(LWRSeedSharing(self.generator, threshold, len(roster)),
                                 tuple(roster), second_mask=True,
                                 seed_proof_config=self.seed_proof_config)

    @property
    def hash_mask(self) -> HashMaskGenerator:
        g = self.generator
        return HashMaskGenerator(g.seed_modulus, g.mask_modulus, g.output_dimension)

    def protect(self, values: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        if len(values) != self.generator.output_dimension:
            raise ValueError("input dimension differs from the fixed LWR setup")
        seed = self.generator.sample_seed()
        hash_seed = self.hash_mask.sample_seed()
        masked = tuple((u + r + h) % self.generator.mask_modulus
                       for u, r, h in zip(self.codec.encode(values), self.generator.expand(seed),
                                           self.hash_mask.expand(hash_seed), strict=True))
        return masked, seed, hash_seed

    def decode(self, masked_sum: bytes, seed: Sequence[int], input_count: int,
               *, second_mask_seeds: Sequence[int]) -> np.ndarray:
        input_count = _integer(input_count, "certified input count")
        hash_seeds = tuple(second_mask_seeds)
        if not 1 <= input_count <= self.codec.max_inputs or len(hash_seeds) != input_count:
            raise ValueError("opening requires one second-mask seed per certified input")
        masked = unpack_vector(masked_sum, self.generator.output_dimension, self.generator.mask_modulus)
        # H is not homomorphic: remove H(xi_1)+...+H(xi_N), not H(sum xi_i).
        hashes = [self.hash_mask.expand(value) for value in hash_seeds]
        opened = tuple((v - r - sum(h[j] for h in hashes)) % self.generator.mask_modulus
                       for j, (v, r) in enumerate(zip(masked, self.generator.expand(seed), strict=True)))
        residues = self.codec.decode(opened, input_count=input_count)
        modulus = self.codec.application_modulus
        return np.asarray([v if v <= modulus // 2 else v - modulus for v in residues], dtype=np.int64)


def setup_message(roster_digest: bytes, backend: LWRBackend) -> bytes:
    return b"pace-lwr-authenticated-setup-v1" + roster_digest + backend.digest


def collection_message(round_id: int, label: bytes, predecessor: bytes, setup_digest: bytes) -> bytes:
    if any(not isinstance(value, bytes) or len(value) != 32 for value in (label, predecessor, setup_digest)):
        raise ValueError("collection digests must have 32 bytes")
    return b"pace-lwr-collection-v1" + struct.pack(">Q", round_id) + label + predecessor + setup_digest


def check_votes(votes, message, roster, allowed_ids, threshold):
    seen = set()
    for member_id, signature in votes:
        if member_id not in allowed_ids or member_id in seen:
            raise ValueError("certificate has an invalid or repeated signer")
        seen.add(member_id)
        verify(roster[member_id].verification_key, signature, message)
    if len(seen) < threshold:
        raise ValueError("certificate has no quorum")


@dataclass(frozen=True, slots=True)
class LWRCollection:
    round_id: int
    label: bytes
    predecessor_digest: bytes
    setup_digest: bytes
    votes: tuple[tuple[int, bytes], ...]

    def __post_init__(self):
        round_id = _integer(self.round_id, "collection round")
        if not 0 <= round_id < 1 << 64:
            raise ValueError("collection round must fit uint64")
        collection_message(round_id, self.label, self.predecessor_digest, self.setup_digest)
        votes = tuple((_integer(member, "collection voter"), signature) for member, signature in self.votes)
        if any(member < 0 or not isinstance(signature, bytes) or len(signature) != 64 for member, signature in votes):
            raise ValueError("invalid collection vote encoding")
        object.__setattr__(self, "round_id", round_id)
        object.__setattr__(self, "votes", votes)

    @property
    def message(self) -> bytes:
        return collection_message(self.round_id, self.label, self.predecessor_digest, self.setup_digest)


@dataclass(frozen=True, slots=True)
class LWRClientSetup:
    roster: ClientRoster
    backend: LWRBackend
    setup_signature: bytes

    @property
    def digest(self) -> bytes:
        return hashlib.sha256(setup_message(self.roster.digest, self.backend)).digest()

    def verify(self, trusted_setup_verification_key: bytes) -> None:
        self.roster.verify(trusted_setup_verification_key)
        verify(trusted_setup_verification_key, self.setup_signature,
               setup_message(self.roster.digest, self.backend))

    def check_collection(self, collection: LWRCollection) -> None:
        if not isinstance(collection, LWRCollection) or collection.setup_digest != self.digest:
            raise ValueError("collection uses another authenticated LWR setup")
        expected = hashlib.sha256(b"pace-lwr-label-v1" + collection.predecessor_digest
                                  + self.digest + struct.pack(">Q", collection.round_id)).digest()
        if collection.label != expected:
            raise ValueError("collection label differs from its certified context")
        check_votes(collection.votes, collection.message, self.roster.public_identities,
                    set(range(len(self.roster.public_identities))), self.roster.threshold)


def client_metadata(version: int, digest: bytes, roster_digest: bytes, probability: float) -> bytes:
    version = _integer(version, "model version")
    if not 0 <= version < 1 << 64 or not isinstance(digest, bytes) or len(digest) != 32:
        raise ValueError("invalid client model metadata")
    if not 0 <= probability <= 1:
        raise ValueError("invalid client sampling probability")
    return hashlib.sha256(b"pace-lwr-client-metadata-v1" + struct.pack(">Qd", version, probability)
                          + digest + roster_digest).digest()


@dataclass(frozen=True, slots=True)
class LWRClientUpload:
    protected_input: LWRSeedUpload
    model_version: int
    model_digest: bytes
    roster_digest: bytes
    sampling_probability: float

    def __post_init__(self):
        if not isinstance(self.protected_input, LWRSeedUpload):
            raise TypeError("client upload requires an LWRSeedUpload")
        if not isinstance(self.roster_digest, bytes) or len(self.roster_digest) != 32:
            raise ValueError("client roster digest must have 32 bytes")
        client_metadata(self.model_version, self.model_digest, self.roster_digest, self.sampling_probability)

    @property
    def client_id(self):
        return self.protected_input.sender_id

    @property
    def upload_id(self):
        return self.protected_input.upload_id


def prepare_client_upload(
    signer: ClientSigner, update: Sequence[int], *, setup: LWRClientSetup,
    collection: LWRCollection, trusted_setup_verification_key: bytes,
    model_version: int, model_digest: bytes,
) -> LWRClientUpload:
    setup.verify(trusted_setup_verification_key)
    setup.check_collection(collection)
    values = tuple(_integer(value, "client coordinate") for value in update)
    metadata = client_metadata(model_version, model_digest, setup.roster.digest, setup.roster.sampling_probability)
    selected = secrets.randbits(53) / (1 << 53) < setup.roster.sampling_probability
    masked, seed, hash_seed = setup.backend.protect(values if selected else (0,) * len(values))
    transport = setup.backend.transport(setup.roster.public_identities, setup.roster.threshold)
    protected = transport.prepare(masked, seed, collection_label=collection.label,
                                  sender_id=signer.client_id, signing_key=signer.signing_key,
                                  metadata_digest=metadata, second_mask_seed=hash_seed)
    return LWRClientUpload(protected, model_version, model_digest, setup.roster.digest,
                           setup.roster.sampling_probability)


def batch_digest(uploads: Sequence[LWRSeedUpload], transport: LWRShareTransport) -> bytes:
    digests = [transport.upload_digest(upload) for upload in uploads]
    return hashlib.sha256(b"client-batch-v1" + struct.pack(">Q", len(digests)) + b"".join(digests)).digest()


def noise_metadata(round_id: int, points: Sequence[int], noise_std: float, threshold: int) -> bytes:
    return hashlib.sha256(b"pace-lwr-noise-metadata-v1" + struct.pack(">QdQ", round_id, noise_std, threshold)
                          + pack_vector(points)).digest()


class LWRWorker:
    """Private data-plane state owned by one existing committee worker process."""

    def __init__(self, setup: LWRClientSetup, identity: PrivateIdentity, keys: Mapping[int, bytes],
                 *, max_charges: int, max_corrupt_members: int, noise_std: float):
        self.setup, self.identity = setup, identity
        self.backend, self.threshold = setup.backend, setup.roster.threshold
        self.transport = self.backend.transport(setup.roster.public_identities, self.threshold)
        self.keys = dict(keys)
        self.registry = {("client", i): vk for i, vk in self.keys.items()}
        self.registry.update({("noise", p.member_id): p.verification_key for p in setup.roster.public_identities})
        self.max_charges, self.max_corrupt_members, self.noise_std = max_charges, max_corrupt_members, noise_std
        self.reset()

    def reset(self):
        self.receiver = LWRShareReceiver(self.transport, self.identity, self.registry)
        self.accepted = {}
        self.collection = None
        self.buffer = None
        self.noise = None

    def open_collection(self, round_id: int, predecessor: bytes) -> LWRCollection:
        label = hashlib.sha256(b"pace-lwr-label-v1" + predecessor + self.setup.digest
                               + struct.pack(">Q", round_id)).digest()
        candidate = LWRCollection(round_id, label, predecessor, self.setup.digest, ())
        if self.collection is not None and self.collection != candidate:
            raise ValueError("another collection already locks this predecessor state")
        self.collection = candidate
        return LWRCollection(round_id, label, predecessor, self.setup.digest,
                             ((self.identity.member_id, sign(self.identity.signing_key, candidate.message)),))

    def _live_points(self, request):
        points = tuple(request["live_points"])
        size = len(self.setup.roster.public_identities)
        if (points != tuple(sorted(set(points))) or self.identity.member_id + 1 not in points
                or any(not isinstance(p, int) or not 1 <= p <= size for p in points)
                or 3 * (self.max_corrupt_members + size - len(points)) >= size
                or len(points) < self.threshold + self.max_corrupt_members):
            raise ValueError("LWR live set cannot certify the configured honest-share floor")
        return points

    def _context(self, request, predecessor):
        if (self.collection is None or self.collection.round_id != request["round_id"]
                or self.collection.predecessor_digest != predecessor
                or self.collection.label != request["collection_label"]):
            raise ValueError("LWR request is not for the locally open collection")
        if (request.get("mode", "full_privatiser") != "full_privatiser"
                or request["dimension"] != self.backend.generator.output_dimension
                or request["threshold"] != self.threshold or request["h_min"] != self.threshold
                or request["sampling_probability"] != self.setup.roster.sampling_probability
                or request["noise_std"] != self.noise_std):
            raise ValueError("LWR request differs from the configured fixed policy")
        return self._live_points(request)

    def _admit(self, upload):
        key = (upload.sender_role, upload.sender_id, upload.upload_id)
        digest = self.transport.upload_digest(upload)
        if key in self.accepted:
            previous_digest, share = self.accepted[key]
            if previous_digest != digest:
                raise ValueError("an admitted upload ID was changed")
            return share
        share = self.receiver.receive(upload, collection_label=self.collection.label)
        if not isinstance(share, InputSeedShares):
            raise ValueError("the committee requires both private input secrets")
        self.accepted[key] = (digest, share)
        return share

    def prepare_buffer(self, request, predecessor, counts, consumed):
        points = self._context(request, predecessor)
        uploads = tuple(request["client_uploads"])
        ids = tuple(request["eligible_ids"])
        if not ids or ids != tuple(sorted(set(ids))) or len(uploads) != len(ids):
            raise ValueError("LWR buffer must contain distinct sorted eligible clients")
        if len(ids) + len(points) > self.backend.codec.max_inputs:
            raise ValueError("client and noise inputs exceed the fixed LWR codec count")
        protected = []
        for client_id, upload in zip(ids, uploads):
            if not isinstance(upload, LWRClientUpload):
                raise ValueError("LWR buffer requires signed LWR client uploads")
            item = upload.protected_input
            if (item.sender_role != "client" or upload.client_id != client_id
                    or upload.roster_digest != self.setup.roster.digest
                    or upload.sampling_probability != self.setup.roster.sampling_probability
                    or item.collection_label != self.collection.label
                    or item.metadata_digest != client_metadata(upload.model_version, upload.model_digest,
                                                               upload.roster_digest, upload.sampling_probability)):
                raise ValueError("LWR signed client metadata differs from the buffer")
            if (client_id, upload.upload_id) in consumed or counts.get(client_id, 0) >= self.max_charges:
                raise ValueError("privacy cap or consumed upload rejects LWR client")
            key = self.keys.get(client_id)
            if key is None:
                raise ValueError("LWR client has no registered key")
            verify(key, item.signature, self.transport.upload_digest(item))
            protected.append(item)
        digest = batch_digest(protected, self.transport)
        message = hashlib.sha256(b"pace-lwr-buffer-v1" + self.collection.message + digest + pack_vector(points)).digest()
        if self.buffer is not None and self.buffer["message"] != message:
            raise ValueError("another client buffer already locks this collection")
        # Validate the entire public batch before admitting any private share.
        shares = tuple(self._admit(item) for item in protected)
        self.buffer = {"message": message, "client_batch_digest": digest, "ids": ids,
                       "uploads": uploads, "points": points, "shares": shares}
        return {"buffer_digest": message, "signature": sign(self.identity.signing_key, message)}

    def prepare_noise(self, request, predecessor):
        points = self._context(request, predecessor)
        if self.buffer is None or self.buffer["points"] != points:
            raise ValueError("certify the client buffer before preparing LWR noise")
        check_votes(request["buffer_certificate"], self.buffer["message"], self.setup.roster.public_identities,
                    {p - 1 for p in points}, self.threshold)
        if self.noise is None:
            values = sample_discrete_gaussian_ints(Fraction(self.noise_std) ** 2 / self.threshold,
                                                  self.backend.generator.output_dimension)
            masked, seed, hash_seed = self.backend.protect(values)
            self.noise = self.transport.prepare(
                masked, seed, collection_label=self.collection.label, sender_id=self.identity.member_id,
                sender_role="noise", signing_key=self.identity.signing_key,
                metadata_digest=noise_metadata(self.collection.round_id, points, self.noise_std, self.threshold),
                second_mask_seed=hash_seed,
            )
        return self.noise

    def prepare_inputs(self, request, predecessor, counts, consumed):
        self.prepare_buffer(request, predecessor, counts, consumed)
        points = self.buffer["points"]
        if self.noise is None:
            raise ValueError("own protected LWR noise input is missing")
        noise = tuple(request["noise_inputs"])
        if tuple(item.sender_id for item in noise) != tuple(p - 1 for p in points):
            raise ValueError("LWR protected noise batch differs from the certified live set")
        metadata = noise_metadata(self.collection.round_id, points, self.noise_std, self.threshold)
        for item in noise:
            if item.sender_role != "noise" or item.metadata_digest != metadata or item.collection_label != self.collection.label:
                raise ValueError("LWR protected noise metadata differs from the fixed policy")
            verify(self.setup.roster.public_identities[item.sender_id].verification_key,
                   item.signature, self.transport.upload_digest(item))
            if item.sender_id == self.identity.member_id and item != self.noise:
                raise ValueError("own protected LWR noise input was replaced")
        client_inputs = tuple(upload.protected_input for upload in self.buffer["uploads"])
        expected = pack_vector(sum_masked([item.masked_input for item in (*client_inputs, *noise)],
                                          self.backend.generator.mask_modulus))
        if request["masked_sum"] != expected:
            raise ValueError("server masked sum differs from signed LWR inputs")
        shares = (*self.buffer["shares"], *(self._admit(item) for item in noise))
        combined = self.transport.sharing.aggregate(share.lwr for share in shares)
        # Fixed canonical order: sorted clients, then sorted noise senders.
        # Never disclose an individual LWR seed share, even after the charge.
        opening = combined.values + tuple(share.hash_mask.values[0] for share in shares)
        return {"aggregate_share": pack_vector(opening),
                "client_batch_digest": self.buffer["client_batch_digest"],
                "noise_batch_digest": hashlib.sha256(b"noise-batch-v1" + b"".join(
                    self.transport.upload_digest(item) for item in noise)).digest(),
                "upload_keys": tuple((upload.client_id, upload.upload_id) for upload in self.buffer["uploads"]),
                "input_count": len(client_inputs) + len(noise)}

    def finish_collection(self):
        self.collection = self.buffer = self.noise = None
        self.accepted.clear()
        # Keep only receiver admission IDs across collections. Private input
        # shares are needed for precommit retries, not after the charged commit.
