"""Real-process prototype of the protected release path.

The default data plane follows OPA's vector-mask "first attempt": each client sends a
masked update to the server and one authenticated encrypted Shamir share of
its vector mask to each committee member. Committee members sum mask shares,
and the server reconstructs only the aggregate mask. An opt-in LWR reference
backend instead shares short seeds and uses an integer rounding codec, with
optional native seed-sharing proofs and recipient commitment verification.
These functional reference parameters have no deployment-security certification.

The control plane adds the paper's contribution: a replicated per-client
ledger, quorum signatures over one deterministic successor state, protected
distributed noise, and commit-before-release semantics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import hashlib
import math
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
import queue
import secrets
import struct
import time
import uuid
from typing import Any, Mapping, Sequence

import numpy as np

from ..noise import sample_discrete_gaussian_ints

from .crypto import (
    PublicIdentity,
    generate_identity,
    generate_signing_keypair,
    open_envelope,
    roster_digest,
    seal,
    sign,
    verify,
)
from .client_upload import (
    ClientRoster,
    ClientUpload,
    _SystemRNG,
    client_share_aad,
    client_upload_digest,
)
from .opalwr_backend import (
    LWRBackend, LWRClientSetup, LWRClientUpload, LWRCollection, LWRWorker,
    pack_vector, unpack_vector, setup_message,
)
from .opalwr_sharing import PrimeFieldSharing, SeedShare
from .shamir import (
    PRIME,
    aggregate_vectors,
    decode_signed,
    reconstruct_consistent_vector,
    reconstruct_vector,
    share_vector,
)


MODE_PROTECTED_SUM = "protected_sum"
MODE_HIDDEN = "hidden_sampling"
MODE_FULL = "full_privatiser"
MODES = {MODE_PROTECTED_SUM, MODE_HIDDEN, MODE_FULL}

_ZERO_DIGEST = bytes(32)
_SHARE_HEADER = struct.Struct(">I")


class ReleaseAborted(RuntimeError):
    """Raised when the prototype refuses to reconstruct a release."""


class ReleaseDeliveryPending(RuntimeError):
    """Raised after commit when the same certified result must be redelivered."""


@dataclass(frozen=True)
class RoundMetrics:
    mode: str
    committee_size: int
    live_members: int
    threshold: int
    eligible_clients: int
    selected_clients: int | None
    dimension: int
    client_prepare_serial_ms: float
    client_prepare_mean_ms: float
    client_prepare_p95_ms: float
    committee_prepare_ms: float
    certification_ms: float
    reconstruction_ms: float
    opening_verification_ms: float
    opening_witness_bytes: int
    post_upload_ms: float
    harness_total_ms: float
    client_bytes_generated: int
    client_bytes_delivered: int
    client_bytes_to_server: int
    committee_bytes_to_server: int
    backend: str = "vector_mask"
    seed_dimension: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OpeningResponse:
    member_id: int
    aggregate_share: bytes
    signature: bytes


@dataclass(frozen=True)
class OpeningWitness:
    round_id: int
    frame_digest: bytes
    successor_digest: bytes
    masked_sum: bytes
    responses: tuple[OpeningResponse, ...]

    def byte_size(self) -> int:
        """Payload bytes, excluding the independently authenticated roster/frame."""
        return 8 + 32 + 32 + len(self.masked_sum) + sum(
            8 + len(response.aggregate_share) + len(response.signature)
            for response in self.responses
        )


@dataclass(frozen=True)
class RoundResult:
    aggregate: np.ndarray
    simulation_selected_client_ids: tuple[int, ...]
    frame_digest: bytes | None
    metrics: RoundMetrics
    opening_witness: OpeningWitness | None = None
    # Per-member queue-arrival times after each dispatch, for local benchmarking.
    # These are neither protocol messages nor network RTT measurements.
    phase_arrivals_ms: dict[str, dict[int, float]] = field(default_factory=dict)


def _noise_aad(round_id: int, sender_id: int, recipient_id: int) -> bytes:
    return b"asyncddp-noise-share-v1" + struct.pack(
        ">QQQ", round_id, sender_id, recipient_id
    )


def _noise_submission_digest(
    round_id: int,
    sender_id: int,
    live_points: Sequence[int],
    masked_noise: bytes,
    envelopes: Sequence[bytes],
) -> bytes:
    digest = hashlib.sha256()
    digest.update(b"noise-submission-v1")
    digest.update(struct.pack(">QQ", round_id, sender_id))
    digest.update(struct.pack(">Q", len(live_points)))
    for point in live_points:
        digest.update(struct.pack(">Q", point))
    digest.update(struct.pack(">Q", len(masked_noise)))
    digest.update(masked_noise)
    digest.update(struct.pack(">Q", len(envelopes)))
    for envelope in envelopes:
        digest.update(struct.pack(">Q", len(envelope)))
        digest.update(envelope)
    return digest.digest()


def _noise_batch_digest(submission_digests: Sequence[bytes]) -> bytes:
    return hashlib.sha256(b"noise-batch-v1" + b"".join(submission_digests)).digest()


def _client_batch_digest(upload_digests: Sequence[bytes]) -> bytes:
    if any(len(digest) != 32 for digest in upload_digests):
        raise ValueError("client upload digest must have 32 bytes")
    return hashlib.sha256(
        b"client-batch-v1"
        + struct.pack(">Q", len(upload_digests))
        + b"".join(upload_digests)
    ).digest()


def _masked_sum_digest(masked_sum: bytes) -> bytes:
    return hashlib.sha256(b"masked-sum-v1" + masked_sum).digest()


def _client_registry_digest(entries: Sequence[tuple[int, bytes]]) -> bytes:
    digest = hashlib.sha256()
    digest.update(b"client-key-registry-v1")
    digest.update(struct.pack(">Q", len(entries)))
    for client_id, verification_key in entries:
        digest.update(struct.pack(">Q", client_id))
        digest.update(verification_key)
    return digest.digest()


def _roster_ack_message(roster_digest: bytes, client_registry_digest: bytes) -> bytes:
    return b"committee-roster-ack-v2" + roster_digest + client_registry_digest


def _require_member_responses(
    responses: Sequence[Mapping[str, Any]], member_ids: Sequence[int], phase: str
) -> None:
    if (
        len(responses) != len(member_ids)
        or {int(response["member_id"]) for response in responses} != set(member_ids)
    ):
        raise ReleaseAborted(f"{phase} committee members are inconsistent")


def _commit_ack(frame_digest: bytes, successor_digest: bytes) -> bytes:
    return hashlib.sha256(
        b"commit-v2" + frame_digest + successor_digest
    ).digest()


def _opening_response_digest(
    round_id: int,
    frame_digest: bytes,
    successor_digest: bytes,
    masked_sum_digest: bytes,
    member_id: int,
    aggregate_share: bytes,
) -> bytes:
    if any(
        len(item) != 32
        for item in (frame_digest, successor_digest, masked_sum_digest)
    ):
        raise ValueError("opening digest fields must have 32 bytes")
    return hashlib.sha256(
        b"opening-response-v1"
        + struct.pack(">QQ", round_id, member_id)
        + frame_digest
        + successor_digest
        + masked_sum_digest
        + struct.pack(">Q", len(aggregate_share))
        + aggregate_share
    ).digest()


def opening_threshold(committee_size: int, threshold: int, max_corrupt_members: int,
                      *, sharing_proved: bool = False) -> int:
    """Opening responses needed for a unique certified aggregate.

    Without proofs of correct sharing, any two passing response sets must
    share ``threshold`` honest members, which needs
    ceil((m + threshold + max_corrupt_members) / 2) responses. With them,
    ``threshold + max_corrupt_members`` suffices.
    """
    if sharing_proved:
        return threshold + max_corrupt_members
    return -(-(committee_size + threshold + max_corrupt_members) // 2)


def verify_opening_witness(
    witness: OpeningWitness,
    public_roster: Sequence[PublicIdentity],
    *,
    allowed_member_ids: Sequence[int],
    threshold: int,
    max_corrupt_members: int,
    lwr_backend: LWRBackend | None = None,
    input_count: int | None = None,
    sharing_proved: bool = False,
) -> np.ndarray:
    """Check signed opening shares and recover the configured aggregate.

    The caller must separately authenticate the roster and certified frame,
    including its masked input set and, for LWR, backend and total input count.
    This check does not replace that proof.
    """
    required = opening_threshold(len(public_roster), threshold, max_corrupt_members,
                                 sharing_proved=sharing_proved)
    if max_corrupt_members < 0 or len(witness.responses) < required:
        raise ReleaseAborted("too few opening responses to certify a release")
    if len(witness.masked_sum) == 0 or len(witness.masked_sum) % 8:
        raise ReleaseAborted("invalid masked sum in opening witness")
    dimension = len(witness.masked_sum) // 8
    share_dimension = dimension
    if lwr_backend is not None:
        if (not isinstance(input_count, int) or isinstance(input_count, bool)
                or not 1 <= input_count <= lwr_backend.codec.max_inputs
                or dimension != lwr_backend.generator.output_dimension):
            raise ReleaseAborted("LWR witness requires the certified input count and output dimension")
        # k aggregate LWR-seed columns, then N individual hash-seed columns.
        share_dimension = lwr_backend.generator.seed_dimension + input_count
    allowed = set(allowed_member_ids)
    seen: set[int] = set()
    shares: list[tuple[int, np.ndarray | tuple[int, ...]]] = []
    masked_digest = _masked_sum_digest(witness.masked_sum)
    for response in witness.responses:
        member_id = response.member_id
        if (
            member_id not in allowed
            or member_id in seen
            or member_id < 0
            or member_id >= len(public_roster)
        ):
            raise ReleaseAborted("opening response has an invalid or repeated signer")
        seen.add(member_id)
        if len(response.aggregate_share) != share_dimension * 8:
            raise ReleaseAborted("opening share has the wrong vector dimension")
        try:
            verify(
                public_roster[member_id].verification_key,
                response.signature,
                _opening_response_digest(
                    witness.round_id,
                    witness.frame_digest,
                    witness.successor_digest,
                    masked_digest,
                    member_id,
                    response.aggregate_share,
                ),
            )
        except Exception as exc:
            raise ReleaseAborted(
                f"invalid opening signature from privatiser {member_id}"
            ) from exc
        if lwr_backend is None:
            share = np.frombuffer(response.aggregate_share, dtype=">i8").astype(np.int64)
        else:
            try:
                share = unpack_vector(response.aggregate_share, share_dimension,
                                      lwr_backend.generator.seed_modulus)
            except ValueError as exc:
                raise ReleaseAborted(str(exc)) from exc
        shares.append((member_id + 1, share))
    if lwr_backend is not None:
        try:
            sharing = PrimeFieldSharing(lwr_backend.generator.seed_modulus, share_dimension,
                                        threshold, len(public_roster))
            opening_secrets = sharing.reconstruct(
                SeedShare(lwr_backend.generator.seed_modulus, point, tuple(values)) for point, values in shares)
            k = lwr_backend.generator.seed_dimension
            return lwr_backend.decode(witness.masked_sum, opening_secrets[:k], input_count,
                                      second_mask_seeds=opening_secrets[k:])
        except ValueError as exc:
            raise ReleaseAborted(str(exc)) from exc
    try:
        aggregate_mask = reconstruct_consistent_vector(shares, threshold=threshold)
    except ValueError as exc:
        raise ReleaseAborted(str(exc)) from exc
    masked_sum = np.frombuffer(witness.masked_sum, dtype=">i8").astype(np.int64)
    if np.any(masked_sum < 0) or np.any(masked_sum >= PRIME):
        raise ReleaseAborted("masked sum is not a canonical field vector")
    return decode_signed((masked_sum - aggregate_mask) % PRIME)


def _verify_quorum_certificate(
    certificate: Sequence[Mapping[str, Any]],
    message: bytes,
    public_roster: Sequence[PublicIdentity],
    live_member_ids: Sequence[int],
    threshold: int,
    phase: str,
) -> None:
    if len(certificate) < threshold:
        raise ValueError(f"{phase} certificate has no quorum")
    allowed = set(live_member_ids)
    signers: set[int] = set()
    for entry in certificate:
        signer = int(entry["member_id"])
        if signer not in allowed or signer in signers:
            raise ValueError(f"{phase} certificate has an invalid or repeated signer")
        signers.add(signer)
        try:
            verify(public_roster[signer].verification_key, entry["signature"], message)
        except Exception as exc:
            raise ValueError(
                f"{phase} certificate has an invalid signature from privatiser {signer}"
            ) from exc


def _encode_share(share: np.ndarray) -> bytes:
    vector = np.asarray(share, dtype=">i8")
    return _SHARE_HEADER.pack(vector.size) + vector.tobytes(order="C")


def _decode_share(payload: bytes) -> np.ndarray:
    if len(payload) < _SHARE_HEADER.size:
        raise ValueError("truncated share payload")
    (dimension,) = _SHARE_HEADER.unpack(payload[: _SHARE_HEADER.size])
    body = payload[_SHARE_HEADER.size :]
    if len(body) != dimension * 8:
        raise ValueError("share payload length does not match its dimension")
    return np.frombuffer(body, dtype=">i8").astype(np.int64)


def _ids_digest(client_ids: Sequence[int]) -> bytes:
    digest = hashlib.sha256()
    for client_id in client_ids:
        digest.update(struct.pack(">Q", client_id))
    return digest.digest()


def _transition_digest(
    state_digest: bytes,
    round_id: int,
    eligible_digest: bytes,
    policy_digest: bytes,
    noise_batch_digest: bytes,
    client_batch_digest: bytes,
    masked_sum_digest: bytes,
) -> bytes:
    return hashlib.sha256(
        b"transition-v2"
        + state_digest
        + struct.pack(">Q", round_id)
        + eligible_digest
        + policy_digest
        + noise_batch_digest
        + client_batch_digest
        + masked_sum_digest
    ).digest()


def _policy_digest(
    *,
    mode: str,
    sampling_probability: float,
    noise_std: float,
    h_min: int,
    threshold: int,
    dimension: int,
    max_charges: int,
    live_points: Sequence[int],
) -> bytes:
    """Canonical digest of every release parameter enforced by a worker."""
    return hashlib.sha256(
        b"policy-v1"
        + mode.encode("ascii")
        + struct.pack(
            ">ddQQQQ",
            float(sampling_probability),
            float(noise_std),
            int(h_min),
            int(threshold),
            int(dimension),
            int(max_charges),
        )
        + struct.pack(">Q", len(live_points))
        + b"".join(struct.pack(">Q", point) for point in live_points)
    ).digest()


def _frame_digest(
    *,
    state_digest: bytes,
    successor_digest: bytes,
    round_id: int,
    eligible_digest: bytes,
    policy_digest: bytes,
    noise_batch_digest: bytes,
    client_batch_digest: bytes,
    masked_sum_digest: bytes,
) -> bytes:
    return hashlib.sha256(
        b"frame-v2"
        + state_digest
        + successor_digest
        + struct.pack(">Q", round_id)
        + eligible_digest
        + policy_digest
        + noise_batch_digest
        + client_batch_digest
        + masked_sum_digest
    ).digest()


def _worker_main(
    member_id: int,
    startup_id: str,
    request_pipe: Any,
    test_control_pipe: Any,
    response_queue: Any,
    *,
    committee_size: int,
    threshold: int,
    max_charges: int,
    certified_sampling_probability: float,
    certified_noise_std: float,
    trusted_setup_verification_key: bytes,
    lwr_backend: LWRBackend | None = None,
    max_corrupt_members: int = 0,
    native_proof_gate=None,
) -> None:
    if native_proof_gate is not None:
        from .opalwr_seed_proof import install_native_gate
        install_native_gate(native_proof_gate)
    public_identity, identity = generate_identity(member_id)
    # Private decryption and signing keys are created in, and remain inside,
    # this worker process. Only the public identity crosses the boundary.
    response_queue.put(
        {
            "request_id": startup_id,
            "member_id": member_id,
            "ok": True,
            "public_identity": public_identity,
        }
    )
    counts: dict[int, int] = {}
    consumed_uploads: set[tuple[int, bytes]] = set()
    state_digest = _ZERO_DIGEST
    last_committed_round = -1
    pending: dict[str, Any] | None = None
    committed_opening: dict[str, Any] | None = None
    pending_noise: dict[str, Any] | None = None
    public_roster: tuple[PublicIdentity, ...] | None = None
    client_verification_keys: dict[int, bytes] | None = None
    lwr_worker: LWRWorker | None = None
    while True:
        ready = wait((test_control_pipe, request_pipe))
        test_control = test_control_pipe in ready
        request = (
            test_control_pipe.recv() if test_control else request_pipe.recv()
        )
        request_id = request["request_id"]
        command = request["command"]
        def emit_round_response(response: dict[str, Any]) -> None:
            # Benchmark-only delay at the worker -> coordinator message boundary.
            # It does not alter signed payloads or emulate a packet network.
            delay_ms = float(request.get("_benchmark_response_delay_ms", 0.0))
            if not math.isfinite(delay_ms) or delay_ms < 0:
                raise ValueError("invalid benchmark response delay")
            if delay_ms:
                time.sleep(delay_ms / 1_000.0)
            response_queue.put(response)
        try:
            if test_control and command not in {"reset", "stop"}:
                raise ValueError("invalid test-control command")
            if command in {"reset", "stop"} and not test_control:
                raise ValueError("reset and stop require the test-control channel")
            if command == "stop":
                response_queue.put(
                    {"request_id": request_id, "member_id": identity.member_id, "ok": True}
                )
                return
            if command == "configure":
                if public_roster is not None:
                    raise ValueError("committee roster is already configured")
                roster = tuple(request["public_identities"])
                current_roster_digest = roster_digest(
                    roster, threshold, certified_sampling_probability
                )
                try:
                    verify(
                        trusted_setup_verification_key,
                        request["setup_signature"],
                        current_roster_digest,
                    )
                except Exception as exc:
                    raise ValueError("invalid trusted setup roster signature") from exc
                if (
                    len(roster) != committee_size
                    or any(
                        public.member_id != index
                        for index, public in enumerate(roster)
                    )
                    or roster[identity.member_id] != public_identity
                ):
                    raise ValueError("invalid committee public-key roster")
                client_entries = tuple(request["client_verification_keys"])
                if (
                    any(
                        not isinstance(client_id, int)
                        or client_id < 0
                        or len(key) != 32
                        for client_id, key in client_entries
                    )
                    or tuple(sorted(client_entries)) != client_entries
                    or len({client_id for client_id, _ in client_entries}) != len(client_entries)
                ):
                    raise ValueError("invalid client public-key registry")
                current_registry_digest = _client_registry_digest(client_entries)
                try:
                    verify(
                        trusted_setup_verification_key,
                        request["client_registry_signature"],
                        current_registry_digest,
                    )
                except Exception as exc:
                    raise ValueError("invalid trusted setup client-key signature") from exc
                configured_lwr = None
                if lwr_backend is not None:
                    lwr_setup = LWRClientSetup(
                        ClientRoster(roster, threshold, certified_sampling_probability, request["setup_signature"]),
                        lwr_backend, request["lwr_setup_signature"],
                    )
                    lwr_setup.verify(trusted_setup_verification_key)
                    configured_lwr = LWRWorker(lwr_setup, identity, dict(client_entries),
                                           max_charges=max_charges, max_corrupt_members=max_corrupt_members,
                                           noise_std=certified_noise_std)
                public_roster = roster
                client_verification_keys = dict(client_entries)
                lwr_worker = configured_lwr
                response_queue.put(
                    {
                        "request_id": request_id,
                        "member_id": identity.member_id,
                        "ok": True,
                        "roster_digest": current_roster_digest,
                        "client_registry_digest": current_registry_digest,
                        "lwr_setup_digest": lwr_worker.setup.digest if lwr_worker is not None else None,
                        "signature": sign(
                            identity.signing_key,
                            _roster_ack_message(
                                current_roster_digest, current_registry_digest
                            ),
                        ),
                    }
                )
                continue
            if command == "reset":
                counts.clear()
                consumed_uploads.clear()
                state_digest = _ZERO_DIGEST
                last_committed_round = -1
                pending = None
                committed_opening = None
                pending_noise = None
                if lwr_worker is not None:
                    lwr_worker.reset()
                response_queue.put(
                    {"request_id": request_id, "member_id": identity.member_id, "ok": True}
                )
                continue
            if command == "open_collection":
                if lwr_worker is None:
                    raise ValueError("collection labels require the LWR reference backend")
                round_id = request["round_id"]
                if (not isinstance(round_id, int) or isinstance(round_id, bool)
                        or not 0 <= round_id < 1 << 64):
                    raise ValueError("collection round must be a nonnegative uint64 integer")
                if round_id <= last_committed_round:
                    raise ValueError("collection round is stale")
                collection = lwr_worker.open_collection(round_id, state_digest)
                response_queue.put({"request_id": request_id, "member_id": identity.member_id,
                                    "ok": True, "collection": collection})
                continue
            if command == "buffer_prepare":
                if lwr_worker is None:
                    raise ValueError("buffer vote requires the LWR reference backend")
                vote = lwr_worker.prepare_buffer(request, state_digest, counts, consumed_uploads)
                response_queue.put({"request_id": request_id, "member_id": identity.member_id,
                                    "ok": True, **vote})
                continue
            if command == "noise_prepare":
                if lwr_worker is not None:
                    noise = lwr_worker.prepare_noise(request, state_digest)
                    emit_round_response({"request_id": request_id, "member_id": identity.member_id,
                                         "ok": True, "lwr_noise": noise})
                    continue
                if public_roster is None:
                    raise ValueError("committee public keys are not configured")
                if pending is not None:
                    raise ValueError("a prepared release already locks this state")
                round_id = int(request["round_id"])
                dimension = int(request["dimension"])
                points = tuple(int(point) for point in request["live_points"])
                if round_id <= last_committed_round or (
                    pending_noise is not None and pending_noise["round_id"] == round_id
                ):
                    raise ValueError("round identifier is stale or replayed")
                if dimension <= 0:
                    raise ValueError("noise input dimension must be positive")
                if int(request["h_min"]) != threshold or not math.isclose(
                    float(request["noise_std"]),
                    certified_noise_std,
                    rel_tol=0.0,
                    abs_tol=0.0,
                ):
                    raise ValueError("noise input does not match certified fixed policy")
                if (
                    len(points) < threshold
                    or points != tuple(sorted(set(points)))
                    or identity.member_id + 1 not in points
                    or any(point < 1 or point > committee_size for point in points)
                ):
                    raise ValueError("invalid noise contributor set")
                # The public aggregate lattice scale is certified_noise_std.
                # Each honest share has squared scale s_j^2 = s^2 / h_min;
                # h_min equals threshold in this fixed-policy prototype.
                share_scale_sq = Fraction(certified_noise_std) ** 2 / threshold
                local_noise = np.asarray(
                    sample_discrete_gaussian_ints(share_scale_sq, dimension),
                    dtype=np.int64,
                )
                mask_rng = _SystemRNG()
                mask = mask_rng.integers(0, PRIME, size=dimension, dtype=np.int64)
                masked_noise_vector = (local_noise % PRIME + mask) % PRIME
                masked_noise = masked_noise_vector.astype(">i8").tobytes()
                shares = share_vector(
                    mask,
                    threshold=threshold,
                    n_shares=committee_size,
                    rng=mask_rng,
                )
                envelopes = tuple(
                    seal(
                        public_roster[recipient_id].encryption_key,
                        _encode_share(shares[recipient_id]),
                        aad=_noise_aad(round_id, identity.member_id, recipient_id),
                    )
                    for recipient_id in range(committee_size)
                )
                submission_digest = _noise_submission_digest(
                    round_id, identity.member_id, points, masked_noise, envelopes
                )
                pending_noise = {
                    "round_id": round_id,
                    "live_points": points,
                    "submission_digest": submission_digest,
                }
                emit_round_response(
                    {
                        "request_id": request_id,
                        "member_id": identity.member_id,
                        "ok": True,
                        "masked_noise": masked_noise,
                        "envelopes": envelopes,
                        "signature": sign(identity.signing_key, submission_digest),
                    }
                )
                continue
            if command == "commit":
                if pending is None:
                    if (lwr_worker is not None and committed_opening is not None
                            and request["round_id"] == committed_opening["round_id"]
                            and request["frame_digest"] == committed_opening["frame_digest"]
                            and request["successor_digest"] == committed_opening["successor_digest"]):
                        _verify_quorum_certificate(tuple(request["prepare_certificate"]),
                                                   committed_opening["frame_digest"], public_roster,
                                                   committed_opening["live_member_ids"], threshold, "prepare")
                        ack = _commit_ack(committed_opening["frame_digest"], committed_opening["successor_digest"])
                        emit_round_response({"request_id": request_id, "member_id": identity.member_id,
                                             "ok": True, "ack": ack, "signature": sign(identity.signing_key, ack)})
                        continue
                    raise ValueError("no prepared transition to commit")
                if public_roster is None:
                    raise ValueError("committee public keys are not configured")
                if request["round_id"] != pending["round_id"]:
                    raise ValueError("commit round does not match prepared round")
                if request["frame_digest"] != pending["frame_digest"]:
                    raise ValueError("commit frame does not match prepared release")
                if request["successor_digest"] != pending["successor_digest"]:
                    raise ValueError("commit digest does not match prepared transition")
                _verify_quorum_certificate(
                    tuple(request["prepare_certificate"]),
                    pending["frame_digest"],
                    public_roster,
                    pending["live_member_ids"],
                    threshold,
                    "prepare",
                )
                prepared = pending
                for client_id in prepared["eligible_ids"]:
                    counts[client_id] = counts.get(client_id, 0) + 1
                consumed_uploads.update(prepared["upload_keys"])
                state_digest = prepared["successor_digest"]
                last_committed_round = prepared["round_id"]
                ack = _commit_ack(prepared["frame_digest"], state_digest)
                signature = sign(identity.signing_key, ack)
                committed_opening = {
                    "round_id": prepared["round_id"],
                    "frame_digest": prepared["frame_digest"],
                    "successor_digest": state_digest,
                    "masked_sum_digest": prepared["masked_sum_digest"],
                    "live_member_ids": prepared["live_member_ids"],
                    "aggregate_share": prepared["aggregate_share"],
                }
                pending = None
                pending_noise = None
                if lwr_worker is not None:
                    lwr_worker.finish_collection()
                emit_round_response(
                    {
                        "request_id": request_id,
                        "member_id": identity.member_id,
                        "ok": True,
                        "ack": ack,
                        "signature": signature,
                    }
                )
                continue
            if command == "open":
                if committed_opening is None:
                    raise ValueError("no committed release to open")
                if public_roster is None:
                    raise ValueError("committee public keys are not configured")
                if request["round_id"] != committed_opening["round_id"]:
                    raise ValueError("open round does not match committed release")
                if request["frame_digest"] != committed_opening["frame_digest"]:
                    raise ValueError("open frame does not match committed release")
                if request["successor_digest"] != committed_opening["successor_digest"]:
                    raise ValueError("open digest does not match committed release")
                _verify_quorum_certificate(
                    tuple(request["commit_certificate"]),
                    _commit_ack(
                        committed_opening["frame_digest"],
                        committed_opening["successor_digest"],
                    ),
                    public_roster,
                    committed_opening["live_member_ids"],
                    threshold,
                    "commit",
                )
                emit_round_response(
                    {
                        "request_id": request_id,
                        "member_id": identity.member_id,
                        "ok": True,
                        "aggregate_share": committed_opening["aggregate_share"],
                        "signature": sign(
                            identity.signing_key,
                            _opening_response_digest(
                                committed_opening["round_id"],
                                committed_opening["frame_digest"],
                                committed_opening["successor_digest"],
                                committed_opening["masked_sum_digest"],
                                identity.member_id,
                                committed_opening["aggregate_share"],
                            ),
                        ),
                    }
                )
                continue
            if command != "prepare":
                raise ValueError(f"unknown worker command: {command}")

            if lwr_worker is not None:
                started = time.perf_counter()
                inputs = lwr_worker.prepare_inputs(request, state_digest, counts, consumed_uploads)
                policy_digest = hashlib.sha256(
                    b"pace-lwr-release-policy-v1" + lwr_backend.digest + request["collection_label"]
                    + struct.pack(">Q", inputs["input_count"])
                    + _policy_digest(mode=MODE_FULL, sampling_probability=certified_sampling_probability,
                                     noise_std=certified_noise_std, h_min=threshold, threshold=threshold,
                                     dimension=lwr_backend.generator.output_dimension, max_charges=max_charges,
                                     live_points=request["live_points"])
                ).digest()
                eligible_digest = _ids_digest(request["eligible_ids"])
                masked_digest = _masked_sum_digest(request["masked_sum"])
                successor = _transition_digest(state_digest, request["round_id"], eligible_digest,
                                                policy_digest, inputs["noise_batch_digest"],
                                                inputs["client_batch_digest"], masked_digest)
                frame = _frame_digest(state_digest=state_digest, successor_digest=successor,
                                      round_id=request["round_id"], eligible_digest=eligible_digest,
                                      policy_digest=policy_digest, noise_batch_digest=inputs["noise_batch_digest"],
                                      client_batch_digest=inputs["client_batch_digest"], masked_sum_digest=masked_digest)
                if pending is not None and pending["frame_digest"] != frame:
                    raise ValueError("another prepared LWR release already locks this state")
                pending = {"round_id": request["round_id"], "frame_digest": frame, "successor_digest": successor,
                           "eligible_ids": tuple(request["eligible_ids"]), "upload_keys": inputs["upload_keys"],
                           "live_member_ids": tuple(p - 1 for p in request["live_points"]),
                           "masked_sum_digest": masked_digest, "aggregate_share": inputs["aggregate_share"]}
                emit_round_response({"request_id": request_id, "member_id": identity.member_id, "ok": True,
                                     "dimension": lwr_backend.generator.output_dimension, "successor_digest": successor,
                                     "frame_digest": frame, "policy_digest": policy_digest,
                                     "client_batch_digest": inputs["client_batch_digest"], "masked_sum_digest": masked_digest,
                                     "signature": sign(identity.signing_key, frame),
                                     "worker_ms": (time.perf_counter() - started) * 1000})
                continue

            started = time.perf_counter()
            round_id = int(request["round_id"])
            mode = request["mode"]
            eligible_ids = tuple(int(i) for i in request["eligible_ids"])
            upload_ids = tuple(request["upload_ids"])
            if len(eligible_ids) != len(set(eligible_ids)):
                raise ValueError("eligible client identifiers must be unique")
            if len(eligible_ids) != len(request["envelopes"]) or len(upload_ids) != len(
                eligible_ids
            ):
                raise ValueError("one upload ID and encrypted share are required per client")
            signed_uploads = request.get("client_uploads")
            client_batch_digest = _ZERO_DIGEST
            signed_masked_updates: list[np.ndarray] = []
            upload_keys: tuple[tuple[int, bytes], ...] = ()
            if client_verification_keys is None:
                raise ValueError("client public-key registry is not configured")
            if signed_uploads is None:
                if client_verification_keys:
                    raise ValueError("registered clients require signed uploads")
            else:
                if public_roster is None or len(signed_uploads) != len(eligible_ids):
                    raise ValueError("one signed upload is required per eligible client")
                expected_roster_digest = roster_digest(
                    public_roster, threshold, certified_sampling_probability
                )
                upload_digests = []
                for index, (client_id, upload_id, signed_upload) in enumerate(
                    zip(eligible_ids, upload_ids, signed_uploads, strict=True)
                ):
                    if not isinstance(signed_upload, ClientUpload):
                        raise ValueError("invalid signed client upload")
                    if (
                        signed_upload.client_id != client_id
                        or signed_upload.upload_id != upload_id
                        or signed_upload.roster_digest != expected_roster_digest
                        or signed_upload.sampling_probability
                        != float(request["sampling_probability"])
                        or len(signed_upload.masked_update)
                        != int(request["dimension"]) * 8
                        or len(signed_upload.envelopes) != committee_size
                        or signed_upload.envelopes[identity.member_id]
                        != request["envelopes"][index]
                    ):
                        raise ValueError("signed client upload does not match release input")
                    verification_key = client_verification_keys.get(client_id)
                    if verification_key is None:
                        raise ValueError("client has no registered verification key")
                    if (client_id, upload_id) in consumed_uploads:
                        raise ValueError("client upload ID was already consumed")
                    try:
                        upload_digest = client_upload_digest(signed_upload)
                        verify(
                            verification_key,
                            signed_upload.signature,
                            upload_digest,
                        )
                    except Exception as exc:
                        raise ValueError("invalid client upload signature") from exc
                    upload_digests.append(upload_digest)
                    signed_masked_updates.append(
                        np.frombuffer(signed_upload.masked_update, dtype=">i8")
                    )
                upload_keys = tuple(zip(eligible_ids, upload_ids, strict=True))
                client_batch_digest = _client_batch_digest(upload_digests)
            if mode == MODE_FULL:
                if public_roster is None:
                    raise ValueError("committee public keys are not configured")
                if pending is not None:
                    raise ValueError("a prepared release already locks this state")
                if round_id <= last_committed_round:
                    raise ValueError("round identifier is stale or replayed")
                if int(request["threshold"]) != threshold:
                    raise ValueError("release threshold does not match committee policy")
                if int(request["h_min"]) != threshold:
                    raise ValueError("noise threshold does not match committee policy")
                if not math.isclose(
                    float(request["sampling_probability"]),
                    certified_sampling_probability,
                    rel_tol=0.0,
                    abs_tol=0.0,
                ):
                    raise ValueError(
                        "sampling probability does not match certified fixed policy"
                    )
                if not math.isclose(
                    float(request["noise_std"]),
                    certified_noise_std,
                    rel_tol=0.0,
                    abs_tol=0.0,
                ):
                    raise ValueError(
                        "noise standard deviation does not match certified fixed policy"
                    )
                points = tuple(int(point) for point in request["live_points"])
                if (
                    len(points) < threshold
                    or len(points) != len(set(points))
                    or identity.member_id + 1 not in points
                    or any(point < 1 or point > committee_size for point in points)
                ):
                    raise ValueError("invalid finalized live committee")
                blocked = [i for i in eligible_ids if counts.get(i, 0) + 1 > max_charges]
                if blocked:
                    raise ValueError(
                        f"privacy cap rejects {len(blocked)} eligible client(s)"
                    )

                noise_inputs = tuple(request["noise_inputs"])
                if tuple(int(item["member_id"]) + 1 for item in noise_inputs) != points:
                    raise ValueError("protected noise inputs do not match live set")
                if pending_noise is None or pending_noise["round_id"] != round_id:
                    raise ValueError("own protected noise input is missing")
                if pending_noise["live_points"] != points:
                    raise ValueError("own protected noise input uses a different live set")
                noise_digests = []
                for item in noise_inputs:
                    sender_id = int(item["member_id"])
                    envelopes = tuple(item["envelopes"])
                    if (
                        len(envelopes) != committee_size
                        or len(item["masked_noise"]) != int(request["dimension"]) * 8
                    ):
                        raise ValueError("malformed protected noise input")
                    submission_digest = _noise_submission_digest(
                        round_id, sender_id, points, item["masked_noise"], envelopes
                    )
                    verify(
                        public_roster[sender_id].verification_key,
                        item["signature"],
                        submission_digest,
                    )
                    if (
                        sender_id == identity.member_id
                        and submission_digest != pending_noise["submission_digest"]
                    ):
                        raise ValueError("own protected noise input was replaced")
                    noise_digests.append(submission_digest)
                noise_batch_digest = _noise_batch_digest(noise_digests)
            else:
                noise_inputs = ()
                noise_batch_digest = _ZERO_DIGEST

            masked_sum_bytes = request["masked_sum"]
            if len(masked_sum_bytes) != int(request["dimension"]) * 8:
                raise ValueError("masked sum has the wrong vector dimension")
            if signed_uploads is not None:
                signed_noise = [
                    np.frombuffer(item["masked_noise"], dtype=">i8")
                    for item in noise_inputs
                ]
                expected_sum = aggregate_vectors(
                    [*signed_masked_updates, *signed_noise]
                ).astype(">i8").tobytes()
                if masked_sum_bytes != expected_sum:
                    raise ValueError("server masked sum differs from signed inputs")
            masked_sum_digest = _masked_sum_digest(masked_sum_bytes)

            decrypted = []
            for client_id, upload_id, envelope in zip(
                eligible_ids, upload_ids, request["envelopes"], strict=True
            ):
                plaintext = open_envelope(
                    identity.decryption_key,
                    envelope,
                    aad=client_share_aad(upload_id, client_id, identity.member_id),
                )
                decrypted.append(_decode_share(plaintext))
            for item in noise_inputs:
                sender_id = int(item["member_id"])
                plaintext = open_envelope(
                    identity.decryption_key,
                    item["envelopes"][identity.member_id],
                    aad=_noise_aad(round_id, sender_id, identity.member_id),
                )
                decrypted.append(_decode_share(plaintext))
            aggregate_share = aggregate_vectors(decrypted)
            if aggregate_share.size != int(request["dimension"]):
                raise ValueError("protected input has the wrong vector dimension")

            policy_digest = _policy_digest(
                mode=mode,
                sampling_probability=float(request["sampling_probability"]),
                noise_std=float(request["noise_std"]),
                h_min=int(request["h_min"]),
                threshold=int(request["threshold"]),
                dimension=int(aggregate_share.size),
                max_charges=max_charges,
                live_points=tuple(int(point) for point in request["live_points"]),
            )

            eligible_digest = _ids_digest(eligible_ids)
            successor_digest = _transition_digest(
                state_digest,
                round_id,
                eligible_digest,
                policy_digest,
                noise_batch_digest,
                client_batch_digest,
                masked_sum_digest,
            )
            frame_digest = _frame_digest(
                state_digest=state_digest,
                successor_digest=successor_digest,
                round_id=round_id,
                eligible_digest=eligible_digest,
                policy_digest=policy_digest,
                noise_batch_digest=noise_batch_digest,
                client_batch_digest=client_batch_digest,
                masked_sum_digest=masked_sum_digest,
            )
            signature = sign(identity.signing_key, frame_digest) if mode == MODE_FULL else b""
            share_bytes = aggregate_share.astype(">i8").tobytes()
            if mode == MODE_FULL:
                pending = {
                    "round_id": round_id,
                    "frame_digest": frame_digest,
                    "successor_digest": successor_digest,
                    "eligible_ids": eligible_ids,
                    "upload_keys": upload_keys,
                    "live_member_ids": tuple(point - 1 for point in points),
                    "masked_sum_digest": masked_sum_digest,
                    "aggregate_share": share_bytes,
                }

            response = {
                "request_id": request_id,
                "member_id": identity.member_id,
                "ok": True,
                "dimension": aggregate_share.size,
                "successor_digest": successor_digest,
                "frame_digest": frame_digest,
                "policy_digest": policy_digest,
                "client_batch_digest": client_batch_digest,
                "masked_sum_digest": masked_sum_digest,
                "signature": signature,
                "worker_ms": (time.perf_counter() - started) * 1_000.0,
            }
            if mode != MODE_FULL:
                response["aggregate_share"] = share_bytes
            emit_round_response(response)
        except Exception as exc:  # worker errors must cross the process boundary
            response_queue.put(
                {
                    "request_id": request_id,
                    "member_id": identity.member_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )


class PrivatiserCommittee:
    """Persistent local-process committee for protocol microbenchmarks."""

    def __init__(
        self,
        committee_size: int,
        *,
        threshold: int | None = None,
        max_corrupt_members: int | None = None,
        max_charges: int = 100,
        certified_sampling_probability: float = 0.5,
        certified_noise_std: float = 0.0,
        client_verification_keys: Mapping[int, bytes] | None = None,
        seed: int = 0,
        timeout_s: float = 120.0,
        start_method: str = "spawn",
        lwr_backend: LWRBackend | None = None,
        native_proof_slots: int | None = None,
    ) -> None:
        if committee_size < 3:
            raise ValueError("committee_size must be at least 3")
        self.committee_size = int(committee_size)
        self.threshold = (
            int(threshold)
            if threshold is not None
            else math.floor(2 * committee_size / 3) + 1
        )
        if not 1 <= self.threshold <= self.committee_size:
            raise ValueError("invalid reconstruction threshold")
        self.max_corrupt_members = (
            self.committee_size - self.threshold
            if max_corrupt_members is None
            else int(max_corrupt_members)
        )
        if not 0 <= self.max_corrupt_members < self.threshold:
            raise ValueError("invalid corrupt-member bound")
        if self.threshold + self.max_corrupt_members > self.committee_size:
            raise ValueError("opening gate cannot fit in the committee")
        self.max_charges = int(max_charges)
        if self.max_charges <= 0:
            raise ValueError("max_charges must be positive")
        if lwr_backend is not None:
            if not isinstance(lwr_backend, LWRBackend):
                raise TypeError("lwr_backend must be an LWRBackend configuration")
            # Check field validity before spawning processes.
            from .opalwr_sharing import LWRSeedSharing
            LWRSeedSharing(lwr_backend.generator, self.threshold, self.committee_size)
            if 2 * self.threshold <= self.committee_size + self.max_corrupt_members:
                raise ValueError("LWR certification threshold must have honest quorum intersection")
        self.lwr_backend = lwr_backend
        self.certified_sampling_probability = float(
            certified_sampling_probability
        )
        if not 0.0 <= self.certified_sampling_probability <= 1.0:
            raise ValueError("certified sampling probability must be in [0, 1]")
        self.certified_noise_std = float(certified_noise_std)
        if not math.isfinite(self.certified_noise_std) or self.certified_noise_std < 0.0:
            raise ValueError("certified noise standard deviation must be finite and nonnegative")
        self.seed = int(seed)
        self.timeout_s = float(timeout_s)
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive")
        self._context = mp.get_context(start_method)
        if native_proof_slots is not None and (
            type(native_proof_slots) is not int or not 1 <= native_proof_slots <= self.committee_size
            or lwr_backend is None or lwr_backend.seed_proof_config is None
        ):
            raise ValueError("native proof slots require a proved LWR backend and 1..m slots")
        self._native_proof_gate = (self._context.BoundedSemaphore(native_proof_slots)
                                   if native_proof_slots is not None else None)
        self._response_queue = self._context.Queue()
        self.public_identities: list[PublicIdentity] = []
        self.client_verification_keys = dict(client_verification_keys or {})
        if any(
            not isinstance(client_id, int)
            or client_id < 0
            or len(key) != 32
            for client_id, key in self.client_verification_keys.items()
        ):
            raise ValueError("invalid client public-key registry")
        client_entries = tuple(sorted(self.client_verification_keys.items()))
        self._request_senders: list[Any] = []
        self._test_control_senders: list[Any] = []
        self._processes: list[BaseProcess] = []
        self._committed_deliveries: dict[int, RoundResult] = {}
        self._last_collect_arrivals_ms: dict[int, float] = {}
        self._closed = False

        # The local harness models a trusted setup phase. Its signing key is
        # used once and is not retained for round execution.
        setup_verification_key, setup_signing_key = generate_signing_keypair()
        self._setup_verification_key = setup_verification_key
        startup_id = uuid.uuid4().hex
        member_ids = tuple(range(self.committee_size))
        try:
            for member_id in member_ids:
                request_receiver, request_sender = self._context.Pipe(duplex=False)
                control_receiver, control_sender = self._context.Pipe(duplex=False)
                process = self._context.Process(
                    target=_worker_main,
                    args=(
                        member_id,
                        startup_id,
                        request_receiver,
                        control_receiver,
                        self._response_queue,
                    ),
                    kwargs={
                        "committee_size": self.committee_size,
                        "threshold": self.threshold,
                        "max_charges": self.max_charges,
                        "certified_sampling_probability": self.certified_sampling_probability,
                        "certified_noise_std": self.certified_noise_std,
                        "trusted_setup_verification_key": setup_verification_key,
                        "lwr_backend": lwr_backend,
                        "max_corrupt_members": self.max_corrupt_members,
                        "native_proof_gate": self._native_proof_gate,
                    },
                    name=f"privatiser-{member_id}",
                )
                process.start()
                request_receiver.close()
                control_receiver.close()
                self._request_senders.append(request_sender)
                self._test_control_senders.append(control_sender)
                self._processes.append(process)

            startup_responses = self._collect(startup_id, self.committee_size)
            _require_member_responses(startup_responses, member_ids, "startup")
            public_by_member = {
                int(response["member_id"]): response["public_identity"]
                for response in startup_responses
            }
            self.public_identities = [public_by_member[member_id] for member_id in member_ids]
            current_roster_digest = roster_digest(
                self.public_identities,
                self.threshold,
                self.certified_sampling_probability,
            )
            self._roster_digest = current_roster_digest
            self._roster_signature = sign(setup_signing_key, current_roster_digest)
            self._lwr_setup_signature = (sign(setup_signing_key, setup_message(current_roster_digest, lwr_backend))
                                         if lwr_backend is not None else None)
            self._client_registry_digest = _client_registry_digest(client_entries)
            self._client_registry_signature = sign(
                setup_signing_key, self._client_registry_digest
            )
            configure_id = self._send(
                member_ids,
                {
                    "command": "configure",
                    "public_identities": tuple(self.public_identities),
                    "setup_signature": self._roster_signature,
                    "client_verification_keys": client_entries,
                    "client_registry_signature": self._client_registry_signature,
                    "lwr_setup_signature": self._lwr_setup_signature,
                },
            )
            configure_responses = self._collect(configure_id, self.committee_size)
            _require_member_responses(configure_responses, member_ids, "setup")
            for response in configure_responses:
                member_id = int(response["member_id"])
                if response["roster_digest"] != current_roster_digest:
                    raise ReleaseAborted("committee members accepted different rosters")
                if response["client_registry_digest"] != self._client_registry_digest:
                    raise ReleaseAborted("committee members accepted different client keys")
                if lwr_backend is not None and response["lwr_setup_digest"] != self.lwr_client_setup().digest:
                    raise ReleaseAborted("committee members accepted different LWR configurations")
                verify(
                    self.public_identities[member_id].verification_key,
                    response["signature"],
                    _roster_ack_message(
                        current_roster_digest, self._client_registry_digest
                    ),
                )
        except Exception:
            self._terminate_workers()
            raise
        finally:
            del setup_signing_key

    def __enter__(self) -> "PrivatiserCommittee":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _terminate_workers(self) -> None:
        for process in self._processes:
            if process.is_alive():
                process.terminate()
        for process in self._processes:
            process.join(timeout=1.0)
        for sender in self._request_senders + self._test_control_senders:
            sender.close()

    def _verify_client_roster(self) -> None:
        """Check the signed roster before the local client harness encrypts shares."""
        digest = roster_digest(
            self.public_identities,
            self.threshold,
            self.certified_sampling_probability,
        )
        if digest != self._roster_digest:
            raise ReleaseAborted("client-facing committee roster changed after setup")
        try:
            verify(self._setup_verification_key, self._roster_signature, digest)
        except Exception as exc:
            raise ReleaseAborted("client-facing committee roster lacks setup signature") from exc

    def client_roster(self) -> ClientRoster:
        """Public, setup-authenticated committee keys for offline client uploads."""
        self._verify_client_roster()
        return ClientRoster(
            tuple(self.public_identities),
            self.threshold,
            self.certified_sampling_probability,
            self._roster_signature,
        )

    @property
    def setup_verification_key(self) -> bytes:
        """Public trust anchor produced by the local trusted-setup harness.

        A deployment must provision this key independently of the server.
        Reading it from this object is appropriate for the local demonstration.
        """
        return self._setup_verification_key

    def _sharing_proved(self) -> bool:
        return self.lwr_backend is not None and self.lwr_backend.seed_proof_config is not None

    def _opening_threshold(self) -> int:
        return opening_threshold(self.committee_size, self.threshold, self.max_corrupt_members,
                                 sharing_proved=self._sharing_proved())

    def lwr_client_setup(self) -> LWRClientSetup:
        """Authenticated public arithmetic and recipient keys for LWR clients."""
        if self.lwr_backend is None:
            raise ValueError("committee uses the vector-mask backend")
        setup = LWRClientSetup(self.client_roster(), self.lwr_backend, self._lwr_setup_signature)
        setup.verify(self._setup_verification_key)
        return setup

    def open_lwr_collection(self, round_id: int, *, offline_members: Sequence[int] = ()) -> LWRCollection:
        """Get signed agreement on the label before clients protect their inputs."""
        if self._closed:
            raise RuntimeError("committee is closed")
        if (not isinstance(round_id, int) or isinstance(round_id, bool)
                or not 0 <= round_id < 1 << 64):
            raise ValueError("collection round must be a nonnegative uint64 integer")
        setup = self.lwr_client_setup()
        offline = set(offline_members)
        if not offline <= set(range(self.committee_size)):
            raise ValueError("offline member is not in the committee")
        live = tuple(i for i in range(self.committee_size) if i not in offline)
        if (len(live) < self._opening_threshold()
                or 3 * (self.max_corrupt_members + len(offline)) >= self.committee_size):
            raise ReleaseAborted("corruption and dropout bounds cannot certify a collection")
        request_id = self._send(live, {"command": "open_collection", "round_id": round_id})
        responses = self._collect(request_id, len(live))
        _require_member_responses(responses, live, "collection")
        collections = [response["collection"] for response in responses]
        first = collections[0]
        if any((c.round_id, c.label, c.predecessor_digest, c.setup_digest)
               != (first.round_id, first.label, first.predecessor_digest, first.setup_digest) for c in collections):
            raise ReleaseAborted("privatisers announced different collection labels")
        collection = LWRCollection(first.round_id, first.label, first.predecessor_digest, first.setup_digest,
                                   tuple(vote for c in collections for vote in c.votes))
        setup.check_collection(collection)
        return collection

    def _send(self, member_ids: Sequence[int], message: Mapping[str, Any]) -> str:
        request_id = uuid.uuid4().hex
        for member_id in member_ids:
            payload = dict(message)
            payload["request_id"] = request_id
            self._request_senders[member_id].send(payload)
        return request_id

    def _send_per_member(
        self, messages: Mapping[int, Mapping[str, Any]]
    ) -> str:
        """Dispatch one request id with a member-specific payload."""
        request_id = uuid.uuid4().hex
        for member_id, message in messages.items():
            payload = dict(message)
            payload["request_id"] = request_id
            self._request_senders[member_id].send(payload)
        return request_id

    def _send_test_control(
        self, member_ids: Sequence[int], message: Mapping[str, Any]
    ) -> str:
        request_id = uuid.uuid4().hex
        for member_id in member_ids:
            payload = dict(message)
            payload["request_id"] = request_id
            self._test_control_senders[member_id].send(payload)
        return request_id

    def _collect(self, request_id: str, expected: int) -> list[dict[str, Any]]:
        started = time.perf_counter()
        deadline = time.monotonic() + self.timeout_s
        responses: list[dict[str, Any]] = []
        arrivals: dict[int, float] = {}
        while len(responses) < expected:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ReleaseAborted(
                    f"timed out after receiving {len(responses)}/{expected} responses"
                )
            try:
                response = self._response_queue.get(timeout=min(remaining, 0.2))
            except queue.Empty as exc:
                # A native worker can be killed before it can queue an error.
                # All-member calls must fail closed immediately, not wait for
                # a long proof deadline. Partial-member calls retain their
                # normal timeout semantics.
                dead = [p for p in self._processes if p.exitcode is not None]
                if dead and expected == len(self._processes):
                    raise ReleaseAborted("privatiser process exited: " + "; ".join(
                        f"{p.name} (code {p.exitcode})" for p in dead)) from exc
                continue
            if response.get("request_id") != request_id:
                # Calls are serialized by the benchmark harness. A stale
                # response indicates a prior failed call and is ignored.
                continue
            member_id = int(response["member_id"])
            arrivals[member_id] = (time.perf_counter() - started) * 1_000.0
            responses.append(response)
        self._last_collect_arrivals_ms = arrivals
        failures = [response for response in responses if not response.get("ok")]
        if failures:
            reasons = "; ".join(
                f"member {response['member_id']}: {response['error']}"
                for response in failures
            )
            raise ReleaseAborted(reasons)
        return responses

    def reset(self) -> None:
        """Benchmark-only reset through a channel separate from round requests."""
        member_ids = tuple(range(self.committee_size))
        request_id = self._send_test_control(member_ids, {"command": "reset"})
        self._collect(request_id, len(member_ids))
        self._committed_deliveries.clear()

    def redeliver_committed(self, round_id: int) -> RoundResult:
        """Return the one cached result for a committed interrupted delivery."""
        try:
            result = self._committed_deliveries[int(round_id)]
        except KeyError as exc:
            raise ValueError("no committed delivery is pending for this round") from exc
        return RoundResult(
            aggregate=result.aggregate.copy(),
            simulation_selected_client_ids=result.simulation_selected_client_ids,
            frame_digest=result.frame_digest,
            metrics=result.metrics,
            opening_witness=result.opening_witness,
            phase_arrivals_ms=result.phase_arrivals_ms,
        )

    def _certify_release(self, *, round_id, responses, live_members, masked_sum,
                         client_batch_digest, delays, phase_arrivals_ms):
        """Shared vector/LWR authority path: prepare quorum -> commit -> open.

        This method handles only authenticated control messages. Reconstruction
        is backend-specific and occurs only after the commit certificate.
        """
        _require_member_responses(responses, live_members, "prepared")
        by_member = {int(response["member_id"]): response for response in responses}
        frames = {r["frame_digest"] for r in responses}
        successors = {r["successor_digest"] for r in responses}
        policies = {r["policy_digest"] for r in responses}
        if len(frames) != 1 or len(successors) != 1 or len(policies) != 1:
            raise ReleaseAborted("privatisers did not certify one deterministic release frame")
        if any(r["client_batch_digest"] != client_batch_digest
               or r["masked_sum_digest"] != _masked_sum_digest(masked_sum) for r in responses):
            raise ReleaseAborted("privatisers certified different client uploads or masked sum")
        frame, successor = next(iter(frames)), next(iter(successors))
        for member_id, response in by_member.items():
            try:
                verify(self.public_identities[member_id].verification_key, response["signature"], frame)
            except Exception as exc:
                raise ReleaseAborted(f"invalid prepare signature from privatiser {member_id}") from exc
        prepare_certificate = tuple({"member_id": i, "signature": by_member[i]["signature"]}
                                    for i in live_members)

        def dispatch(phase, message):
            request_id = (self._send_per_member({i: {**message, "_benchmark_response_delay_ms":
                                                    delays[phase].get(i, 0.0)} for i in live_members})
                          if delays.get(phase) else self._send(live_members, message))
            rows = self._collect(request_id, len(live_members))
            phase_arrivals_ms[phase] = self._last_collect_arrivals_ms.copy()
            _require_member_responses(rows, live_members, {"commit": "committed", "open": "opening"}.get(phase, phase))
            return rows

        committed = dispatch("commit", {"command": "commit", "round_id": round_id,
                                         "frame_digest": frame, "successor_digest": successor,
                                         "prepare_certificate": prepare_certificate})
        ack = _commit_ack(frame, successor)
        for row in committed:
            member_id = int(row["member_id"])
            if row["ack"] != ack:
                raise ReleaseAborted(f"invalid commit acknowledgement from privatiser {member_id}")
            try:
                verify(self.public_identities[member_id].verification_key, row["signature"], ack)
            except Exception as exc:
                raise ReleaseAborted(f"invalid commit signature from privatiser {member_id}") from exc
        commit_certificate = tuple({"member_id": int(row["member_id"]), "signature": row["signature"]}
                                   for row in committed)
        opened = dispatch("open", {"command": "open", "round_id": round_id, "frame_digest": frame,
                                   "successor_digest": successor, "commit_certificate": commit_certificate})
        try:
            signed = tuple(OpeningResponse(int(row["member_id"]), row["aggregate_share"], row["signature"])
                           for row in sorted(opened, key=lambda r: r["member_id"]))
        except (KeyError, TypeError) as exc:
            raise ReleaseAborted("opening response is missing signed material") from exc
        witness = OpeningWitness(round_id, frame, successor, masked_sum, signed)
        control_bytes = sum(len(row.aggregate_share) + len(row.signature) + 8 for row in signed)
        control_bytes += len(live_members) * (32 + 32 + 32 + 64 + 32 + 64)
        return witness, control_bytes

    def run_round(
        self,
        client_vectors: Mapping[int, np.ndarray] | None = None,
        *,
        round_id: int,
        prepared_uploads: Sequence[ClientUpload | LWRClientUpload] | None = None,
        mode: str = MODE_FULL,
        sampling_probability: float = 0.5,
        noise_std: float = 0.0,
        offline_members: Sequence[int] = (),
        simulate_delivery_failure: bool = False,
        test_response_delays_ms: Mapping[str, Mapping[int, float]] | None = None,
        rng: np.random.Generator | None = None,
    ) -> RoundResult:
        if self.lwr_backend is not None:
            from .opalwr_integration import run_lwr_round
            return run_lwr_round(self, client_vectors, round_id=round_id, prepared_uploads=prepared_uploads,
                                 mode=mode, sampling_probability=sampling_probability, noise_std=noise_std,
                                 offline_members=offline_members, simulate_delivery_failure=simulate_delivery_failure,
                                 test_response_delays_ms=test_response_delays_ms, rng=rng)
        if self._closed:
            raise RuntimeError("committee is closed")
        if mode not in MODES:
            raise ValueError(f"unsupported mode: {mode}")
        if simulate_delivery_failure and mode != MODE_FULL:
            raise ValueError("delivery failure injection requires full_privatiser mode")
        if not 0.0 <= sampling_probability <= 1.0:
            raise ValueError("sampling_probability must be in [0, 1]")
        if noise_std < 0.0:
            raise ValueError("noise_std cannot be negative")
        if round_id < 0:
            raise ValueError("round_id cannot be negative")
        if (client_vectors is None) == (prepared_uploads is None):
            raise ValueError("provide client vectors or prepared uploads, not both")
        delays = test_response_delays_ms or {}
        if any(phase not in {"noise", "prepare", "commit", "open"}
               for phase in delays):
            raise ValueError("unknown benchmark response phase")
        for phase_delays in delays.values():
            for member_id, delay_ms in phase_delays.items():
                if (not isinstance(member_id, int)
                    or not 0 <= member_id < self.committee_size
                    or not math.isfinite(float(delay_ms))
                    or float(delay_ms) < 0):
                    raise ValueError("invalid benchmark response delay")
        self._verify_client_roster()

        rng = rng if rng is not None else np.random.default_rng(self.seed + round_id)
        normalized_vectors: dict[int, np.ndarray] = {}
        uploads_by_client: dict[int, ClientUpload] = {}
        if client_vectors is not None:
            if not client_vectors:
                raise ValueError("at least one client vector is required")
            for raw_client_id, vector in client_vectors.items():
                client_id = int(raw_client_id)
                if client_id < 0:
                    raise ValueError("client identifiers cannot be negative")
                if client_id in normalized_vectors:
                    raise ValueError("client identifiers must be unique after normalization")
                array = np.asarray(vector)
                if not np.issubdtype(array.dtype, np.integer):
                    raise ValueError("client updates must contain integers")
                array = array.astype(np.int64, copy=False)
                if np.any(array <= -(PRIME // 2)) or np.any(array >= PRIME // 2):
                    raise ValueError("client update exceeds the prototype field range")
                normalized_vectors[client_id] = array
            eligible_ids = tuple(sorted(normalized_vectors))
            first_shape = normalized_vectors[eligible_ids[0]].shape
            if len(first_shape) != 1:
                raise ValueError("client updates must be one-dimensional vectors")
            dimension = first_shape[0]
            if dimension == 0:
                raise ValueError("client updates cannot be empty")
            if any(normalized_vectors[i].shape != first_shape for i in eligible_ids):
                raise ValueError("all client vectors must have the same dimension")
            absolute_sum = np.sum(
                np.abs(np.stack([normalized_vectors[i] for i in eligible_ids])),
                axis=0,
                dtype=np.int64,
            )
            if np.any(absolute_sum >= PRIME // 2):
                raise ValueError("possible aggregate exceeds the prototype field range")
        else:
            assert prepared_uploads is not None
            if not prepared_uploads:
                raise ValueError("at least one prepared upload is required")
            for upload in prepared_uploads:
                if upload.client_id in uploads_by_client:
                    raise ValueError("eligible client identifiers must be unique")
                if upload.client_id < 0 or upload.roster_digest != self._roster_digest:
                    raise ValueError("prepared upload has invalid client or committee roster")
                if upload.sampling_probability != sampling_probability:
                    raise ValueError("prepared upload uses a different sampling probability")
                if len(upload.envelopes) != self.committee_size:
                    raise ValueError("prepared upload has the wrong number of shares")
                if not upload.masked_update or len(upload.masked_update) % 8:
                    raise ValueError("prepared upload has an invalid masked vector")
                uploads_by_client[upload.client_id] = upload
            eligible_ids = tuple(sorted(uploads_by_client))
            dimension = len(uploads_by_client[eligible_ids[0]].masked_update) // 8
            if any(
                len(upload.masked_update) != dimension * 8
                for upload in uploads_by_client.values()
            ):
                raise ValueError("prepared uploads have different dimensions")

        offline = {int(member_id) for member_id in offline_members}
        if any(member_id < 0 or member_id >= self.committee_size for member_id in offline):
            raise ValueError("offline member identifier is out of range")
        live_members = tuple(
            member_id
            for member_id in range(self.committee_size)
            if member_id not in offline
        )
        if len(live_members) < self.threshold:
            raise ReleaseAborted(
                f"only {len(live_members)} live privatisers; {self.threshold} required"
            )
        if mode == MODE_FULL and (
            3 * (self.max_corrupt_members + len(offline)) >= self.committee_size
            or len(live_members) < self._opening_threshold()
        ):
            raise ReleaseAborted("corruption and dropout bounds cannot certify an opening")
        live_points = tuple(member_id + 1 for member_id in live_members)
        h_min = self.threshold

        total_started = time.perf_counter()
        client_started = time.perf_counter()
        selected_ids: list[int] = []
        envelopes_by_member: list[list[bytes]] = [
            [] for _ in range(self.committee_size)
        ]
        generated_bytes = 0
        delivered_bytes = 0
        server_bytes = 0
        masked_updates: list[np.ndarray] = []
        client_prepare_samples: list[float] = []
        upload_ids_by_client: dict[int, bytes] = {}

        if client_vectors is not None:
            # Compatibility path for the existing benchmark harness. New
            # asynchronous uploads use ClientSigner.prepare_upload instead.
            for client_id in eligible_ids:
                one_client_started = time.perf_counter()
                update = normalized_vectors[client_id]
                selected = mode == MODE_PROTECTED_SUM or rng.random() < sampling_probability
                effective = update if selected else np.zeros_like(update)
                if selected:
                    selected_ids.append(client_id)
                mask = rng.integers(0, PRIME, size=dimension, dtype=np.int64)
                masked_update = (effective % PRIME + mask) % PRIME
                masked_updates.append(masked_update)
                masked_update_bytes = masked_update.astype(">i8").nbytes
                generated_bytes += masked_update_bytes
                delivered_bytes += masked_update_bytes
                server_bytes += masked_update_bytes
                shares = share_vector(
                    mask,
                    threshold=self.threshold,
                    n_shares=self.committee_size,
                    rng=rng,
                )
                upload_id = secrets.token_bytes(16)
                upload_ids_by_client[client_id] = upload_id
                for member_id, share in enumerate(shares):
                    envelope = seal(
                        self.public_identities[member_id].encryption_key,
                        _encode_share(share),
                        aad=client_share_aad(upload_id, client_id, member_id),
                    )
                    envelopes_by_member[member_id].append(envelope)
                    generated_bytes += len(envelope)
                    if member_id in live_members:
                        delivered_bytes += len(envelope)
                client_prepare_samples.append(
                    (time.perf_counter() - one_client_started) * 1_000.0
                )
            client_prepare_serial_ms = (
                time.perf_counter() - client_started
            ) * 1_000.0
            client_prepare_mean_ms = float(np.mean(client_prepare_samples))
            client_prepare_p95_ms = float(np.percentile(client_prepare_samples, 95))
        else:
            # These bytes were created and signed before this aggregation.
            for client_id in eligible_ids:
                upload = uploads_by_client[client_id]
                upload_ids_by_client[client_id] = upload.upload_id
                masked_updates.append(
                    np.frombuffer(upload.masked_update, dtype=">i8").astype(np.int64)
                )
                generated_bytes += len(upload.masked_update) + len(upload.signature)
                delivered_bytes += len(upload.masked_update) + len(upload.signature)
                server_bytes += len(upload.masked_update) + len(upload.signature)
                for member_id, envelope in enumerate(upload.envelopes):
                    envelopes_by_member[member_id].append(envelope)
                    generated_bytes += len(envelope)
                    if member_id in live_members:
                        delivered_bytes += len(envelope)
            client_prepare_serial_ms = 0.0
            client_prepare_mean_ms = 0.0
            client_prepare_p95_ms = 0.0

        post_upload_started = time.perf_counter()
        prepare_started = time.perf_counter()
        phase_arrivals_ms: dict[str, dict[int, float]] = {}
        noise_inputs: tuple[dict[str, Any], ...] = ()
        noise_submission_bytes = 0
        if mode == MODE_FULL:
            noise_message = {
                "command": "noise_prepare",
                "round_id": int(round_id),
                "dimension": dimension,
                "noise_std": float(noise_std),
                "h_min": h_min,
                "live_points": live_points,
            }
            noise_id = (
                self._send_per_member({
                    member_id: {
                        **noise_message,
                        "_benchmark_response_delay_ms": delays["noise"].get(member_id, 0.0),
                    }
                    for member_id in live_members
                })
                if delays.get("noise") else self._send(live_members, noise_message)
            )
            noise_responses = self._collect(noise_id, len(live_members))
            phase_arrivals_ms["noise"] = self._last_collect_arrivals_ms.copy()
            _require_member_responses(noise_responses, live_members, "noise input")
            ordered_noise = sorted(noise_responses, key=lambda row: row["member_id"])
            for response in ordered_noise:
                member_id = int(response["member_id"])
                masked_noise = response["masked_noise"]
                envelopes = tuple(response["envelopes"])
                if (
                    len(masked_noise) != dimension * 8
                    or len(envelopes) != self.committee_size
                ):
                    raise ReleaseAborted("malformed protected noise input")
                submission_digest = _noise_submission_digest(
                    int(round_id), member_id, live_points, masked_noise, envelopes
                )
                try:
                    verify(
                        self.public_identities[member_id].verification_key,
                        response["signature"],
                        submission_digest,
                    )
                except Exception as exc:
                    raise ReleaseAborted(
                        f"invalid protected noise signature from privatiser {member_id}"
                    ) from exc
                masked_updates.append(
                    np.frombuffer(masked_noise, dtype=">i8").astype(np.int64)
                )
                noise_submission_bytes += (
                    len(masked_noise)
                    + sum(len(envelope) for envelope in envelopes)
                    + len(response["signature"])
                )
            noise_inputs = tuple(
                {
                    "member_id": int(response["member_id"]),
                    "masked_noise": response["masked_noise"],
                    "envelopes": tuple(response["envelopes"]),
                    "signature": response["signature"],
                }
                for response in ordered_noise
            )
        masked_sum = aggregate_vectors(masked_updates)
        masked_sum_bytes = masked_sum.astype(">i8").tobytes()
        expected_masked_sum_digest = _masked_sum_digest(masked_sum_bytes)
        expected_client_batch_digest = (
            _client_batch_digest(
                [client_upload_digest(uploads_by_client[i]) for i in eligible_ids]
            )
            if prepared_uploads is not None
            else _ZERO_DIGEST
        )
        common_prepare = {
            "command": "prepare",
            "round_id": int(round_id),
            "mode": mode,
            "eligible_ids": eligible_ids,
            "upload_ids": tuple(upload_ids_by_client[i] for i in eligible_ids),
            "client_uploads": (
                tuple(uploads_by_client[i] for i in eligible_ids)
                if prepared_uploads is not None
                else None
            ),
            "masked_sum": masked_sum_bytes,
            "dimension": dimension,
            "live_points": live_points,
            "h_min": h_min,
            "threshold": self.threshold,
            "sampling_probability": float(sampling_probability),
            "noise_std": float(noise_std),
            "noise_inputs": noise_inputs,
        }
        request_id = self._send_per_member(
            {
                member_id: {
                    **common_prepare,
                    "envelopes": envelopes_by_member[member_id],
                    "_benchmark_response_delay_ms": delays.get("prepare", {}).get(member_id, 0.0),
                }
                for member_id in live_members
            }
        )
        responses = self._collect(request_id, len(live_members))
        phase_arrivals_ms["prepare"] = self._last_collect_arrivals_ms.copy()
        _require_member_responses(responses, live_members, "prepared")
        committee_prepare_ms = (time.perf_counter() - prepare_started) * 1_000.0

        response_by_member = {
            int(response["member_id"]): response for response in responses
        }
        frame_digest: bytes | None = None
        committee_bytes = noise_submission_bytes + (
            sum(int(response["dimension"]) * 8 for response in responses)
            if mode != MODE_FULL else 0
        )

        certification_started = time.perf_counter()
        opening_witness: OpeningWitness | None = None
        opening_verification_ms = 0.0
        opening_witness_bytes = 0
        if mode == MODE_FULL:
            opening_witness, control_bytes = self._certify_release(
                round_id=int(round_id), responses=responses, live_members=live_members,
                masked_sum=masked_sum_bytes, client_batch_digest=expected_client_batch_digest,
                delays=delays, phase_arrivals_ms=phase_arrivals_ms,
            )
            frame_digest = opening_witness.frame_digest
            opening_witness_bytes = opening_witness.byte_size()
            committee_bytes += control_bytes
        certification_ms = (time.perf_counter() - certification_started) * 1_000.0

        reconstruction_started = time.perf_counter()
        if opening_witness is not None:
            aggregate = verify_opening_witness(
                opening_witness,
                self.public_identities,
                allowed_member_ids=live_members,
                threshold=self.threshold,
                max_corrupt_members=self.max_corrupt_members,
                sharing_proved=self._sharing_proved(),
            )
        else:
            aggregate_shares: list[tuple[int, np.ndarray]] = []
            for member_id in live_members:
                response = response_by_member[member_id]
                share = np.frombuffer(response["aggregate_share"], dtype=">i8").astype(
                    np.int64
                )
                if share.size != dimension:
                    raise ReleaseAborted(
                        f"privatiser {member_id} returned the wrong vector dimension"
                    )
                aggregate_shares.append((member_id + 1, share))
            aggregate_mask = reconstruct_vector(aggregate_shares)
            aggregate = decode_signed((masked_sum - aggregate_mask) % PRIME)
        reconstruction_ms = (time.perf_counter() - reconstruction_started) * 1_000.0
        if opening_witness is not None:
            # Included in reconstruction_ms for continuity with earlier results.
            opening_verification_ms = reconstruction_ms
        post_upload_ms = (time.perf_counter() - post_upload_started) * 1_000.0
        harness_total_ms = (time.perf_counter() - total_started) * 1_000.0

        result = RoundResult(
            aggregate=aggregate,
            # This is simulation ground truth for tests and must not be exposed
            # to the server in a deployment of hidden sampling.
            simulation_selected_client_ids=tuple(selected_ids),
            frame_digest=frame_digest,
            opening_witness=opening_witness,
            phase_arrivals_ms=phase_arrivals_ms,
            metrics=RoundMetrics(
                mode=mode,
                committee_size=self.committee_size,
                live_members=len(live_members),
                threshold=self.threshold,
                eligible_clients=len(eligible_ids),
                selected_clients=len(selected_ids) if client_vectors is not None else None,
                dimension=dimension,
                client_prepare_serial_ms=client_prepare_serial_ms,
                client_prepare_mean_ms=client_prepare_mean_ms,
                client_prepare_p95_ms=client_prepare_p95_ms,
                committee_prepare_ms=committee_prepare_ms,
                certification_ms=certification_ms,
                reconstruction_ms=reconstruction_ms,
                opening_verification_ms=opening_verification_ms,
                opening_witness_bytes=opening_witness_bytes,
                post_upload_ms=post_upload_ms,
                harness_total_ms=harness_total_ms,
                client_bytes_generated=generated_bytes,
                client_bytes_delivered=delivered_bytes,
                client_bytes_to_server=server_bytes,
                committee_bytes_to_server=committee_bytes,
            ),
        )
        if simulate_delivery_failure:
            # The state transition is already committed.  Retain exactly one
            # immutable certified result for idempotent redelivery; callers
            # must not rerun the round or roll back its privacy charge.
            self._committed_deliveries[int(round_id)] = result
            raise ReleaseDeliveryPending(
                "delivery interrupted after commit; redeliver the same certified release"
            )
        return result

    def close(self) -> None:
        if self._closed:
            return
        member_ids = tuple(i for i, process in enumerate(self._processes) if process.is_alive())
        previous_timeout = self.timeout_s
        self.timeout_s = min(previous_timeout, 5.0)
        try:
            if member_ids:
                request_id = self._send_test_control(member_ids, {"command": "stop"})
                self._collect(request_id, len(member_ids))
        except (ReleaseAborted, BrokenPipeError, EOFError, OSError):
            # Cleanup must not replace the original native-failure diagnosis.
            pass
        finally:
            self.timeout_s = previous_timeout
            for process in self._processes:
                process.join(timeout=5.0)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1.0)
            for sender in self._request_senders + self._test_control_senders:
                sender.close()
            self._closed = True
