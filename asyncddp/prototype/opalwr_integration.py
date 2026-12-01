"""Coordinator for the opt-in LWR reference path through existing worker gates."""

from __future__ import annotations

import math
import time

from .crypto import verify
from .opalwr_backend import LWRClientUpload, batch_digest, pack_vector, sum_masked
from .protocol import (
    MODE_FULL, ReleaseAborted, ReleaseDeliveryPending, RoundMetrics, RoundResult,
    _require_member_responses, verify_opening_witness,
)


def _upload_bytes(upload):
    # Canonical logical payload bytes, not Python pickle/framing overhead.
    return (32 * 3 + 1 + 8 + 16 + 8 + 8 * len(upload.masked_input) + 8 + 64
            + sum(8 + len(envelope) for envelope in upload.envelopes)
            + (len(upload.seed_proof.encoded()) if upload.seed_proof is not None else 0))


def run_lwr_round(committee, client_vectors, *, round_id, prepared_uploads, mode,
                  sampling_probability, noise_std, offline_members,
                  simulate_delivery_failure, test_response_delays_ms, rng):
    if committee._closed:
        raise RuntimeError("committee is closed")
    if mode != MODE_FULL:
        raise ValueError("LWR reference path requires full_privatiser mode")
    if client_vectors is not None or not prepared_uploads:
        raise ValueError("LWR path requires separately signed prepared uploads, not server-held client vectors")
    if rng is not None:
        raise ValueError("LWR client preparation uses its own OS-backed randomness")
    if (not isinstance(round_id, int) or isinstance(round_id, bool) or not 0 <= round_id < 1 << 64
            or sampling_probability != committee.certified_sampling_probability
            or noise_std != committee.certified_noise_std):
        raise ValueError("LWR round differs from the certified fixed policy")
    delays = test_response_delays_ms or {}
    if any(phase not in {"buffer", "noise", "prepare", "commit", "open"} for phase in delays):
        raise ValueError("unknown benchmark response phase")
    for rows in delays.values():
        if any(not isinstance(i, int) or not 0 <= i < committee.committee_size
               or not math.isfinite(float(delay)) or delay < 0 for i, delay in rows.items()):
            raise ValueError("invalid benchmark response delay")
    setup = committee.lwr_client_setup()
    transport = setup.backend.transport(setup.roster.public_identities, setup.roster.threshold)
    if any(not isinstance(u, LWRClientUpload) for u in prepared_uploads):
        raise ValueError("LWR path requires LWRClientUpload bundles")
    uploads = tuple(sorted(prepared_uploads, key=lambda u: u.client_id))
    ids = tuple(u.client_id for u in uploads)
    if len(set(ids)) != len(ids):
        raise ValueError("eligible client identifiers must be unique")
    offline = set(offline_members)
    collection = committee.open_lwr_collection(round_id, offline_members=offline)
    live = tuple(i for i in range(committee.committee_size) if i not in offline)
    points = tuple(i + 1 for i in live)
    if len(uploads) + len(live) > setup.backend.codec.max_inputs:
        raise ValueError("client and noise inputs exceed the fixed LWR codec count")
    if any(u.protected_input.collection_label != collection.label for u in uploads):
        raise ReleaseAborted("prepared upload uses a stale or different collection label")
    started = time.perf_counter()
    arrivals = {}
    common = {"round_id": round_id, "collection_label": collection.label,
              "dimension": setup.backend.generator.output_dimension,
              "threshold": committee.threshold, "h_min": committee.threshold,
              "sampling_probability": sampling_probability, "noise_std": noise_std,
              "live_points": points, "mode": MODE_FULL,
              "eligible_ids": ids, "client_uploads": uploads}

    def dispatch(phase, message):
        request_id = (committee._send_per_member({i: {**message, "_benchmark_response_delay_ms":
                                                     delays[phase].get(i, 0.0)} for i in live})
                      if delays.get(phase) else committee._send(live, message))
        rows = committee._collect(request_id, len(live))
        arrivals[phase] = committee._last_collect_arrivals_ms.copy()
        _require_member_responses(rows, live, phase)
        return sorted(rows, key=lambda r: r["member_id"])

    voted = dispatch("buffer", {**common, "command": "buffer_prepare"})
    buffer_digests = {r["buffer_digest"] for r in voted}
    if len(buffer_digests) != 1:
        raise ReleaseAborted("privatisers certified different client buffers")
    buffer_digest = next(iter(buffer_digests))
    for row in voted:
        try:
            verify(committee.public_identities[row["member_id"]].verification_key,
                   row["signature"], buffer_digest)
        except Exception as exc:
            raise ReleaseAborted("invalid LWR buffer certificate") from exc
    certificate = tuple((r["member_id"], r["signature"]) for r in voted)
    rows = dispatch("noise", {**common, "command": "noise_prepare", "buffer_certificate": certificate})
    noise = tuple(row["lwr_noise"] for row in rows)
    for item, member_id in zip(noise, live):
        try:
            if item.sender_role != "noise" or item.sender_id != member_id:
                raise ValueError("noise sender differs from live set")
            verify(committee.public_identities[member_id].verification_key,
                   item.signature, transport.upload_digest(item))
        except Exception as exc:
            raise ReleaseAborted("invalid protected LWR noise input") from exc
    protected = tuple(u.protected_input for u in uploads)
    masked_sum = pack_vector(sum_masked([u.masked_input for u in (*protected, *noise)],
                                        setup.backend.generator.mask_modulus))
    prepared = dispatch("prepare", {**common, "command": "prepare", "noise_inputs": noise,
                                     "masked_sum": masked_sum})
    prepare_ms = (time.perf_counter() - started) * 1000
    certification_started = time.perf_counter()
    witness, control_bytes = committee._certify_release(
        round_id=round_id, responses=prepared, live_members=live, masked_sum=masked_sum,
        client_batch_digest=batch_digest(protected, transport), delays=delays, phase_arrivals_ms=arrivals,
    )
    certification_ms = (time.perf_counter() - certification_started) * 1000
    reconstruction_started = time.perf_counter()
    aggregate = verify_opening_witness(witness, committee.public_identities, allowed_member_ids=live,
                                        threshold=committee.threshold, max_corrupt_members=committee.max_corrupt_members,
                                        lwr_backend=setup.backend, input_count=len(uploads) + len(noise),
                                        sharing_proved=setup.backend.seed_proof_config is not None)
    reconstruction_ms = (time.perf_counter() - reconstruction_started) * 1000
    elapsed = (time.perf_counter() - started) * 1000
    client_bytes = sum(_upload_bytes(u.protected_input) + 8 + 32 + 32 + 8 for u in uploads)
    committee_bytes = (control_bytes + sum(_upload_bytes(u) for u in noise)
                       + len(voted) * (32 + 64 + 8))
    metrics = RoundMetrics(
        MODE_FULL, committee.committee_size, len(live), committee.threshold, len(uploads), None,
        setup.backend.generator.output_dimension, 0.0, 0.0, 0.0, prepare_ms, certification_ms,
        reconstruction_ms, reconstruction_ms, witness.byte_size(), elapsed, elapsed,
        client_bytes, client_bytes * (1 + len(live)), client_bytes, committee_bytes,
        backend=("lwr_lazer_seed_proof" if setup.backend.seed_proof_config is not None else "lwr_reference"),
        seed_dimension=setup.backend.generator.seed_dimension,
    )
    result = RoundResult(aggregate, (), witness.frame_digest, metrics, witness, arrivals)
    if simulate_delivery_failure:
        committee._committed_deliveries[round_id] = result
        raise ReleaseDeliveryPending("delivery interrupted after commit; redeliver the same certified release")
    return result
