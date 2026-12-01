"""Separate native LaZer experiment for one protected finite-Gaussian draw.

The laboratory authority freezes hidden coins before an ideal public challenge.
It is not a quorum, threshold beacon, live admission service, or DP accountant.
Both commitment keys and the finite seedspace are teaching fixtures, without
approved SIS/LWR security. Unit process fixtures are never native proof evidence.
"""

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import secrets
import statistics
import struct
import subprocess
import sys
import time
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

if __package__:
    from . import opa_hash_lookup as hash_runner
else:
    import opa_hash_lookup as hash_runner

share = hash_runner.share
arithmetic = share.arithmetic
noise = importlib.import_module(arithmetic.MATH_PACKAGE + ".opalwr_verifiable_noise")
sampler = importlib.import_module(arithmetic.MATH_PACKAGE + ".verifiable_noise_sampler")
DemoError = arithmetic.DemoError
DEFAULT_PARAMETERS = Path(__file__).resolve().parent / ".build" / "opa-verifiable-noise-context-v3"
PARAMETER_FILENAME = "opa_verifiable_noise_params"
MIN_NATIVE_STACK_BYTES = 64 << 20
TRIAL_CASES = (
    "valid", "changed_challenge", "changed_coin_commitment", "changed_masked_input",
    "changed_label", "changed_upload_id", "changed_metadata", "changed_buffer",
    "changed_descriptor", "changed_live_points", "changed_round",
    "changed_share_commitment", "changed_proof_byte", "truncated_proof",
    "appended_proof_byte", "empty_proof",
)
INTERVAL_ATTACK_CASES = ("omitted_interval_lower", "omitted_interval_upper")
STATE_REASONS = {
    "challenge_before_freeze": "ordering_precheck_rejected",
    "freeze": "commitment_frozen",
    "challenge_cached": "cached_single_challenge",
    "replace_frozen_commitment": "frozen_state_precheck_rejected",
    "replace_frozen_context": "frozen_state_precheck_rejected",
    "changed_descriptor": "profile_precheck_rejected",
    "wrong_scale": "profile_precheck_rejected",
    "valid_admission": "native_receipt_new",
    "cached_retry": "cached_without_native_reverify",
    "replace_verified_input": "retry_precheck_rejected",
    "replace_verified_proof": "retry_precheck_rejected",
}


def experiment_setup():
    return arithmetic.RelationSetup(
        arithmetic.LWRMaskGenerator(257, 44, ((23, 7),)),
        arithmetic.LWRCodec(11, 44, 2, 2), 2, 3,
    )


def experiment_table():
    return sampler.build_gaussian_table(Fraction(1), 4, 8)


def experiment_coin_key():
    """Deterministic PUBLIC 2x8/2x128 fixture, not approved SIS parameters."""
    modulus, rows, width, opening_bits = 65537, 2, 8, 128
    cutoff = (1 << 32) // modulus * modulus
    values, counter = [], 0
    while len(values) < rows * (width + opening_bits):
        block = hashlib.shake_256(
            b"pace-verifiable-noise-PUBLIC-COIN-KEY-v1" + counter.to_bytes(8, "big")
        ).digest(4)
        counter += 1
        value = int.from_bytes(block, "big")
        if value < cutoff:
            values.append(value % modulus)
    message = tuple(tuple(values[j * width:(j + 1) * width]) for j in range(rows))
    offset = rows * width
    randomness = tuple(
        tuple(values[offset + j * opening_bits:offset + (j + 1) * opening_bits])
        for j in range(rows)
    )
    return share.binding.ShareCommitmentKey(modulus, 256, 1, message, randomness)


def experiment_context(*, base=None):
    if base is None:
        base = arithmetic.InputContext(
            os.urandom(32), os.urandom(32), "noise", 7, os.urandom(16), os.urandom(32)
        )
    return noise.NoiseContext(base, 1, os.urandom(32), os.urandom(32), (1, 2, 3))


def profile_statement(challenge=0):
    """Static zero targets; sampler/challenge metadata is still correctly bound."""
    table, key = experiment_table(), experiment_coin_key()
    context = noise.NoiseContext(
        arithmetic.InputContext(bytes(32), bytes(32), "noise", 7, bytes(16), bytes(32)),
        1, bytes(32), bytes(32), (1, 2, 3),
    )
    commitment = (0, 0)
    raw = arithmetic.InputStatement(
        experiment_setup(), context.input_context(table, key, commitment, challenge), (0,)
    )
    bound = share.binding.ShareBoundStatement(raw, share.experiment_key(), ((0, 0),) * 3)
    return noise.NoiseStatement(bound, context, table, key, commitment, challenge)


def _key_description(key):
    return {
        "key_digest": key.public_digest().hex(), "modulus": key.modulus,
        "message_bits": len(key.message_matrix[0]), "rows": len(key.message_matrix),
        "opening_bits": key.opening_bits, "approved_binding_security": False,
        "key_generation": "fixed PUBLIC teaching fixture, not authenticated production setup",
    }


def describe_profile():
    statement = profile_statement()
    system = noise.compile_noise_slice(statement)
    error = statement.table.error_bound
    return {
        "scope": noise.NOISE_SCOPE,
        "complete_input_validity": False, "live_admission_enabled": False,
        "exact_concrete_hash_relation": True,
        "missing_constraints": [
            "approved commitment/LWR/proof parameters and authenticated key generation",
            "joint simulation/extraction with OPA messages",
            "distributed uniform unpredictable challenge generation and agreed state",
            "full-vector sampler error and privacy-accountant integration",
        ],
        "upstream_revision": arithmetic.profile.UPSTREAM_REVISION,
        "profile_digest": system.profile_digest(), "ring_degree": system.ring_degree,
        "proof_modulus": system.proof_modulus, "rows": system.native_rows,
        "binary_columns": system.native_columns, "setup": statement.submission.input.setup.public_data(),
        "statement_binding": system.statement_binding.profile_data(),
        "proof_setup_policy": arithmetic.PROOF_SETUP_POLICY,
        "commitment": _key_description(statement.submission.key),
        "coin_commitment": _key_description(statement.coin_key),
        "sampler": {**statement.table.public_data(), "table_digest": statement.table.digest().hex(),
                    "error_bound": {"numerator": error.numerator, "denominator": error.denominator}},
        "hash_lookup": hash_runner.lookup.hash_lookup_data(statement.submission.input.setup),
        "challenge_binding": "four-case XOR selectors; fixed matrix for every 8-bit challenge",
        "noise_admission_model": "in-memory freeze/challenge/cache with an ideal OS-random challenge; no quorum or threshold beacon",
        "distribution_scope": "finite sampler/submission consistency; no abort-conditioned distribution or end-to-end DP claim",
        "validation_policy": "unit process fixtures are not native cryptographic evidence",
        "generator_policy": "binary partitions remain in Ajtai; no BDLOP binary constraints",
    }


def prepare_parameters(root, destination, sage, timeout):
    arithmetic.prepare_binary_profile(
        root, destination, noise.compile_noise_slice(profile_statement()), describe_profile(),
        PARAMETER_FILENAME, sage, timeout,
    )


def check_parameters(directory):
    return arithmetic.check_binary_profile(directory, describe_profile(), PARAMETER_FILENAME)


class NoiseNativeBackend(arithmetic.ArithmeticNativeBackend):
    parameter_filename = PARAMETER_FILENAME
    check_parameters = staticmethod(check_parameters)
    compile_statement = staticmethod(noise.compile_noise_slice)
    witness_assignment = staticmethod(noise.noise_assignment)


def prepare_worker_stack(*, resource_api=None):
    """Require enough stack for the pinned native prover before loading it.

    Its Schwartz--Zippel accumulator uses a large stack VLA for this profile.
    Change only the worker's soft limit, preserving its original hard limit.
    The injected resource API lets tests exercise this seam without changing
    their process limits or calling a native prover. Non-worker modes never
    import resource.
    """
    if resource_api is None:
        try:
            resource_api = importlib.import_module("resource")
        except ImportError as error:
            raise DemoError(
                "Native noise worker stack preflight failed: resource module unavailable"
            ) from error
    try:
        soft, hard = resource_api.getrlimit(resource_api.RLIMIT_STACK)
    except (OSError, ValueError) as error:
        raise DemoError(f"Cannot read native worker stack limit: {error}") from error
    if soft == resource_api.RLIM_INFINITY or soft >= MIN_NATIVE_STACK_BYTES:
        return
    if hard != resource_api.RLIM_INFINITY and hard < MIN_NATIVE_STACK_BYTES:
        raise DemoError(
            f"Native worker stack hard limit is below required 64 MiB ({hard} bytes); "
            "increase the permitted stack limit before running this experiment"
        )
    try:
        resource_api.setrlimit(resource_api.RLIMIT_STACK, (MIN_NATIVE_STACK_BYTES, hard))
    except (OSError, ValueError) as error:
        raise DemoError(f"Cannot raise native worker stack soft limit to 64 MiB: {error}") from error
    try:
        actual_soft, _ = resource_api.getrlimit(resource_api.RLIMIT_STACK)
    except (OSError, ValueError) as error:
        raise DemoError(f"Cannot verify native worker stack after setrlimit: {error}") from error
    if actual_soft != resource_api.RLIM_INFINITY and actual_soft < MIN_NATIVE_STACK_BYTES:
        raise DemoError(
            f"Native worker stack after setrlimit is below required 64 MiB ({actual_soft} bytes)"
        )


def _changed(value):
    return bytes([value[0] ^ 1]) + value[1:]


def _retarget(statement, **changes):
    """Mutate public fields while keeping the required input metadata binding."""
    context = changes.get("context", statement.context)
    table = changes.get("table", statement.table)
    commitment = changes.get("coin_commitment", statement.coin_commitment)
    challenge = changes.get("challenge", statement.challenge)
    submission = changes.get("submission", statement.submission)
    submission = replace(submission, input=replace(
        submission.input,
        context=context.input_context(table, statement.coin_key, commitment, challenge),
    ))
    return replace(statement, **{**changes, "submission": submission})


def interval_attack_case(statement, witness, side):
    """Construct private counterexample data; this helper performs no ZK calls."""
    if side not in ("lower", "upper"):
        raise ValueError("interval side must be lower or upper")
    values = noise.noise_assignment(statement, witness)
    uniform = witness.pad ^ statement.challenge
    selected = statement.table.sample(uniform) + (1 if side == "lower" else -1)
    if not -statement.table.support <= selected <= statement.table.support:
        raise DemoError("Interval attack fixture has no neighbouring support value")
    setup = statement.submission.input.setup
    values["value:0"] = selected % setup.codec.application_modulus
    encoded = setup.codec.encode((selected,), padding=witness.submission.input.padding)[0]
    total = encoded + values["lwr_mask:0"] + values["hash_mask:0"]
    values["masked_quotient:0"] = total // setup.generator.mask_modulus
    forged = _retarget(statement, submission=replace(
        statement.submission, input=replace(
            statement.submission.input, masked_input=(total % setup.generator.mask_modulus,)
        ),
    ))
    index = selected + statement.table.support
    values.update({f"noise:selector:{j}": int(j == index)
                   for j in range(2 * statement.table.support + 1)})
    values["noise:slack_lower"] = 0 if side == "lower" else uniform - statement.table.cuts[index]
    values["noise:slack_upper"] = 0 if side == "upper" else statement.table.cuts[index + 1] - 1 - uniform
    old = hash_runner.lookup.compile_hash_bound_slice(forged.submission)
    old.encode_witness({v.name: values[v.name] for v in old.variables})
    system = noise.compile_noise_slice(forged)
    failed_row = "noise:interval_" + side
    try:
        system.encode_witness(values)
    except arithmetic.relation.RelationViolation as error:
        if failed_row not in str(error):
            raise DemoError("Interval attack failed an unrelated constraint") from error
    else:
        raise DemoError("Full sampler relation accepted the incorrect protected value")
    weakened = replace(system, equations=tuple(
        replace(row, terms=(), target=0) if row.name == failed_row else row
        for row in system.equations
    ))
    weakened.encode_witness(values)  # Every other row, including the other interval, holds.
    return forged, values, failed_row


def wrong_interval_trial(backend, statement, witness, side):
    """Generate an actual omitted-row proof, then use the FULL native verifier."""
    forged, values, failed_row = interval_attack_case(statement, witness, side)
    system, matrix, target = backend.relation(forged)
    weakened = replace(system, equations=tuple(
        replace(row, terms=(), target=0) if row.name == failed_row else row
        for row in system.equations
    ))
    bits = weakened.encode_witness(values)
    omitted = 0
    for index, row in enumerate(system.equations):
        if row.name == failed_row:
            omitted += 1
            for column, _ in row.terms:
                matrix.set_elem(0, index, column, 0)
            target.set_elem(0, index, 0)
    if omitted != 1:
        raise DemoError("Interval attack must omit exactly one prescribed row")
    matrix.redc()
    target.redc()
    private = backend.private_vector(system)
    for column, bit in enumerate(bits):
        private.set_elem(bit, column, 0)
    prover = backend.lazer.lin_prover_state_t(backend.proof_setup_seed, backend.params)
    prover.set_statement(matrix, target)
    prover.set_witness(private)
    started = time.perf_counter()
    proof = prover.prove()
    elapsed = (time.perf_counter() - started) * 1000
    if not isinstance(proof, bytes) or not 0 < len(proof) <= arithmetic.MAX_ARITHMETIC_PROOF_BYTES:
        raise DemoError("Omitted-interval prover returned no bounded native proof")
    outcome = backend.verify(forged, proof)
    if outcome["accepted"] or outcome["reason"] != "native_verifier_rejected":
        raise DemoError("Full native verifier failed to reject the omitted interval row")
    return {
        "verify": outcome, "forged_proof_bytes": len(proof), "forged_prove_ms": elapsed,
        "legacy_rows_satisfied": True, "full_relation_violated": True,
        "prover_omitted_rows": omitted,
    }


def _expect_precheck(operation, expected):
    try:
        operation()
    except ValueError as error:
        if expected not in str(error):
            raise DemoError("State check failed for an unrelated reason") from error
    else:
        raise DemoError("State precheck unexpectedly accepted a changed request")


def _finish_state_checks(authority, statement, proof, backend, checks):
    context = statement.context
    changed_commitment = ((statement.coin_commitment[0] + 1) % statement.coin_key.modulus,
                          *statement.coin_commitment[1:])
    changed_context = replace(context, buffer_digest=_changed(context.buffer_digest))
    _expect_precheck(lambda: authority.freeze(context, changed_commitment), "already frozen")
    checks["replace_frozen_commitment"] = {"checked": True, "reason": STATE_REASONS["replace_frozen_commitment"]}
    _expect_precheck(lambda: authority.freeze(changed_context, statement.coin_commitment), "already frozen")
    checks["replace_frozen_context"] = {"checked": True, "reason": STATE_REASONS["replace_frozen_context"]}
    descriptor = _retarget(statement, context=replace(
        context, descriptor_digest=_changed(context.descriptor_digest)
    ))
    scale = _retarget(statement, table=sampler.build_gaussian_table(Fraction(2), 4, 8))
    for name, changed in (("changed_descriptor", descriptor), ("wrong_scale", scale)):
        _expect_precheck(lambda: authority.check_statement(changed), "differs from the frozen")
        checks[name] = {"checked": True, "reason": STATE_REASONS[name]}
    calls = []

    def verify(public, candidate):
        calls.append(None)
        return backend.verify(public, candidate)

    if authority.verify_once(statement, proof, verify) != "new" or len(calls) != 1:
        raise DemoError("New noise receipt did not invoke the native verifier exactly once")
    checks["valid_admission"] = {"checked": True, "reason": STATE_REASONS["valid_admission"], "native_verifier_calls": 1}
    if authority.verify_once(statement, proof, verify) != "cached" or len(calls) != 1:
        raise DemoError("Cached retry incorrectly obtained another native verification")
    checks["cached_retry"] = {"checked": True, "reason": STATE_REASONS["cached_retry"], "native_verifier_calls": 0}
    raw = statement.submission.input
    changed_input = _retarget(statement, submission=replace(
        statement.submission, input=replace(raw, masked_input=((raw.masked_input[0] + 1) % 44,))
    ))
    for name, public, candidate in (
        ("replace_verified_input", changed_input, proof),
        ("replace_verified_proof", statement, _changed(proof)),
    ):
        _expect_precheck(lambda: authority.verify_once(public, candidate, verify), "retry must reuse")
        if len(calls) != 1:
            raise DemoError("Replacement request bypassed the verified-retry precheck")
        checks[name] = {"checked": True, "reason": STATE_REASONS[name]}


def _opening_checks(transport, identities, sender_public, sender, statement, witness):
    """Actual signatures, AEAD and commitment openings; no LaZer calls here."""
    crypto = importlib.import_module(arithmetic.MATH_PACKAGE + ".crypto")
    delivery = importlib.import_module(arithmetic.MATH_PACKAGE + ".opalwr_bound_transport")
    upload = transport.prepare(statement, witness, sender)
    label = statement.input.context.collection_label

    def receiver(index):
        return delivery.ShareBoundReceiver(
            transport, identities[index][1], {("noise", 7): sender_public.verification_key}
        )

    for index in range(len(identities)):
        received = receiver(index).decrypt_and_check_opening(upload, expected_label=label)
        if (*received.lwr.values, *received.hash_mask.values) != witness.input.recipient_shares[index]:
            raise DemoError("Valid recipient received a different proved share")
    checks = {"valid_all_recipients": {"checked": True, "recipients": len(identities)}}
    aad = transport.envelope_context(statement, 0)
    plaintext = crypto.open_envelope(identities[0][1].decryption_key, upload.envelopes[0], aad=aad)
    wrong_share = bytearray(plaintext)
    struct.pack_into(
        ">Q", wrong_share, len(aad) + 16,
        (witness.input.recipient_shares[0][0] + 1) % transport.key.share_modulus,
    )
    wrong_opening = bytearray(plaintext)
    wrong_opening[-1] ^= 1

    def resign(envelopes):
        unsigned = replace(upload, envelopes=tuple(envelopes), signature=b"")
        return replace(unsigned, signature=crypto.sign(sender.signing_key, unsigned.signing_digest()))

    forged = {}
    for name, data in (("signed_wrong_share", wrong_share), ("signed_wrong_opening", wrong_opening)):
        envelopes = list(upload.envelopes)
        envelopes[0] = crypto.seal(identities[0][0].encryption_key, bytes(data), aad=aad)
        forged[name] = resign(envelopes)
    forged["signed_swapped_envelopes"] = resign((upload.envelopes[1], upload.envelopes[0], upload.envelopes[2]))
    for name, candidate in forged.items():
        crypto.verify(sender_public.verification_key, candidate.signature, candidate.signing_digest())
        expected = "signature or encrypted opening failed" if name == "signed_swapped_envelopes" else "decrypted shares do not open"
        _expect_precheck(lambda: receiver(0).decrypt_and_check_opening(candidate, expected_label=label), expected)
        checks[name] = {"checked": True, "reason": "aead_rejected" if name == "signed_swapped_envelopes" else "commitment_mismatch"}
    replay = receiver(0)
    replay.decrypt_and_check_opening(upload, expected_label=label)
    _expect_precheck(lambda: replay.decrypt_and_check_opening(upload, expected_label=label), "already received")
    checks["replay"] = {"checked": True, "reason": "duplicate_id"}
    return checks


def native_trial(root, parameters):
    prepare_worker_stack()
    crypto = importlib.import_module(arithmetic.MATH_PACKAGE + ".crypto")
    delivery = importlib.import_module(arithmetic.MATH_PACKAGE + ".opalwr_bound_transport")
    identities = tuple(crypto.generate_identity(index) for index in range(3))
    sender_public, sender = crypto.generate_identity(7)
    transport = delivery.ShareBoundTransport(experiment_setup(), share.experiment_key(), tuple(p for p, _ in identities))
    context = experiment_context(base=transport.context(os.urandom(32), "noise", 7, os.urandom(16), os.urandom(32)))
    table, key = experiment_table(), experiment_coin_key()
    pad = secrets.randbelow(1 << table.precision_bits)
    opening = tuple(secrets.randbits(1) for _ in range(key.opening_bits))
    commitment = key.commit((pad,), opening)
    draws = []

    def draw(limit):
        draws.append(None)
        return secrets.randbelow(limit)

    authority = noise.NoiseCoinAuthority(table, key, randbelow=draw)
    state_checks = {}
    _expect_precheck(lambda: authority.challenge(context), "freeze the exact context")
    state_checks["challenge_before_freeze"] = {"checked": True, "reason": STATE_REASONS["challenge_before_freeze"]}
    authority.freeze(context, commitment)
    authority.freeze(context, commitment)
    state_checks["freeze"] = {"checked": True, "reason": STATE_REASONS["freeze"]}
    challenge = authority.challenge(context)
    if authority.challenge(context) != challenge or len(draws) != 1:
        raise DemoError("Challenge retries did not reuse one frozen draw")
    state_checks["challenge_cached"] = {"checked": True, "reason": STATE_REASONS["challenge_cached"], "source_draws": 1}
    statement, witness = noise.prepare_noise_input(
        context, table, key, commitment, pad, opening, challenge, transport.setup, transport.key
    )
    backend = NoiseNativeBackend(root, parameters)
    print("Verifiable-noise worker: genuine proof and full verifier checks...", file=sys.stderr, flush=True)
    proof, prove_ms = backend.prove(statement, witness)
    raw = statement.submission.input
    coin_commitment = ((commitment[0] + 1) % key.modulus, *commitment[1:])
    commitments = list(statement.submission.commitments)
    commitments[0] = ((commitments[0][0] + 1) % transport.key.modulus, *commitments[0][1:])
    cases = {
        "valid": (statement, proof),
        "changed_challenge": (_retarget(statement, challenge=challenge ^ 1), proof),
        "changed_coin_commitment": (_retarget(statement, coin_commitment=coin_commitment), proof),
        "changed_masked_input": (_retarget(statement, submission=replace(statement.submission, input=replace(raw, masked_input=((raw.masked_input[0] + 1) % 44,)))), proof),
        "changed_share_commitment": (_retarget(statement, submission=replace(statement.submission, commitments=tuple(commitments))), proof),
        "changed_proof_byte": (statement, _changed(proof)),
        "truncated_proof": (statement, proof[:-1]),
        "appended_proof_byte": (statement, proof + b"\x00"),
        "empty_proof": (statement, b""),
    }
    for name, field in (("changed_label", "collection_label"), ("changed_upload_id", "upload_id"), ("changed_metadata", "metadata_digest")):
        cases[name] = (_retarget(statement, context=replace(context, base=replace(context.base, **{field: _changed(getattr(context.base, field))}))), proof)
    for name, field in (("changed_buffer", "buffer_digest"), ("changed_descriptor", "descriptor_digest")):
        cases[name] = (_retarget(statement, context=replace(context, **{field: _changed(getattr(context, field))})), proof)
    cases["changed_live_points"] = (_retarget(statement, context=replace(context, live_points=(1, 2))), proof)
    cases["changed_round"] = (_retarget(statement, context=replace(context, round_id=context.round_id + 1)), proof)
    checks = {name: backend.verify(public, candidate) for name, (public, candidate) in cases.items()}
    arithmetic.check_trial_report({"proof_bytes": len(proof), "prove_ms": prove_ms, "checks": checks}, TRIAL_CASES)
    _finish_state_checks(authority, statement, proof, backend, state_checks)
    opening_checks = _opening_checks(transport, identities, sender_public, sender, statement.submission, witness.submission)
    # Deterministic midpoint counterexamples test relation necessity ONLY.
    # They are not samples from an honest run or abort-conditioned evidence.
    fixture_opening = (0,) * key.opening_bits
    fixture, private = noise.prepare_noise_input(
        profile_statement().context, table, key, key.commit((0,), fixture_opening),
        0, fixture_opening, 128, experiment_setup(), share.experiment_key(),
    )
    print("Verifiable-noise worker: genuine omitted-interval malicious proofs...", file=sys.stderr, flush=True)
    interval_checks = {
        "omitted_interval_" + side: wrong_interval_trial(backend, fixture, private, side)
        for side in ("lower", "upper")
    }
    result = {"proof_bytes": len(proof), "prove_ms": prove_ms, "checks": checks,
              "state_checks": state_checks, "opening_checks": opening_checks,
              "interval_relation_checks": interval_checks}
    check_trial_report(result)
    return result


def check_trial_report(result):
    fields = {"proof_bytes", "prove_ms", "checks", "state_checks", "opening_checks", "interval_relation_checks"}
    if not isinstance(result, dict) or set(result) != fields:
        raise DemoError("Incomplete verifiable-noise native trial")
    native = {key: result[key] for key in ("proof_bytes", "prove_ms", "checks")}
    arithmetic.check_trial_report(native, TRIAL_CASES)
    state = result["state_checks"]
    if not isinstance(state, dict) or set(state) != set(STATE_REASONS):
        raise DemoError("Missing noise ordering/profile/cache checks")
    for name, reason in STATE_REASONS.items():
        expected = {"checked": True, "reason": reason}
        extra = {"challenge_cached": ("source_draws", 1), "valid_admission": ("native_verifier_calls", 1), "cached_retry": ("native_verifier_calls", 0)}.get(name)
        if extra:
            expected[extra[0]] = extra[1]
        if state[name] != expected or state[name].get("checked") is not True or (extra and type(state[name].get(extra[0])) is not int):
            raise DemoError("Incorrect noise state precheck or cache result")
    expected_openings = {
        "valid_all_recipients": {"checked": True, "recipients": 3},
        "signed_wrong_share": {"checked": True, "reason": "commitment_mismatch"},
        "signed_wrong_opening": {"checked": True, "reason": "commitment_mismatch"},
        "signed_swapped_envelopes": {"checked": True, "reason": "aead_rejected"},
        "replay": {"checked": True, "reason": "duplicate_id"},
    }
    openings = result["opening_checks"]
    if (openings != expected_openings or any(v.get("checked") is not True for v in openings.values())
            or type(openings["valid_all_recipients"].get("recipients")) is not int):
        raise DemoError("Missing/incorrect genuine recipient opening checks")
    attacks = result["interval_relation_checks"]
    if not isinstance(attacks, dict) or set(attacks) != set(INTERVAL_ATTACK_CASES):
        raise DemoError("Missing lower/upper interval malicious-proof checks")
    for name, attack in attacks.items():
        if (not isinstance(attack, dict) or set(attack) != {
                "verify", "forged_proof_bytes", "forged_prove_ms", "legacy_rows_satisfied",
                "full_relation_violated", "prover_omitted_rows"}
                or attack["legacy_rows_satisfied"] is not True
                or attack["full_relation_violated"] is not True
                or type(attack["prover_omitted_rows"]) is not int or attack["prover_omitted_rows"] != 1):
            raise DemoError("Invalid omitted-interval proof result")
        arithmetic.check_trial_report({
            "proof_bytes": attack["forged_proof_bytes"], "prove_ms": attack["forged_prove_ms"],
            "checks": {"valid": result["checks"]["valid"], name: attack["verify"]},
        }, ("valid", name))


def run_trials(root, parameters, repetitions, timeout):
    if type(repetitions) is not int or type(timeout) is not int or min(repetitions, timeout) < 1:
        raise ValueError("repetitions and timeout must be positive integers")
    report = dict(check_parameters(parameters))
    trials = []
    for index in range(repetitions):
        print(f"Verifiable-noise trial {index + 1}/{repetitions}: genuine native worker...", file=sys.stderr, flush=True)
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--lazer-root", str(root.resolve()),
             "--parameter-dir", str(parameters.resolve())],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        if completed.returncode:
            raise DemoError(f"Native noise worker failed ({completed.returncode}); NOT a verified rejection. " + completed.stderr[-2000:])
        try:
            trial = json.loads(completed.stdout)
        except (ValueError, TypeError) as error:
            raise DemoError("Native noise worker returned no single JSON report") from error
        check_trial_report(trial)
        trials.append(trial)
    outcomes = [check for trial in trials for check in trial["checks"].values()]
    attacks = [check for trial in trials for check in trial["interval_relation_checks"].values()]
    report.update({
        "source_patch": arithmetic.profile.SOURCE_PATCH_ID,
        "evidence_kind": "actual native LaZer workers plus genuine signature/AEAD/opening checks",
        "repetitions": len(trials), "valid_acceptances": sum(c["accepted"] for c in outcomes),
        "tampered_proof_rejections": sum(not c["accepted"] for c in outcomes),
        "native_cryptographic_rejections": sum(c["reason"] == "native_verifier_rejected" for c in outcomes) + sum(c["verify"]["reason"] == "native_verifier_rejected" for c in attacks),
        "proof_encoding_rejections": sum(c["reason"] == "noncanonical_proof_length" for c in outcomes),
        "empty_proof_precheck_rejections": sum(c["reason"] == "empty_proof" for c in outcomes),
        "interval_attack_rejections": sum(not c["verify"]["accepted"] for c in attacks),
        "interval_attack_method": "actual proofs with exactly one lower/upper interval row zeroed; full verifier",
        "interval_attack_fixture": "deterministic midpoint counterexample; relation necessity only, not a distribution or conditioning claim",
        "state_precheck_rejections": sum(c["reason"].endswith("precheck_rejected") for t in trials for c in t["state_checks"].values()),
        "valid_recipient_openings": sum(t["opening_checks"]["valid_all_recipients"]["recipients"] for t in trials),
        "signed_bad_delivery_rejections": sum(t["opening_checks"][name]["checked"] for t in trials for name in ("signed_wrong_share", "signed_wrong_opening", "signed_swapped_envelopes")),
        "replay_rejections": sum(t["opening_checks"]["replay"]["checked"] for t in trials),
        "worker_failures": 0,
        "median_prove_ms": statistics.median(t["prove_ms"] for t in trials),
        "median_valid_verify_ms": statistics.median(t["checks"]["valid"]["verify_ms"] for t in trials),
        "trials": trials,
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for name in ("describe", "prepare", "run", "worker"):
        actions.add_argument("--" + name, action="store_true", help=argparse.SUPPRESS if name == "worker" else None)
    parser.add_argument("--lazer-root", type=Path, default=arithmetic.profile.DEFAULT_ROOT)
    parser.add_argument("--parameter-dir", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--sage", default="sage")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.timeout, args.repetitions) < 1:
        parser.error("timeout and repetitions must be positive")
    try:
        if args.output and args.output.exists():
            raise DemoError("Result file already exists; choose a new output")
        if args.prepare:
            prepare_parameters(args.lazer_root, args.parameter_dir, args.sage, args.timeout)
            return 0
        # Keep worker stdout machine-readable, including Python-level library progress.
        with contextlib.redirect_stdout(sys.stderr):
            result = (describe_profile() if args.describe else native_trial(args.lazer_root, args.parameter_dir)
                      if args.worker else run_trials(args.lazer_root, args.parameter_dir, args.repetitions, args.timeout))
        encoded = json.dumps(result, indent=None if args.worker else 2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                stream.write(encoded)
        print(encoded, end="", flush=True)
        return 0
    except (DemoError, ValueError, TypeError, RuntimeError, OSError, ImportError, subprocess.SubprocessError) as error:
        print(f"VERIFIABLE-NOISE EXPERIMENT FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
