"""Genuine LaZer share-commitment experiment, separate from committee admission.

The public proof now links BOTH seed-sharing families to recipient
commitments. Encrypted opening checks are separate cryptographic operations.
The fixed teaching key is not SIS-secure; SHAKE and joint OPA simulation
remain unproved. Nothing in this runner enables full input validity.
"""

import argparse
import hashlib
import importlib
import json
import os
import statistics
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import opa_arithmetic as arithmetic
else:
    import opa_arithmetic as arithmetic

binding = importlib.import_module(arithmetic.MATH_PACKAGE + ".opalwr_share_binding")
DEFAULT_PARAMETERS = Path(__file__).resolve().parent / ".build" / "opa-share-bound-context-v3"
PARAMETER_FILENAME = "opa_share_bound_params"
TRIAL_CASES = arithmetic.TRIAL_CASES + ("changed_commitment", "reordered_commitments")
DELIVERY_CASES = (
    "valid_all_recipients",
    "signed_wrong_share",
    "signed_wrong_opening",
    "signed_swapped_envelopes",
    "replay",
)
DemoError = arithmetic.DemoError


def experiment_key():
    """Reproducible PUBLIC test fixture, never a production key ceremony."""
    q, rows, width, random_bits = 65537, 2, 27, 128
    values, counter = [], 0
    cutoff = (1 << 32) // q * q
    while len(values) < rows * (width + random_bits):
        block = hashlib.shake_256(
            b"pace-ktx-PUBLIC-TEST-KEY-v1" + counter.to_bytes(8, "big")
        ).digest(4)
        counter += 1
        value = int.from_bytes(block, "big")
        if value < cutoff:
            values.append(value % q)
    D = tuple(tuple(values[j * width : (j + 1) * width]) for j in range(rows))
    offset = rows * width
    B = tuple(
        tuple(values[offset + j * random_bits : offset + (j + 1) * random_bits])
        for j in range(rows)
    )
    return binding.ShareCommitmentKey(q, 257, 3, D, B)


def profile_statement():
    statement = arithmetic.InputStatement(
        arithmetic.experiment_setup(),
        arithmetic.InputContext(
            bytes(32), bytes(32), "client", 0, bytes(16), bytes(32)
        ),
        (0, 0),
    )
    return binding.ShareBoundStatement(statement, experiment_key(), ((0, 0),) * 3)


def describe_profile():
    statement = profile_statement()
    system = binding.compile_share_bound_slice(statement)
    return {
        "scope": binding.BOUND_SCOPE,
        "complete_input_validity": False,
        "missing_constraints": list(binding.MISSING_BOUND_CONSTRAINTS),
        "upstream_revision": arithmetic.profile.UPSTREAM_REVISION,
        "profile_digest": system.profile_digest(),
        "ring_degree": system.ring_degree,
        "proof_modulus": system.proof_modulus,
        "rows": system.native_rows,
        "binary_columns": system.native_columns,
        "statement_binding": system.statement_binding.profile_data(),
        "proof_setup_policy": arithmetic.PROOF_SETUP_POLICY,
        "setup": statement.input.setup.public_data(),
        "commitment": {
            "key_digest": statement.key.public_digest().hex(),
            "modulus": statement.key.modulus,
            "rows": len(statement.key.message_matrix),
            "opening_bits": statement.key.opening_bits,
            "approved_binding_security": False,
            "key_generation": "fixed PUBLIC teaching fixture, not authenticated production setup",
        },
        "generator_policy": "binary partitions remain in Ajtai; no BDLOP binary constraints",
    }


def prepare_parameters(root, destination, sage, timeout):
    arithmetic.prepare_binary_profile(
        root,
        destination,
        binding.compile_share_bound_slice(profile_statement()),
        describe_profile(),
        PARAMETER_FILENAME,
        sage,
        timeout,
    )


def check_parameters(directory):
    return arithmetic.check_binary_profile(
        directory, describe_profile(), PARAMETER_FILENAME
    )


class ShareBoundNativeBackend(arithmetic.ArithmeticNativeBackend):
    parameter_filename = PARAMETER_FILENAME
    check_parameters = staticmethod(check_parameters)
    compile_statement = staticmethod(binding.compile_share_bound_slice)
    witness_assignment = staticmethod(binding.share_bound_assignment)


def native_trial(root, parameters, *, backend_type=None):
    # Lazy imports: --describe/--prepare require no project NumPy or crypto.
    crypto = importlib.import_module(arithmetic.MATH_PACKAGE + ".crypto")
    delivery = importlib.import_module(
        arithmetic.MATH_PACKAGE + ".opalwr_bound_transport"
    )
    identities = tuple(crypto.generate_identity(j) for j in range(3))
    sender_public, sender = crypto.generate_identity(7)
    transport = delivery.ShareBoundTransport(
        arithmetic.experiment_setup(), experiment_key(), tuple(p for p, _ in identities)
    )
    context = transport.context(
        os.urandom(32), "client", 7, os.urandom(16), os.urandom(32)
    )
    raw, private = arithmetic.prepare_private_input(transport.setup, context, (1, -3))
    statement, witness = binding.bind_private_shares(raw, private, transport.key)
    backend = (backend_type or ShareBoundNativeBackend)(root, parameters)
    proof, prove_ms = backend.prove(statement, witness)
    upload = transport.prepare(statement, witness, sender)
    changed = lambda value: bytes([value[0] ^ 1]) + value[1:]
    context_change = lambda **kw: replace(
        statement, input=replace(raw, context=replace(context, **kw))
    )
    commitments = list(statement.commitments)
    commitments[0] = (
        (commitments[0][0] + 1) % transport.key.modulus,
        commitments[0][1],
    )
    if statement.commitments[0] == statement.commitments[1]:
        raise DemoError("Coincident test commitments; rerun trial")
    cases = {
        "valid": (statement, proof),
        "changed_label": (
            context_change(collection_label=changed(context.collection_label)),
            proof,
        ),
        "changed_upload_id": (
            context_change(upload_id=changed(context.upload_id)),
            proof,
        ),
        "changed_metadata": (
            context_change(metadata_digest=changed(context.metadata_digest)),
            proof,
        ),
        "changed_masked_input": (
            replace(
                statement,
                input=replace(
                    raw,
                    masked_input=(
                        (raw.masked_input[0] + 1) % raw.setup.generator.mask_modulus,
                        raw.masked_input[1],
                    ),
                ),
            ),
            proof,
        ),
        "changed_proof_byte": (statement, changed(proof)),
        "truncated_proof": (statement, proof[:-1]),
        "appended_proof_byte": (statement, proof + b"\x00"),
        "empty_proof": (statement, b""),
        "changed_commitment": (
            replace(statement, commitments=tuple(commitments)),
            proof,
        ),
        "reordered_commitments": (
            replace(
                statement,
                commitments=(
                    statement.commitments[1],
                    statement.commitments[0],
                    statement.commitments[2],
                ),
            ),
            proof,
        ),
    }
    checks = {
        name: backend.verify(public, candidate)
        for name, (public, candidate) in cases.items()
    }
    native = {"proof_bytes": len(proof), "prove_ms": prove_ms, "checks": checks}
    arithmetic.check_trial_report(native, TRIAL_CASES)

    receiver = lambda j: delivery.ShareBoundReceiver(
        transport, identities[j][1], {("client", 7): sender_public.verification_key}
    )
    for j in range(3):
        result = receiver(j).decrypt_and_check_opening(
            upload, expected_label=context.collection_label
        )
        if (*result.lwr.values, *result.hash_mask.values) != private.recipient_shares[
            j
        ]:
            raise DemoError("Valid recipient decrypted a different proved share")

    # A legitimate sender can sign malicious bytes. These tests must fail
    # because of commitment/AEAD checks, not because its signature is unknown.
    aad = transport.envelope_context(statement, 0)
    plaintext = crypto.open_envelope(
        identities[0][1].decryption_key, upload.envelopes[0], aad=aad
    )
    offset = len(aad) + 16
    forged_share = bytearray(plaintext)
    struct.pack_into(
        ">Q", forged_share, offset, (private.recipient_shares[0][0] + 1) % 257
    )
    forged_opening = bytearray(plaintext)
    forged_opening[-1] ^= 1

    def resign(envelopes):
        unsigned = replace(upload, envelopes=tuple(envelopes), signature=b"")
        return replace(
            unsigned,
            signature=crypto.sign(sender.signing_key, unsigned.signing_digest()),
        )

    forged = {}
    for name, data in (
        ("signed_wrong_share", forged_share),
        ("signed_wrong_opening", forged_opening),
    ):
        envelopes = list(upload.envelopes)
        envelopes[0] = crypto.seal(
            identities[0][0].encryption_key, bytes(data), aad=aad
        )
        forged[name] = resign(envelopes)
    forged["signed_swapped_envelopes"] = resign(
        (upload.envelopes[1], upload.envelopes[0], upload.envelopes[2])
    )
    opening_checks = {"valid_all_recipients": {"checked": True, "recipients": 3}}
    for name, candidate in forged.items():
        crypto.verify(
            sender_public.verification_key,
            candidate.signature,
            candidate.signing_digest(),
        )
        try:
            receiver(0).decrypt_and_check_opening(
                candidate, expected_label=context.collection_label
            )
        except ValueError as error:
            expected = (
                "decrypted shares do not open"
                if name != "signed_swapped_envelopes"
                else "signature or encrypted opening failed"
            )
            if expected not in str(error):
                raise DemoError(f"Delivery failed for wrong reason: {name}") from error
        else:
            raise DemoError(f"Malicious signed opening was accepted: {name}")
        opening_checks[name] = {
            "checked": True,
            "reason": "commitment_mismatch"
            if name != "signed_swapped_envelopes"
            else "aead_rejected",
        }
    replay_receiver = receiver(0)
    replay_receiver.decrypt_and_check_opening(
        upload, expected_label=context.collection_label
    )
    try:
        replay_receiver.decrypt_and_check_opening(
            upload, expected_label=context.collection_label
        )
    except ValueError as error:
        if "already received" not in str(error):
            raise DemoError("Replay failed for an unrelated reason") from error
    else:
        raise DemoError("Recipient accepted a repeated upload ID")
    opening_checks["replay"] = {"checked": True, "reason": "duplicate_id"}
    return {**native, "opening_checks": opening_checks}


def check_trial_report(result):
    if not isinstance(result, dict) or set(result) != {
        "proof_bytes",
        "prove_ms",
        "checks",
        "opening_checks",
    }:
        raise DemoError("Incomplete share-bound trial")
    arithmetic.check_trial_report(
        {k: result[k] for k in ("proof_bytes", "prove_ms", "checks")}, TRIAL_CASES
    )
    expected = {
        "valid_all_recipients": {"checked": True, "recipients": 3},
        "signed_wrong_share": {"checked": True, "reason": "commitment_mismatch"},
        "signed_wrong_opening": {"checked": True, "reason": "commitment_mismatch"},
        "signed_swapped_envelopes": {"checked": True, "reason": "aead_rejected"},
        "replay": {"checked": True, "reason": "duplicate_id"},
    }
    if (
        result["opening_checks"] != expected
        or any(v.get("checked") is not True for v in result["opening_checks"].values())
        or type(result["opening_checks"]["valid_all_recipients"].get("recipients"))
        is not int
    ):
        raise DemoError("Missing/incorrect recipient opening checks")


def run_trials(
    root,
    parameters,
    repetitions,
    timeout,
    *,
    check_profile=None,
    worker_file=None,
    validate_trial=None,
    trial_name="Share-bound",
):
    if repetitions < 1 or timeout < 1:
        raise ValueError("repetitions and timeout must be positive")
    report = (check_profile or check_parameters)(parameters)
    trials = []
    for index in range(repetitions):
        print(
            f"{trial_name} trial {index + 1}/{repetitions}: genuine native proof and recipient checks...",
            flush=True,
        )
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(worker_file or __file__).resolve()),
                "--worker",
                "--lazer-root",
                str(root.resolve()),
                "--parameter-dir",
                str(parameters.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if completed.returncode:
            raise DemoError(
                f"Native share-bound worker failed ({completed.returncode}); NOT a verified rejection. "
                + completed.stderr[-2000:]
            )
        result = json.loads(completed.stdout)
        (validate_trial or check_trial_report)(result)
        trials.append(result)
    report.update(
        {
            "source_patch": arithmetic.profile.SOURCE_PATCH_ID,
            "repetitions": repetitions,
            "valid_acceptances": repetitions,
            "tampered_proof_rejections": (len(TRIAL_CASES) - 1) * repetitions,
            "valid_recipient_openings": 3 * repetitions,
            "signed_bad_delivery_rejections": 3 * repetitions,
            "replay_rejections": repetitions,
            "worker_failures": 0,
            "median_prove_ms": statistics.median(t["prove_ms"] for t in trials),
            "median_valid_verify_ms": statistics.median(
                t["checks"]["valid"]["verify_ms"] for t in trials
            ),
            "trials": trials,
        }
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for name in ("describe", "prepare", "run", "worker"):
        actions.add_argument(
            "--" + name,
            action="store_true",
            help=argparse.SUPPRESS if name == "worker" else None,
        )
    parser.add_argument(
        "--lazer-root", type=Path, default=arithmetic.profile.DEFAULT_ROOT
    )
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
            prepare_parameters(
                args.lazer_root, args.parameter_dir, args.sage, args.timeout
            )
            return 0
        result = (
            describe_profile()
            if args.describe
            else native_trial(args.lazer_root, args.parameter_dir)
            if args.worker
            else run_trials(
                args.lazer_root, args.parameter_dir, args.repetitions, args.timeout
            )
        )
        encoded = json.dumps(result, indent=None if args.worker else 2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                stream.write(encoded)
        print(encoded, end="", flush=True)
        return 0
    except (
        DemoError,
        ValueError,
        OSError,
        ImportError,
        subprocess.SubprocessError,
    ) as error:
        print(f"SHARE-BOUND EXPERIMENT FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
