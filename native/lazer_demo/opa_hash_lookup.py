"""Genuine share-bound LaZer proof with exact finite SHAKE consistency.

The seed domain is deliberately tiny, not cryptographically secure. This
separate laboratory profile never admits live uploads. Its adversarial
prover omits a hash row; the real verifier must reject that actual proof.
"""

import argparse
import importlib
import json
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import opa_share_binding as share
else:
    import opa_share_binding as share

arithmetic = share.arithmetic
lookup = importlib.import_module(arithmetic.MATH_PACKAGE + ".opalwr_hash_lookup")
DemoError = share.DemoError
DEFAULT_PARAMETERS = Path(__file__).resolve().parent / ".build" / "opa-hash-bound-context-v3"
PARAMETER_FILENAME = "opa_hash_bound_params"
HASH_ATTACK_CASES = ("wrong_mask:0", "wrong_mask:1")


def describe_profile():
    statement = share.profile_statement()
    system = lookup.compile_hash_bound_slice(statement)
    return {
        **share.describe_profile(),
        "scope": lookup.HASH_LOOKUP_SCOPE,
        "complete_input_validity": False,
        "exact_concrete_hash_relation": True,
        "missing_constraints": list(lookup.MISSING_LOOKUP_CONSTRAINTS),
        "profile_digest": system.profile_digest(),
        "proof_modulus": system.proof_modulus,
        "rows": system.native_rows,
        "binary_columns": system.native_columns,
        "hash_lookup": lookup.hash_lookup_data(statement.input.setup),
    }


def prepare_parameters(root, destination, sage, timeout):
    arithmetic.prepare_binary_profile(
        root,
        destination,
        lookup.compile_hash_bound_slice(share.profile_statement()),
        describe_profile(),
        PARAMETER_FILENAME,
        sage,
        timeout,
    )


def check_parameters(directory):
    return arithmetic.check_binary_profile(
        directory, describe_profile(), PARAMETER_FILENAME
    )


class HashBoundNativeBackend(arithmetic.ArithmeticNativeBackend):
    parameter_filename = PARAMETER_FILENAME
    check_parameters = staticmethod(check_parameters)
    compile_statement = staticmethod(lookup.compile_hash_bound_slice)
    witness_assignment = staticmethod(lookup.hash_bound_assignment)


def wrong_hash_trial(backend, statement, witness, coordinate):
    """A real malicious prover, not a Python checker or mocked rejection.

    Make h incorrect while adjusting y/carry so all old rows still hold.
    Omit only that hash-output row in the prover's public matrix. Prove
    the weakened statement natively, then verify against the FULL matrix.
    This intentionally bypasses the honest prover's local hash check.
    """
    values = lookup.hash_bound_assignment(statement, witness)
    setup = statement.input.setup
    p = setup.generator.mask_modulus
    values[f"hash_mask:{coordinate}"] = (values[f"hash_mask:{coordinate}"] + 1) % p
    total = (
        setup.codec.encode(witness.input.values, padding=witness.input.padding)[
            coordinate
        ]
        + values[f"lwr_mask:{coordinate}"]
        + values[f"hash_mask:{coordinate}"]
    )
    masked = list(statement.input.masked_input)
    masked[coordinate] = total % p
    values[f"masked_quotient:{coordinate}"] = total // p
    forged = replace(
        statement, input=replace(statement.input, masked_input=tuple(masked))
    )
    system, matrix, target = backend.relation(forged)
    old = share.binding.compile_share_bound_slice(forged)
    old.encode_witness({v.name: values[v.name] for v in old.variables})
    failed_row = f"hash_lookup:mask:{coordinate}"
    try:
        system.encode_witness(values)
    except arithmetic.relation.RelationViolation as error:
        if failed_row not in str(error):
            raise DemoError(
                "Wrong-hash witness failed an unrelated constraint"
            ) from error
    else:
        raise DemoError("The complete relation accepted an incorrect hash output")
    weakened = replace(
        system,
        equations=tuple(
            replace(row, terms=(), target=0) if row.name == failed_row else row
            for row in system.equations
        ),
    )
    bits = weakened.encode_witness(values)
    for index, row in enumerate(system.equations):
        if row.name == failed_row:
            for column, _ in row.terms:
                matrix.set_elem(0, index, column, 0)
            target.set_elem(0, index, 0)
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
    prove_ms = (time.perf_counter() - started) * 1000
    if (
        not isinstance(proof, bytes)
        or not 0 < len(proof) <= arithmetic.MAX_ARITHMETIC_PROOF_BYTES
    ):
        raise DemoError("Omitted-row prover returned no bounded native proof")
    outcome = backend.verify(forged, proof)
    if outcome["accepted"] or outcome["reason"] != "native_verifier_rejected":
        raise DemoError(
            "Full native verifier failed to reject the omitted hash relation"
        )
    return {
        "verify": outcome,
        "forged_proof_bytes": len(proof),
        "forged_prove_ms": prove_ms,
        "legacy_rows_satisfied": True,
        "full_relation_violated": True,
        "prover_omitted_rows": 1,
    }


def native_trial(root, parameters):
    result = share.native_trial(root, parameters, backend_type=HashBoundNativeBackend)
    raw, private = arithmetic.prepare_private_input(
        arithmetic.experiment_setup(), arithmetic.experiment_context(), (1, -3)
    )
    statement, witness = share.binding.bind_private_shares(
        raw, private, share.experiment_key()
    )
    backend = HashBoundNativeBackend(root, parameters)
    result["hash_relation_checks"] = {
        f"wrong_mask:{coordinate}": wrong_hash_trial(
            backend, statement, witness, coordinate
        )
        for coordinate in range(raw.setup.generator.output_dimension)
    }
    return result


def check_trial_report(result):
    fields = {
        "proof_bytes",
        "prove_ms",
        "checks",
        "opening_checks",
        "hash_relation_checks",
    }
    if not isinstance(result, dict) or set(result) != fields:
        raise DemoError("Incomplete hash-bound trial")
    share.check_trial_report(
        {k: result[k] for k in fields if k != "hash_relation_checks"}
    )
    checks = result["hash_relation_checks"]
    if not isinstance(checks, dict) or set(checks) != set(HASH_ATTACK_CASES):
        raise DemoError("Missing hash-relation attack checks")
    for name, check in checks.items():
        if (
            not isinstance(check, dict)
            or set(check)
            != {
                "verify",
                "forged_proof_bytes",
                "forged_prove_ms",
                "legacy_rows_satisfied",
                "full_relation_violated",
                "prover_omitted_rows",
            }
            or check["legacy_rows_satisfied"] is not True
            or check["full_relation_violated"] is not True
            or type(check["prover_omitted_rows"]) is not int
            or check["prover_omitted_rows"] != 1
        ):
            raise DemoError("Invalid hash-relation attack result")
        arithmetic.check_trial_report(
            {
                "proof_bytes": check["forged_proof_bytes"],
                "prove_ms": check["forged_prove_ms"],
                "checks": {"valid": result["checks"]["valid"], name: check["verify"]},
            },
            ("valid", name),
        )


def run_trials(root, parameters, repetitions, timeout):
    report = share.run_trials(
        root,
        parameters,
        repetitions,
        timeout,
        check_profile=check_parameters,
        worker_file=__file__,
        validate_trial=check_trial_report,
        trial_name="Exact-hash-bound",
    )
    report["hash_relation_attack_rejections"] = len(HASH_ATTACK_CASES) * repetitions
    report["hash_attack_method"] = (
        "native proofs for incorrect h with one hash-output row omitted; full verifier"
    )
    report["median_hash_attack_verify_ms"] = statistics.median(
        check["verify"]["verify_ms"]
        for trial in report["trials"]
        for check in trial["hash_relation_checks"].values()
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
        print(f"HASH-BOUND EXPERIMENT FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
