"""Coordinate sweep for the separate, compact sampler/output proof layer.

--local measures Python construction/checking, NOT ZK proving. --prepare
generates one new 64-lane binary LaZer profile; --run invokes genuine native
proofs in isolated workers. No OPA masks/shares, admission or training change.
"""

import argparse
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

if __package__:
    from . import opa_arithmetic as arithmetic
    from . import opa_verifiable_noise as old_noise
else:
    import opa_arithmetic as arithmetic
    import opa_verifiable_noise as old_noise

numeric = importlib.import_module(arithmetic.MATH_PACKAGE + ".verifiable_noise_profile")
radix = importlib.import_module(arithmetic.MATH_PACKAGE + ".radix_gaussian")
packed = importlib.import_module(arithmetic.MATH_PACKAGE + ".packed_noise_relation")
DemoError = arithmetic.DemoError
PARAMETER_FILENAME = "compact_noise_params"
DEFAULT_PARAMETERS = Path(__file__).resolve().parent / ".build" / "compact-noise-context-v3"
DEFAULT_COORDINATES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MAX_COORDINATES = 10766
KEY_SEED = hashlib.sha256(b"PACE compact sampler benchmark teaching key v1").digest()
ATTACK_CASES = ("changed_context", "changed_challenge", "changed_output_commitment",
                "changed_proof", "truncated_proof", "appended_proof", "empty_proof",
                "omitted_output_binding")


@lru_cache(maxsize=1)
def numerical_profile():
    budget = numeric.NoiseExecutionBudget(Fraction(10), Fraction("1e-5"),
        Fraction("1e-7"), 10766, 12, 200, 200)
    return radix.build_radix_profile(numeric.squared_share_scale(Fraction("1.3"), 32768, 6), budget)


def profile_statement():
    p = numerical_profile()
    return packed.PackedNoiseStatement(p, KEY_SEED, bytes(32), 0,
        ((0,) * len(p.tables),), ((0, 0),), ((0, 0),))


def describe_profile():
    p, statement = numerical_profile(), profile_statement()
    system = packed.compile_packed_slice(statement)
    return {"scope": packed.SCOPE, "complete_input_validity": False,
            "live_admission_enabled": False, "approved_binding_security": False,
            "cryptographic_security_bits": None,
            "upstream_revision": arithmetic.profile.UPSTREAM_REVISION,
            "profile_digest": system.profile_digest(),
            "numerical_profile_digest": p.digest().hex(),
            "ring_degree": system.ring_degree, "packed_coordinate_capacity": 64,
            "proof_modulus": system.proof_modulus,
            "rows": system.native_rows, "binary_columns": system.native_columns,
            "statement_binding": system.statement_binding.profile_data(),
            "proof_setup_policy": arithmetic.PROOF_SETUP_POLICY,
            "key_seed": KEY_SEED.hex(), "commitment_modulus": packed.COMMITMENT_MODULUS,
            "opening_bits_per_commitment_per_coordinate": packed.OPENING_BITS,
            "digits_per_coordinate": len(p.tables),
            "selectors_per_coordinate": p.selectors_per_coordinate,
            "random_bits_per_coordinate": p.random_bits_per_coordinate,
            "numerical": p.public_data(),
            "generator_policy": "binary partitions remain in Ajtai; all coefficient lanes are binary"}


def prepare_parameters(root, destination, sage, timeout):
    arithmetic.prepare_binary_profile(root, destination,
        packed.compile_packed_slice(profile_statement()), describe_profile(),
        PARAMETER_FILENAME, sage, timeout)


def check_parameters(directory):
    return arithmetic.check_binary_profile(directory, describe_profile(), PARAMETER_FILENAME)


class PackedNativeBackend(arithmetic.ArithmeticNativeBackend):
    parameter_filename = PARAMETER_FILENAME
    check_parameters = staticmethod(check_parameters)

    def _matrices(self, statement, *, omitted_output_binding=False):
        system = packed.compile_packed_slice(statement)
        if system.profile_digest() != self.report["profile_digest"]:
            raise DemoError("Packed statement differs from the generated profile")
        matrix = self.lazer.polymat_t(self.ring, system.native_rows, system.native_columns)
        target = self.lazer.polyvec_t(self.ring, system.native_rows)
        for row_index, equation in enumerate(system.equations):
            # A deliberately weakened prover is used ONLY by the attack fixture.
            if omitted_output_binding and equation.name == "output_binding":
                continue
            for column, coefficient in equation.terms:
                matrix.set_elem(coefficient, row_index, column, 0)
            for lane, value in enumerate(equation.targets):
                target.set_elem(-value, row_index, lane)
        self.bind_public_statement(system, matrix, target)
        matrix.redc()
        target.redc()
        return system, matrix, target

    def relation(self, statement):
        # The public verifier never accepts the weakened relation.
        return self._matrices(statement)

    def prove(self, statement, witness, *, output_override=None, omitted_output_binding=False):
        system, matrix, target = self._matrices(statement,
            omitted_output_binding=omitted_output_binding)
        bits = packed.packed_assignment(statement, witness, output_override=output_override,
                                        check=not omitted_output_binding)
        if omitted_output_binding:
            for row in system.equations:
                if row.name == "output_binding":
                    continue
                for lane, expected in enumerate(row.targets):
                    if sum(a * bits[j][lane] for j, a in row.terms) != expected:
                        raise DemoError("Attack fixture violates a second relation row")
        private = self.private_vector(system)
        for column, coefficients in enumerate(bits):
            for lane, bit in enumerate(coefficients):
                if bit:
                    private.set_elem(bit, column, lane)
        prover = self.lazer.lin_prover_state_t(self.proof_setup_seed, self.params)
        prover.set_statement(matrix, target)
        prover.set_witness(private)
        started = time.perf_counter()
        proof = prover.prove()
        elapsed = (time.perf_counter() - started) * 1000
        if not isinstance(proof, bytes) or not 0 < len(proof) <= arithmetic.MAX_ARITHMETIC_PROOF_BYTES:
            raise DemoError("Packed prover returned no proof within the experiment's size limit")
        return proof, elapsed


def _forged_output(statement, witness):
    bits = packed.packed_assignment(statement, witness)
    offset, width = next((offset, width) for name, offset, width in
                         packed.compile_packed_slice(statement).blocks if name == "output")
    encoded = sum(bits[offset + bit][0] << bit for bit in range(width))
    forged = encoded ^ 1
    key = packed._key(width, statement.key_seed, b"output")
    commitment = packed._commit(key, packed._bits(forged, width), witness.output_openings[0])
    return replace(statement, output_commitments=(commitment, *statement.output_commitments[1:])), {0: forged}


def native_trial(root, parameters, coordinates, *, attacks=False, backend_type=None):
    backend = (backend_type or PackedNativeBackend)(root, parameters)
    measurements, checks = [], {}
    for start in range(0, coordinates, 64):
        statement, witness = packed.prepare_packed_input(numerical_profile(), KEY_SEED,
            os.urandom(32), min(64, coordinates - start), start_index=start)
        proof, prove_ms = backend.prove(statement, witness)
        accepted = backend.verify(statement, proof)
        if accepted.get("accepted") is not True or accepted.get("reason") != "native_verifier_accepted":
            raise DemoError("A valid packed sampler proof was not accepted")
        measurements.append({"coordinates": statement.coordinates, "prove_ms": prove_ms,
            "verify_ms": accepted["verify_ms"], "proof_bytes": len(proof)})
        if attacks and start == 0:
            flip = lambda value: bytes([value[0] ^ 1]) + value[1:]
            challenges = list(statement.challenges)
            last = list(challenges[-1])
            last[0] = (last[0] + 1) % (1 << statement.profile.tables[0].precision_bits)
            challenges[-1] = tuple(last)
            commitments = list(statement.output_commitments)
            commitments[-1] = ((commitments[-1][0] + 1) % packed.COMMITMENT_MODULUS,
                               commitments[-1][1])
            candidates = {
                "changed_context": (replace(statement, context_digest=flip(statement.context_digest)), proof),
                "changed_challenge": (replace(statement, challenges=tuple(challenges)), proof),
                "changed_output_commitment": (replace(statement, output_commitments=tuple(commitments)), proof),
                "changed_proof": (statement, flip(proof)),
                "truncated_proof": (statement, proof[:-1]),
                "appended_proof": (statement, proof + b"\0"),
                "empty_proof": (statement, b""),
            }
            forged, override = _forged_output(statement, witness)
            forged_proof, _ = backend.prove(forged, witness, output_override=override,
                                          omitted_output_binding=True)
            candidates["omitted_output_binding"] = (forged, forged_proof)
            for name, (candidate, candidate_proof) in candidates.items():
                verdict = backend.verify(candidate, candidate_proof)
                if verdict.get("accepted") is not False or verdict.get("reason") not in (
                    "native_verifier_rejected", "noncanonical_proof_length", "empty_proof"):
                    raise DemoError("An altered packed statement/proof was not rejected")
                if name == "omitted_output_binding" and verdict["reason"] != "native_verifier_rejected":
                    raise DemoError("Omitted-output proof must fail actual native verification")
                checks[name] = verdict["reason"]
    return {"coordinates": coordinates, "blocks": measurements, "attack_checks": checks}


def _validate_trial(result, coordinates, attacks):
    if not isinstance(result, dict) or set(result) != {"coordinates", "blocks", "attack_checks"}:
        raise DemoError("Unexpected worker report")
    if type(result["coordinates"]) is not int or result["coordinates"] != coordinates:
        raise DemoError("Worker returned the wrong coordinate count")
    blocks = result["blocks"]
    if not isinstance(blocks, list) or len(blocks) != math.ceil(coordinates / 64):
        raise DemoError("Worker did not prove every coordinate block")
    for index, block in enumerate(blocks):
        if not isinstance(block, dict) or set(block) != {"coordinates", "prove_ms", "verify_ms", "proof_bytes"} or \
           type(block["coordinates"]) is not int or block["coordinates"] != min(64, coordinates - 64 * index):
            raise DemoError("Incomplete block measurement")
        if type(block["proof_bytes"]) is not int or not 0 < block["proof_bytes"] <= arithmetic.MAX_ARITHMETIC_PROOF_BYTES:
            raise DemoError("Invalid proof size")
        if any(type(block[k]) not in (float, int) or not math.isfinite(block[k]) or block[k] < 0
               for k in ("prove_ms", "verify_ms")):
            raise DemoError("Invalid native timing")
    expected = set(ATTACK_CASES) if attacks else set()
    if not isinstance(result["attack_checks"], dict) or set(result["attack_checks"]) != expected:
        raise DemoError("Incomplete native adversarial checks")
    if any(v not in ("native_verifier_rejected", "noncanonical_proof_length", "empty_proof")
           for v in result["attack_checks"].values()) or \
       (attacks and result["attack_checks"]["omitted_output_binding"] != "native_verifier_rejected"):
        raise DemoError("A reported rejection is not a verified rejection")


def _summary(trials):
    groups = {}
    for trial in trials:
        groups.setdefault(trial["coordinates"], []).append(trial)
    return [{"coordinates": count, "blocks_per_trial": math.ceil(count / 64),
             "repetitions": len(rows),
             "median_prove_ms": statistics.median(sum(b["prove_ms"] for b in r["blocks"]) for r in rows),
             "median_verify_ms": statistics.median(sum(b["verify_ms"] for b in r["blocks"]) for r in rows),
             "median_proof_bytes": statistics.median(sum(b["proof_bytes"] for b in r["blocks"]) for r in rows)}
            for count, rows in groups.items()]


def _validate_sweep(coordinates, repetitions, timeout=None):
    if type(coordinates) is not tuple or not coordinates or any(
        type(count) is not int or not 1 <= count <= MAX_COORDINATES for count in coordinates
    ) or coordinates != tuple(sorted(set(coordinates))):
        raise ValueError("use distinct increasing integer coordinate counts within the execution profile")
    if type(repetitions) is not int or not 1 <= repetitions <= 100:
        raise ValueError("repetitions must be an integer between 1 and 100")
    if timeout is not None and (type(timeout) is not int or timeout < 1):
        raise ValueError("timeout must be a positive integer")


def run_native_sweep(root, parameters, coordinates, repetitions, timeout, *, invoke=None):
    _validate_sweep(coordinates, repetitions, timeout)
    check_parameters(parameters)
    trials = []
    for count in coordinates:
        for repetition in range(repetitions):
            # Check binding at each occupied-lane configuration, once per size.
            attacks = repetition == 0
            request = {"coordinates": count, "attacks": attacks}
            print(f"Native sampler: {count} coordinates, trial {repetition + 1}/{repetitions}", flush=True)
            if invoke is None:
                completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker",
                    "--lazer-root", str(root.resolve()), "--parameter-dir", str(parameters.resolve())],
                    input=json.dumps(request), text=True, capture_output=True, timeout=timeout, check=False)
                if completed.returncode:
                    raise DemoError(f"Native worker failed ({completed.returncode}); NOT a verified rejection: {completed.stderr[-1500:]}")
                try:
                    result = json.loads(completed.stdout)
                except json.JSONDecodeError as error:
                    raise DemoError("Native worker produced no valid JSON result") from error
            else:
                result = invoke(request)
            _validate_trial(result, count, attacks)
            trials.append(result)
    return {"scope": packed.SCOPE, "native_proving_performed": True,
            "source_patch": arithmetic.profile.SOURCE_PATCH_ID,
            "complete_opa_input_proof": False, "live_admission_enabled": False,
            "cryptographic_security_bits": None, "profile": describe_profile(),
            "coordinates": list(coordinates), "trials": trials, "summary": _summary(trials),
            "worker_failures": 0,
            "timing_scope": "native prover/verifier calls; excludes setup, preparation and adversarial checks"}


def run_local_sweep(coordinates, repetitions):
    _validate_sweep(coordinates, repetitions)
    p, rows = numerical_profile(), []
    for count in coordinates:
        timings = []
        for _ in range(repetitions):
            started = time.perf_counter()
            for start in range(0, count, 64):
                statement, witness = packed.prepare_packed_input(p, KEY_SEED, os.urandom(32),
                    min(64, count - start), start_index=start)
                packed.packed_assignment(statement, witness)
            timings.append((time.perf_counter() - started) * 1000)
        rows.append({"coordinates": count, "blocks": math.ceil(count / 64),
            "median_python_prepare_check_ms": statistics.median(timings),
            "native_prove_ms": None, "native_verify_ms": None, "native_proof_bytes": None})
        print(f"Local sampler: {count} coordinates; Python prepare/check {rows[-1]['median_python_prepare_check_ms']:.2f} ms", flush=True)
    return {"scope": packed.SCOPE, "native_proving_performed": False,
            "timing_scope": "Python sampling, commitment construction and private equation checking ONLY",
            "profile": describe_profile(), "repetitions": repetitions, "summary": rows}


def coordinate_grid(value):
    try:
        result = tuple(int(x) for x in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated integer coordinate counts") from error
    if not result or result != tuple(sorted(set(result))) or any(not 1 <= x <= MAX_COORDINATES for x in result):
        raise argparse.ArgumentTypeError("use distinct increasing coordinates between 1 and 10766")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("describe", "local", "prepare", "run", "worker"):
        modes.add_argument("--" + mode, action="store_true", help=argparse.SUPPRESS if mode == "worker" else None)
    parser.add_argument("--coordinates", type=coordinate_grid, default=DEFAULT_COORDINATES)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--sage", default="sage")
    parser.add_argument("--lazer-root", type=Path, default=arithmetic.profile.DEFAULT_ROOT)
    parser.add_argument("--parameter-dir", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    try:
        _validate_sweep(options.coordinates, options.repetitions, options.timeout)
        if options.output is not None and options.output.exists():
            raise FileExistsError("Existing result is preserved; choose a fresh output name")
        if options.worker:
            request = json.loads(sys.stdin.read(arithmetic.profile.MAX_WORKER_INPUT_BYTES + 1))
            if not isinstance(request, dict) or set(request) != {"coordinates", "attacks"} or \
               type(request["coordinates"]) is not int or not 1 <= request["coordinates"] <= MAX_COORDINATES or \
               type(request["attacks"]) is not bool:
                raise ValueError("invalid native worker request")
            old_noise.prepare_worker_stack()
            report = native_trial(options.lazer_root, options.parameter_dir,
                                  request["coordinates"], attacks=request["attacks"])
            print(json.dumps(report, allow_nan=False), flush=True)
            return 0
        if options.prepare:
            prepare_parameters(options.lazer_root, options.parameter_dir, options.sage, options.timeout)
            return 0
        if options.describe:
            report = describe_profile()
        elif options.local:
            report = run_local_sweep(options.coordinates, options.repetitions)
        else:
            report = run_native_sweep(options.lazer_root, options.parameter_dir,
                                     options.coordinates, options.repetitions, options.timeout)
        report["source_sha256"] = {"runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "numeric": hashlib.sha256(Path(radix.__file__).read_bytes()).hexdigest(),
            "relation": hashlib.sha256(Path(packed.__file__).read_bytes()).hexdigest()}
        if options.output is not None:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            with options.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            print(f"JSON: {options.output}")
        elif options.describe:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        if options.run:
            for row in report["summary"]:
                print(f"{row['coordinates']:5d} coordinates: prove {row['median_prove_ms']:.2f} ms; verify {row['median_verify_ms']:.2f} ms; {row['median_proof_bytes']} bytes")
        return 0
    except (ValueError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"COMPACT NOISE FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
