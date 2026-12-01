"""Generate/test a new LaZer profile for the OPALWR arithmetic slice.

The private checker tests concrete SHAKE. The public linear proof does NOT:
its second-mask vector is an independent private bounded variable. Neither
this experiment nor its generated profile may authorize committee admission.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import replace
from pathlib import Path

# Load only the four stdlib-only reference modules. Importing the live
# prototype package's eager __init__ would also import NumPy/cryptography,
# which are intentionally absent from the isolated CFFI runtime. The private
# package alias keeps that runtime separate without copying the arithmetic.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATH_PACKAGE = "_pace_opalwr_relation_math"
if MATH_PACKAGE not in sys.modules:
    package = types.ModuleType(MATH_PACKAGE)
    package.__path__ = [str(PROJECT_ROOT / "asyncddp" / "prototype")]
    sys.modules[MATH_PACKAGE] = package
reference = importlib.import_module(MATH_PACKAGE + ".opalwr")
relation = importlib.import_module(MATH_PACKAGE + ".opalwr_input_relation")
LWRCodec, LWRMaskGenerator = reference.LWRCodec, reference.LWRMaskGenerator
ARITHMETIC_SCOPE = relation.ARITHMETIC_SCOPE
MISSING_PROOF_CONSTRAINTS = relation.MISSING_PROOF_CONSTRAINTS
InputContext, InputStatement, RelationSetup = (
    relation.InputContext,
    relation.InputStatement,
    relation.RelationSetup,
)
arithmetic_assignment = relation.arithmetic_assignment
compile_arithmetic_slice = relation.compile_arithmetic_slice
prepare_private_input = relation.prepare_private_input

if __package__:
    from . import lazer_profile as profile
    from .demo import DemoError
else:
    import lazer_profile as profile
    from demo import DemoError

DEFAULT_PARAMETERS = Path(__file__).resolve().parent / ".build" / "opa-arithmetic-context-v3"
PARAMETER_FILENAME = "opa_arithmetic_params"
MAX_ARITHMETIC_PROOF_BYTES = 4 << 20
PROOF_SETUP_POLICY = "independent OS-random public seed from the locally approved parameter profile"
TRIAL_CASES = (
    "valid",
    "changed_label",
    "changed_upload_id",
    "changed_metadata",
    "changed_masked_input",
    "changed_proof_byte",
    "truncated_proof",
    "appended_proof_byte",
    "empty_proof",
)


def binary_codegen_source(source: str) -> str:
    """Keep binary partitions in Ajtai, as the pinned generator requires.

    The upstream optimizer attempts moving every partition to BDLOP, but
    later explicitly asserts wbin[i] == 0 for all BDLOP partitions. Its
    Pm binary constraints are unimplemented. Guard only that optimization
    in a separate copy; never alter the pinned checkout or native proof code.
    """
    selection = """    for i in ajtai:
        if wl2_[i] > maxval:
            maxval = wl2_[i]
            maxidx = i

    ajtai_prev = ajtai.copy()"""
    guarded = """    for i in ajtai:
        if wbin[i] == 1:
            continue
        if wl2_[i] > maxval:
            maxval = wl2_[i]
            maxidx = i

    if maxval == 0:
        break

    ajtai_prev = ajtai.copy()"""
    if source.count(selection) != 1:
        raise DemoError(
            "Pinned parameter generator differs from the inspected optimization"
        )
    return source.replace(selection, guarded, 1)


def experiment_setup() -> RelationSetup:
    """Small arithmetic configuration, with NO claimed LWR security level."""
    return RelationSetup(
        LWRMaskGenerator(257, 8, ((23, 7), (11, 17))), LWRCodec(2, 8, 2, 2), 2, 3
    )


def experiment_context() -> InputContext:
    return InputContext(
        os.urandom(32), os.urandom(32), "client", 0, os.urandom(16), os.urandom(32)
    )


def describe_profile() -> dict:
    setup = experiment_setup()
    statement = InputStatement(
        setup,
        InputContext(bytes(32), bytes(32), "client", 0, bytes(16), bytes(32)),
        (0, 0),
    )
    system = compile_arithmetic_slice(statement)
    return {
        "scope": ARITHMETIC_SCOPE,
        "complete_input_validity": False,
        "missing_constraints": list(MISSING_PROOF_CONSTRAINTS),
        "upstream_revision": profile.UPSTREAM_REVISION,
        "profile_digest": system.profile_digest(),
        "ring_degree": system.ring_degree,
        "proof_modulus": system.proof_modulus,
        "rows": system.native_rows,
        "binary_columns": system.native_columns,
        "statement_binding": system.statement_binding.profile_data(),
        "proof_setup_policy": PROOF_SETUP_POLICY,
        "setup": setup.public_data(),
        "generator_policy": "binary partitions remain in Ajtai; no BDLOP binary constraints",
    }


def prepare_parameters(root: Path, destination: Path, sage: str, timeout: int) -> None:
    """Generate fresh parameters outside the pinned checkout; never overwrite."""
    setup = experiment_setup()
    statement = InputStatement(setup, experiment_context(), (0, 0))
    prepare_binary_profile(
        root,
        destination,
        compile_arithmetic_slice(statement),
        describe_profile(),
        PARAMETER_FILENAME,
        sage,
        timeout,
    )


def prepare_binary_profile(root, destination, system, report, filename, sage, timeout):
    """Shared generation for the two real binary-relation experiments."""
    if system.statement_binding is None or any(
        report.get(key) != expected
        for key, expected in (
            ("profile_digest", system.profile_digest()),
            ("rows", system.native_rows),
            ("binary_columns", system.native_columns),
            ("statement_binding", system.statement_binding.profile_data()),
            ("proof_setup_policy", PROOF_SETUP_POLICY),
        )
    ):
        raise DemoError("Parameter preparation requires the exact statement-bound profile")
    profile.check_checkout(root)
    destination = destination.resolve()
    if destination.exists():
        raise DemoError("Parameter directory already exists; choose a new destination")
    # Public configuration, sampled once before real submissions. Never derive
    # this seed from an upload or let a remote prover choose it per statement.
    setup_seed = os.urandom(32)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="opa-parameters-", dir=destination.parent
    ) as tmp:
        stage = Path(tmp) / "profile"
        stage.mkdir()
        specification = stage / f"{filename}.py"
        specification.write_text(system.parameter_source())
        generator_script = stage / "lin-codegen-binary.sage"
        generator_script.write_text(
            binary_codegen_source((root / "scripts" / "lin-codegen.sage").read_text())
        )
        print("Generating NEW binary-relation parameters with Sage...", flush=True)
        generated = subprocess.run(
            [sage, str(generator_script), str(specification)],
            cwd=root.resolve() / "scripts",
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if generated.returncode or not generated.stdout.strip():
            raise DemoError("Parameter generation failed: " + generated.stderr[-2000:])
        # Preserve diagnostics, but do not confuse successful generation with
        # approval of the concrete security profile.
        (stage / "generation.stderr.txt").write_text(generated.stderr)
        header = stage / f"{filename}.h"
        header.write_text(generated.stdout)
        if "static const lin_params_t param " not in generated.stdout:
            raise DemoError("Generator returned no expected linear parameter object")
        print(
            "Compiling the new parameter binding in the isolated runtime...", flush=True
        )
        subprocess.run(
            [
                sys.executable,
                str(root.resolve() / "python" / "params_cffi_build.py"),
                str(header),
                str(root.resolve()),
            ],
            cwd=stage,
            check=True,
            timeout=timeout,
        )
        report = dict(report)
        report["proof_setup_seed"] = setup_seed.hex()
        report["header_sha256"] = hashlib.sha256(header.read_bytes()).hexdigest()
        report["specification_sha256"] = hashlib.sha256(
            specification.read_bytes()
        ).hexdigest()
        report["generator_sha256"] = hashlib.sha256(
            generator_script.read_bytes()
        ).hexdigest()
        (stage / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
        # The generated binding includes an absolute header path in its source,
        # but loads no files from that path after compilation.
        stage.rename(destination)
    print(
        f"Parameters prepared: {destination}\nNative arithmetic proof checks still pending.",
        flush=True,
    )


def check_parameters(directory: Path) -> dict:
    """Require this experiment's generated profile, not the old demo header."""
    return check_binary_profile(directory, describe_profile(), PARAMETER_FILENAME)


def check_binary_profile(directory, expected, filename):
    report = json.loads((directory / "profile.json").read_text())
    if not isinstance(report, dict) or set(report) != set(expected) | {
        "header_sha256",
        "specification_sha256",
        "generator_sha256",
        "proof_setup_seed",
    }:
        raise DemoError("Unexpected arithmetic profile manifest")
    if any(report[key] != value for key, value in expected.items()):
        raise DemoError("Arithmetic parameters do not match the exact current relation")
    proof_setup_seed(report)
    for name, key in (("h", "header_sha256"), ("py", "specification_sha256")):
        digest = hashlib.sha256(
            (directory / f"{filename}.{name}").read_bytes()
        ).hexdigest()
        if digest != report[key]:
            raise DemoError("Generated parameter file changed after profile creation")
    if (
        hashlib.sha256((directory / "lin-codegen-binary.sage").read_bytes()).hexdigest()
        != report["generator_sha256"]
    ):
        raise DemoError("Recorded parameter generator changed after profile creation")
    return report


def proof_setup_seed(report):
    """Read only a locally approved manifest's canonical public setup seed."""
    encoded = report.get("proof_setup_seed")
    if not isinstance(encoded, str) or len(encoded) != 64:
        raise DemoError("Proof setup seed must be 32 canonical hexadecimal bytes")
    try:
        seed = bytes.fromhex(encoded)
    except ValueError as error:
        raise DemoError("Proof setup seed must be canonical hexadecimal") from error
    if len(seed) != 32 or seed.hex() != encoded:
        raise DemoError("Proof setup seed must be 32 canonical hexadecimal bytes")
    return seed


class ArithmeticNativeBackend:
    parameter_filename = PARAMETER_FILENAME
    check_parameters = staticmethod(check_parameters)
    compile_statement = staticmethod(compile_arithmetic_slice)
    witness_assignment = staticmethod(arithmetic_assignment)

    def __init__(self, root: Path, parameters: Path, *, expected_setup_seed=None):
        self.report = self.check_parameters(parameters)
        self.proof_setup_seed = proof_setup_seed(self.report)
        if expected_setup_seed is not None:
            if not isinstance(expected_setup_seed, bytes) or len(expected_setup_seed) != 32:
                raise DemoError("Pinned proof setup seed must have 32 bytes")
            if self.proof_setup_seed != expected_setup_seed:
                raise DemoError("Proof setup seed does not match the pinned configuration")
        profile.check_checkout(root, require_native=True)
        sys.path[:0] = [str(root.resolve() / "python"), str(parameters.resolve())]
        try:
            self.lazer = importlib.import_module("lazer")
            binding = importlib.import_module(f"_{self.parameter_filename}_cffi")
        except (ImportError, OSError) as error:
            raise DemoError(
                f"New arithmetic bindings unavailable: {type(error).__name__}: {error}"
            ) from error
        if (
            Path(self.lazer.__file__).resolve()
            != root.resolve() / "python" / "lazer.py"
        ):
            raise DemoError("An unrelated LaZer implementation was imported")
        if Path(binding.__file__).resolve().parent != parameters.resolve():
            raise DemoError("An unrelated arithmetic parameter binding was imported")
        self.params = binding.lib.get_params("param")
        if self.params == self.lazer.ffi.NULL:
            raise DemoError("New binary parameter object is missing")
        self.ring = self.lazer.polyring_t(
            self.report["ring_degree"], self.report["proof_modulus"]
        )

    def relation(self, statement: InputStatement):
        system = self.compile_statement(statement)
        if system.profile_digest() != self.report["profile_digest"]:
            raise DemoError("Statement does not match the compiled arithmetic profile")
        matrix = self.lazer.polymat_t(self.ring, system.native_rows, system.native_columns)
        target = self.lazer.polyvec_t(self.ring, system.native_rows)
        for row_index, equation in enumerate(system.equations):
            for column, coefficient in equation.terms:
                matrix.set_elem(coefficient, row_index, column, 0)
            target.set_elem(-equation.target, row_index, 0)
        self.bind_public_statement(system, matrix, target)
        matrix.redc()
        target.redc()
        return system, matrix, target

    def bind_public_statement(self, system, matrix, target):
        """Append identity rows v_k = digest_bits_k to the hashed relation.

        These whole-polynomial equations bind all 256 public digest bits;
        they are neither a private SHA-256 circuit nor a new setup seed.
        LaZer's existing statement hash covers the matrix and target.
        """
        binding = system.statement_binding
        if binding is None or binding.ring_degree != system.ring_degree:
            raise DemoError("Native proof requires a statement-bound compiler profile")
        for offset, coefficients in enumerate(binding.polynomials):
            row = len(system.equations) + offset
            matrix.set_elem(1, row, system.columns + offset, 0)
            for lane, bit in enumerate(coefficients):
                target.set_elem(-bit, row, lane)

    def private_vector(self, system):
        """Allocate the witness and insert its known public digest columns."""
        if system.statement_binding is None:
            raise DemoError("Native proof requires a statement-bound compiler profile")
        private = self.lazer.polyvec_t(self.ring, system.native_columns)
        for offset, coefficients in enumerate(system.statement_binding.polynomials):
            for lane, bit in enumerate(coefficients):
                private.set_elem(bit, system.columns + offset, lane)
        return private

    def prove(self, statement, witness):
        system, matrix, target = self.relation(statement)
        bits = system.encode_witness(self.witness_assignment(statement, witness))
        private = self.private_vector(system)
        for column, bit in enumerate(bits):
            private.set_elem(bit, column, 0)
        prover = self.lazer.lin_prover_state_t(self.proof_setup_seed, self.params)
        prover.set_statement(matrix, target)
        prover.set_witness(private)
        started = time.perf_counter()
        proof = prover.prove()
        elapsed = (time.perf_counter() - started) * 1000
        if (
            not isinstance(proof, bytes)
            or not 0 < len(proof) <= MAX_ARITHMETIC_PROOF_BYTES
        ):
            raise DemoError(
                "Arithmetic prover returned no proof within the laboratory size limit"
            )
        return proof, elapsed

    def verify(self, statement, proof):
        if not isinstance(proof, bytes) or len(proof) > MAX_ARITHMETIC_PROOF_BYTES:
            raise DemoError("Invalid laboratory proof encoding")
        if not proof:
            return {"accepted": False, "reason": "empty_proof", "verify_ms": 0.0}
        _, matrix, target = self.relation(statement)
        verifier = self.lazer.lin_verifier_state_t(
            self.proof_setup_seed, self.params
        )
        verifier.set_statement(matrix, target)
        ffi, lib = self.lazer.ffi, self.lazer.lib
        # Same laboratory guard/consumed-length policy as the engine demo.
        # Upstream has no length-aware hostile network decoder.
        buffer = ffi.new("uint8_t[]", len(proof) + profile.DECODER_GUARD_BYTES)
        ffi.memmove(buffer, proof, len(proof))
        consumed = ffi.new("size_t[1]")
        started = time.perf_counter()
        accepted = lib.lin_verifier_verify(verifier.ptr, buffer, consumed)
        elapsed = (time.perf_counter() - started) * 1000
        reason = (
            "native_verifier_rejected"
            if accepted != 1
            else "noncanonical_proof_length"
            if consumed[0] != len(proof)
            else "native_verifier_accepted"
        )
        return {
            "accepted": accepted == 1 and consumed[0] == len(proof),
            "reason": reason,
            "verify_ms": elapsed,
        }


def native_trial(root: Path, parameters: Path) -> dict:
    backend = ArithmeticNativeBackend(root, parameters)
    statement, witness = prepare_private_input(
        experiment_setup(), experiment_context(), (1, -3)
    )
    proof, prove_ms = backend.prove(statement, witness)
    context = statement.context
    changed = lambda value: bytes([value[0] ^ 1]) + value[1:]
    cases = {
        "valid": (statement, proof),
        "changed_label": (
            replace(
                statement,
                context=replace(
                    context, collection_label=changed(context.collection_label)
                ),
            ),
            proof,
        ),
        "changed_upload_id": (
            replace(
                statement,
                context=replace(context, upload_id=changed(context.upload_id)),
            ),
            proof,
        ),
        "changed_metadata": (
            replace(
                statement,
                context=replace(
                    context, metadata_digest=changed(context.metadata_digest)
                ),
            ),
            proof,
        ),
        "changed_masked_input": (
            replace(
                statement,
                masked_input=(
                    (statement.masked_input[0] + 1) % 8,
                    statement.masked_input[1],
                ),
            ),
            proof,
        ),
        "changed_proof_byte": (statement, changed(proof)),
        "truncated_proof": (statement, proof[:-1]),
        "appended_proof_byte": (statement, proof + b"\x00"),
        "empty_proof": (statement, b""),
    }
    checks = {}
    for name, (candidate, candidate_proof) in cases.items():
        result = backend.verify(candidate, candidate_proof)
        if result["accepted"] != (name == "valid"):
            raise DemoError(f"Arithmetic proof check failed: {name}")
        checks[name] = result
    # No witness, proof bytes, seeds, pads, or private shares in the report.
    return {"proof_bytes": len(proof), "prove_ms": prove_ms, "checks": checks}


def run_trials(root: Path, parameters: Path, repetitions: int, timeout: int) -> dict:
    if repetitions < 1 or timeout < 1:
        raise ValueError("repetitions and timeout must be positive")
    report = check_parameters(parameters)
    trials = []
    for index in range(repetitions):
        print(
            f"Arithmetic trial {index + 1}/{repetitions}: genuine native proof...",
            flush=True,
        )
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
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
                f"Native arithmetic worker failed ({completed.returncode}); NOT a verified rejection. "
                + completed.stderr[-2000:]
            )
        result = json.loads(completed.stdout)
        check_trial_report(result)
        trials.append(result)
    report.update(
        {
            "source_patch": profile.SOURCE_PATCH_ID,
            "repetitions": repetitions,
            "valid_acceptances": repetitions,
            "tampered_rejections": 8 * repetitions,
            "worker_failures": 0,
            "median_prove_ms": statistics.median(t["prove_ms"] for t in trials),
            "median_valid_verify_ms": statistics.median(
                t["checks"]["valid"]["verify_ms"] for t in trials
            ),
            "trials": trials,
        }
    )
    return report


def check_trial_report(result: object, cases=TRIAL_CASES) -> None:
    """Never report expected verdicts as measured without the worker checks."""

    def timing(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    if not isinstance(result, dict) or set(result) != {
        "proof_bytes",
        "prove_ms",
        "checks",
    }:
        raise DemoError("Native arithmetic worker returned no complete result")
    if (
        type(result["proof_bytes"]) is not int
        or not 0 < result["proof_bytes"] <= MAX_ARITHMETIC_PROOF_BYTES
        or not timing(result["prove_ms"])
    ):
        raise DemoError("Native arithmetic worker returned invalid measurements")
    checks = result["checks"]
    if not isinstance(checks, dict) or set(checks) != set(cases):
        raise DemoError("Native arithmetic worker omitted required proof checks")
    for name, outcome in checks.items():
        if (
            not isinstance(outcome, dict)
            or set(outcome) != {"accepted", "reason", "verify_ms"}
            or type(outcome["accepted"]) is not bool
            or outcome["accepted"] != (name == "valid")
            or not timing(outcome["verify_ms"])
        ):
            raise DemoError(
                f"Native arithmetic worker returned an invalid verdict: {name}"
            )
        expected_reason = (
            "native_verifier_accepted"
            if name == "valid"
            else "empty_proof"
            if name == "empty_proof"
            else "noncanonical_proof_length"
            if name == "appended_proof_byte"
            else "native_verifier_rejected"
        )
        allowed_reasons = {expected_reason}
        if name in ("changed_proof_byte", "truncated_proof"):
            # A truncated zero suffix can be filled by the laboratory guard;
            # even if C accepts that buffer, the consumed-length check rejects
            # the actual supplied encoding. Do not call this a native rejection.
            allowed_reasons.add("noncanonical_proof_length")
        if outcome["reason"] not in allowed_reasons:
            raise DemoError(
                f"Native arithmetic worker did not verify the expected check: {name}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--describe", action="store_true")
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lazer-root", type=Path, default=profile.DEFAULT_ROOT)
    parser.add_argument("--parameter-dir", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--sage", default="sage")
    parser.add_argument("--timeout", type=int, default=900)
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
        report = (
            describe_profile()
            if args.describe
            else native_trial(args.lazer_root, args.parameter_dir)
            if args.worker
            else run_trials(
                args.lazer_root, args.parameter_dir, args.repetitions, args.timeout
            )
        )
        print(json.dumps(report, indent=None if args.worker else 2), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        print(f"ARITHMETIC EXPERIMENT FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
