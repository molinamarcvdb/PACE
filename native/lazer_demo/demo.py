"""Genuine LaZer C/Python linear-proof experiment with isolated native workers.

This proves the upstream norm-bounded ring relation, not OPA input validity.
Native failures and timeouts fail the experiment; neither counts as rejection.
"""

import argparse
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

if __package__:
    from . import lazer_profile as profile
else:
    import lazer_profile as profile


class DemoError(RuntimeError):
    """The real native experiment did not complete successfully."""


def _bytes(value: object, name: str, size: int) -> bytes:
    if not isinstance(value, bytes) or len(value) != size:
        raise ValueError(f"{name} must contain exactly {size} bytes")
    return value


@dataclass(frozen=True)
class Statement:
    """Public data only. The witness and its sampling seed are never serialized."""

    context: bytes
    matrix_seed: bytes
    target: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        _bytes(self.context, "context", 32)
        _bytes(self.matrix_seed, "matrix_seed", 32)
        if (
            not isinstance(self.target, tuple)
            or len(self.target) != profile.MATRIX_ROWS
        ):
            raise ValueError("target must contain four polynomials")
        for row in self.target:
            if not isinstance(row, tuple) or len(row) != profile.RING_DEGREE:
                raise ValueError("each target polynomial must contain 256 coefficients")
            if any(
                type(value) is not int or not 0 <= value < profile.RING_MODULUS
                for value in row
            ):
                raise ValueError(
                    "target coefficients must be canonical integer residues"
                )

    @property
    def public_parameter_seed(self) -> bytes:
        return hashlib.sha256(
            b"pace-lazer-linear-demo-context-v1\x00" + self.context
        ).digest()

    def to_dict(self) -> dict:
        return {
            "profile": profile.PROFILE_ID,
            "context": self.context.hex(),
            "matrix_seed": self.matrix_seed.hex(),
            "target": [list(row) for row in self.target],
        }

    @classmethod
    def from_dict(cls, data: object) -> "Statement":
        if not isinstance(data, dict) or set(data) != {
            "profile",
            "context",
            "matrix_seed",
            "target",
        }:
            raise ValueError("unexpected statement fields")
        if data["profile"] != profile.PROFILE_ID:
            raise ValueError("unknown proof profile")
        if not isinstance(data["target"], list) or any(
            not isinstance(row, list) for row in data["target"]
        ):
            raise ValueError("target must be a list of coefficient lists")
        for name in ("context", "matrix_seed"):
            if not isinstance(data[name], str) or len(data[name]) != 64:
                raise ValueError(f"{name} must be a 32-byte hexadecimal string")
        return cls(
            bytes.fromhex(data["context"]),
            bytes.fromhex(data["matrix_seed"]),
            tuple(tuple(row) for row in data["target"]),
        )


@dataclass(frozen=True)
class Bundle:
    statement: Statement
    proof: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.statement, Statement):
            raise TypeError("a Statement is required")
        if (
            not isinstance(self.proof, bytes)
            or len(self.proof) > profile.MAX_PROOF_BYTES
        ):
            raise ValueError("proof must be bytes within the laboratory size limit")

    def to_dict(self) -> dict:
        return {"statement": self.statement.to_dict(), "proof": self.proof.hex()}

    @classmethod
    def from_dict(cls, data: object) -> "Bundle":
        if not isinstance(data, dict) or set(data) != {"statement", "proof"}:
            raise ValueError("unexpected proof-bundle fields")
        proof_hex = data["proof"]
        if (
            not isinstance(proof_hex, str)
            or len(proof_hex) > 2 * profile.MAX_PROOF_BYTES
        ):
            raise ValueError("proof encoding exceeds the laboratory limit")
        return cls(Statement.from_dict(data["statement"]), bytes.fromhex(proof_hex))


class NativeBackend:
    """Existing upstream C engine and its supplied CFFI interface."""

    def __init__(self, root: Path):
        profile.check_checkout(root, require_native=True)
        python_dir = root.resolve() / "python"
        sys.path[:0] = [str(python_dir), str(python_dir / "demo")]
        try:
            self.lazer = importlib.import_module("lazer")
            parameters = importlib.import_module("_demo_params_cffi")
        except (ImportError, OSError) as error:
            raise DemoError(
                "LaZer C/CFFI binaries are unavailable. Run native/lazer_demo/build.py "
                "on the supported Linux machine and use its isolated Python runtime. "
                f"Loader diagnostic: {type(error).__name__}: {error}"
            ) from error
        if Path(self.lazer.__file__).resolve() != python_dir / "lazer.py":
            raise DemoError("An unrelated lazer module was imported")
        self.params = parameters.lib.get_params("param")
        if self.params == self.lazer.ffi.NULL:
            raise DemoError("The pinned LaZer parameter object is missing")
        self.ring = self.lazer.polyring_t(profile.RING_DEGREE, profile.RING_MODULUS)

    def matrix(self, seed: bytes):
        matrix = self.lazer.polymat_t(
            self.ring, profile.MATRIX_ROWS, profile.WITNESS_POLYNOMIALS
        )
        matrix.urandom(profile.RING_MODULUS, seed, 0)
        return matrix

    def generate(self, context: bytes) -> tuple[Bundle, float]:
        _bytes(context, "context", 32)
        matrix_seed = os.urandom(32)
        matrix = self.matrix(matrix_seed)
        witness = self.lazer.polyvec_t(self.ring, profile.WITNESS_POLYNOMIALS)
        # Fresh private randomness, independent of both public seeds. This
        # preserves the example's fresh-witness profile (wrej=0).
        witness.brandom(1, os.urandom(32), 0)
        target = -matrix * witness
        target.redc()
        coefficients = tuple(
            tuple(value % profile.RING_MODULUS for value in target[row].to_list())
            for row in range(profile.MATRIX_ROWS)
        )
        statement = Statement(context, matrix_seed, coefficients)
        prover = self.lazer.lin_prover_state_t(
            statement.public_parameter_seed, self.params
        )
        prover.set_statement(matrix, target)
        prover.set_witness(witness)
        started = time.perf_counter()
        proof = prover.prove()  # Real C proof with system randomness, not a fixture.
        milliseconds = (time.perf_counter() - started) * 1000
        if not isinstance(proof, bytes) or not proof:
            raise DemoError("Native prover did not return proof bytes")
        return Bundle(statement, proof), milliseconds

    def verify(self, bundle: Bundle) -> tuple[bool, str, float]:
        if not bundle.proof:
            return False, "empty_proof", 0.0
        statement = bundle.statement
        matrix = self.matrix(statement.matrix_seed)
        flat = [value for row in statement.target for value in row]
        target = self.lazer.polyvec_t(self.ring, profile.MATRIX_ROWS, flat)
        # The wire format is canonical; match the prover's centered lift before
        # LaZer maps the application-ring equation into its internal proof ring.
        target.redc()
        verifier = self.lazer.lin_verifier_state_t(
            statement.public_parameter_seed, self.params
        )
        verifier.set_statement(matrix, target)
        ffi, lib = self.lazer.ffi, self.lazer.lib
        # The upstream Python wrapper discards the C decoder's consumed length.
        # Check it explicitly so an accepted proof plus trailing bytes fails.
        # Zero guard + process isolation are laboratory safeguards only; they
        # are not a substitute for a reviewed, length-aware adversarial decoder.
        buffer = ffi.new("uint8_t[]", len(bundle.proof) + profile.DECODER_GUARD_BYTES)
        ffi.memmove(buffer, bundle.proof, len(bundle.proof))
        consumed = ffi.new("size_t[1]")
        started = time.perf_counter()
        native_accept = lib.lin_verifier_verify(verifier.ptr, buffer, consumed)
        milliseconds = (time.perf_counter() - started) * 1000
        if native_accept != 1:
            return False, "native_verifier_rejected", milliseconds
        if consumed[0] != len(bundle.proof):
            return False, "noncanonical_proof_length", milliseconds
        return True, "native_verifier_accepted", milliseconds


def tampered_cases(bundle: Bundle) -> dict[str, Bundle]:
    if not bundle.proof:
        raise ValueError("tampering requires a generated nonempty proof")
    statement = bundle.statement
    target = [list(row) for row in statement.target]
    target[0][0] = (target[0][0] + 1) % profile.RING_MODULUS
    matrix_seed = bytes([statement.matrix_seed[0] ^ 1]) + statement.matrix_seed[1:]
    context = bytes([statement.context[0] ^ 1]) + statement.context[1:]
    changed_proof = bytes([bundle.proof[0] ^ 1]) + bundle.proof[1:]
    return {
        "changed_target": replace(
            bundle,
            statement=replace(statement, target=tuple(tuple(row) for row in target)),
        ),
        "changed_matrix": replace(
            bundle, statement=replace(statement, matrix_seed=matrix_seed)
        ),
        "changed_context": replace(
            bundle, statement=replace(statement, context=context)
        ),
        "changed_proof_byte": replace(bundle, proof=changed_proof),
        "truncated_proof": replace(bundle, proof=bundle.proof[:-1]),
        "appended_proof_byte": replace(bundle, proof=bundle.proof + b"\x00"),
        "empty_proof": replace(bundle, proof=b""),
    }


def worker(request: dict, root: Path) -> dict:
    if not isinstance(request, dict):
        raise TypeError("worker request must be an object")
    if request.get("operation") == "generate" and set(request) == {
        "operation",
        "context",
    }:
        if not isinstance(request["context"], str) or len(request["context"]) != 64:
            raise ValueError("context must be a 32-byte hexadecimal string")
        backend = NativeBackend(root)
        bundle, milliseconds = backend.generate(bytes.fromhex(request["context"]))
        return {
            "status": "generated",
            "bundle": bundle.to_dict(),
            "prove_ms": milliseconds,
        }
    if request.get("operation") == "verify" and set(request) == {"operation", "bundle"}:
        bundle = Bundle.from_dict(request["bundle"])
        backend = NativeBackend(root)
        accepted, reason, milliseconds = backend.verify(bundle)
        return {
            "status": "accepted" if accepted else "rejected",
            "reason": reason,
            "verify_ms": milliseconds,
        }
    raise ValueError("unknown worker operation or fields")


def call_worker(request: dict, root: Path, timeout: int) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--lazer-root",
        str(root),
    ]
    payload = json.dumps(request, separators=(",", ":"))
    if len(payload.encode()) > profile.MAX_WORKER_INPUT_BYTES:
        raise DemoError("Worker request exceeds the laboratory size limit")
    try:
        result = subprocess.run(
            command,
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise DemoError(
            "Native worker timed out; this is NOT a verified rejection"
        ) from error
    if result.returncode:
        raise DemoError(
            f"Native worker failed (exit {result.returncode}); NOT a verified rejection. "
            + result.stderr[-2000:]
        )
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise DemoError("Native worker returned no valid result") from error
    if not isinstance(response, dict) or response.get("status") not in {
        "generated",
        "accepted",
        "rejected",
    }:
        raise DemoError("Native worker returned an unexpected result")
    return response


def run_demo(root: Path, repetitions: int, timeout: int) -> dict:
    if repetitions < 1 or timeout < 1:
        raise ValueError("repetitions and timeout must be positive")
    profile.check_checkout(root)
    trials = []
    for index in range(repetitions):
        print(
            f"Trial {index + 1}/{repetitions}: generating a real proof...", flush=True
        )
        generated = call_worker(
            {"operation": "generate", "context": os.urandom(32).hex()}, root, timeout
        )
        if generated["status"] != "generated":
            raise DemoError("Native worker did not generate a proof")
        bundle = Bundle.from_dict(generated["bundle"])
        cases = {"valid": bundle, **tampered_cases(bundle)}
        checks = {}
        for name, candidate in cases.items():
            response = call_worker(
                {"operation": "verify", "bundle": candidate.to_dict()}, root, timeout
            )
            expected = "accepted" if name == "valid" else "rejected"
            if response["status"] != expected:
                raise DemoError(
                    f"{name}: expected {expected}, got {response['status']}"
                )
            checks[name] = response
            print(f"  {name}: {response['status']} ({response['reason']})", flush=True)
        trials.append(
            {
                "proof_bytes": len(bundle.proof),
                "prove_ms": generated["prove_ms"],
                "checks": checks,
            }
        )
    return {
        "scope": "upstream norm-bounded linear proof; NOT OPA accepted-input validity",
        "profile": profile.PROFILE_ID,
        "upstream_revision": profile.UPSTREAM_REVISION,
        "source_patch": profile.SOURCE_PATCH_ID,
        "relation": "A*w + t = 0 over Z_p[X]/(X^256+1); ||w||_2^2 <= 2048",
        "ring_modulus": profile.RING_MODULUS,
        "matrix_shape": [profile.MATRIX_ROWS, profile.WITNESS_POLYNOMIALS],
        "repetitions": repetitions,
        "valid_acceptances": repetitions,
        "tampered_rejections": repetitions * len(tampered_cases(bundle)),
        "worker_failures": 0,
        "median_prove_ms": statistics.median(trial["prove_ms"] for trial in trials),
        "median_valid_verify_ms": statistics.median(
            trial["checks"]["valid"]["verify_ms"] for trial in trials
        ),
        "trials": trials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lazer-root", type=Path, default=profile.DEFAULT_ROOT)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--output", type=Path, help="Create a new JSON result file; never overwrite"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if min(args.repetitions, args.timeout) < 1:
        parser.error("repetitions and timeout must be positive")
    try:
        if args.worker:
            payload = sys.stdin.buffer.read(profile.MAX_WORKER_INPUT_BYTES + 1)
            if len(payload) > profile.MAX_WORKER_INPUT_BYTES:
                raise DemoError("Worker request exceeds the laboratory size limit")
            print(json.dumps(worker(json.loads(payload), args.lazer_root)), flush=True)
        else:
            if args.output and args.output.exists():
                raise DemoError(f"Result file exists; choose a new name: {args.output}")
            report = run_demo(args.lazer_root, args.repetitions, args.timeout)
            print(json.dumps(report, indent=2), flush=True)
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
        print(f"DEMO FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
