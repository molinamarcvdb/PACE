"""Generate and load native parameters for live seed-sharing admission.

No finite hash lookup or DP-sampling circuit is used. The relation covers
the shared secrets and commitments, with public submission binding.
"""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from asyncddp.prototype.opalwr_input_relation import InputContext
from asyncddp.prototype.opalwr_seed_proof import (
    NativeSeedProofConfig, SeedProofSpec, SeedProofStatement,
    compile_seed_sharing, seed_assignment, ensure_native_stack, native_execution,
)

if __package__:
    from . import opa_arithmetic as arithmetic
else:
    from native.lazer_demo import opa_arithmetic as arithmetic


def profile_statement(spec):
    return SeedProofStatement(spec, InputContext(bytes(32), bytes(32), "client", 0,
                                               bytes(16), bytes(32)), bytes(32),
                              ((0,) * len(spec.key.message_matrix),) * spec.committee_size)


def describe_profile(spec):
    system = compile_seed_sharing(profile_statement(spec))
    return {"scope": "live seed-sharing/commitment relation with public submission binding",
            "production_security_claim": False,
            "upstream_revision": arithmetic.profile.UPSTREAM_REVISION,
            "profile_digest": system.profile_digest(), "ring_degree": system.ring_degree,
            "proof_modulus": system.proof_modulus, "rows": system.native_rows,
            "binary_columns": system.native_columns,
            "statement_binding": system.statement_binding.profile_data(),
            "proof_setup_policy": arithmetic.PROOF_SETUP_POLICY,
            "spec": spec.public_data()}


def parameter_filename(spec):
    # Different committee/profile bindings can coexist in one interpreter.
    return "pace_seed_" + spec.digest.hex()[:16]


def release_native_heap():
    """Return freed temporary glibc allocations before releasing a native slot.

    Dense scalar embeddings otherwise retain gigabytes in each persistent
    worker even after LaZer's state destructors have freed their objects.
    No live proof, matrix, parameter, or witness is freed by malloc_trim.
    """
    if sys.platform == "linux":
        libc = ctypes.CDLL(None)
        trim = libc.malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)


class SeedSharingNativeBackend(arithmetic.ArithmeticNativeBackend):
    compile_statement = staticmethod(compile_seed_sharing)
    witness_assignment = staticmethod(seed_assignment)

    def __init__(self, spec, root, parameters):
        ensure_native_stack()
        self.parameter_filename = parameter_filename(spec)
        self.check_parameters = lambda directory: arithmetic.check_binary_profile(
            directory, describe_profile(spec), self.parameter_filename)
        super().__init__(root, parameters)

    def prove(self, statement, witness):
        ensure_native_stack()
        with native_execution():
            try:
                return super().prove(statement, witness)
            finally:
                release_native_heap()

    def verify(self, statement, proof):
        ensure_native_stack()
        with native_execution():
            try:
                return super().verify(statement, proof)
            finally:
                release_native_heap()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--lazer-root", type=Path, default=arithmetic.profile.DEFAULT_ROOT)
    parser.add_argument("--parameter-dir", type=Path, required=True)
    parser.add_argument("--sage", default="sage")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--config-output", type=Path)
    args = parser.parse_args()
    spec = SeedProofSpec.from_data(json.loads(args.spec.read_text()))
    report = describe_profile(spec)
    if args.describe:
        print(json.dumps(report, indent=2))
    if args.prepare:
        arithmetic.prepare_binary_profile(args.lazer_root, args.parameter_dir,
                                         compile_seed_sharing(profile_statement(spec)), report,
                                         parameter_filename(spec), args.sage, args.timeout)
    if args.config_output:
        arithmetic.check_binary_profile(args.parameter_dir, report, parameter_filename(spec))
        config = NativeSeedProofConfig(spec, str(args.lazer_root.resolve()),
                                       str(args.parameter_dir.resolve()), hashlib.sha256(
                                           (args.parameter_dir / "profile.json").read_bytes()).hexdigest())
        if args.config_output.exists():
            raise ValueError("refusing to overwrite an existing admission configuration")
        args.config_output.write_text(json.dumps(config.public_data(), indent=2) + "\n")


if __name__ == "__main__":
    main()
