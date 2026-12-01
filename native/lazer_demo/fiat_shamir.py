"""Regression oracle/probe for the local toolbox Fiat--Shamir patch.

The Python encoder is independent of LaZer's C coder. The native mode compiles
the *actual patched helper functions* and compares their outputs with it. This
is a transcript-dependency check, not a knowledge extractor or a security proof.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import lazer_profile as profile
else:
    import lazer_profile as profile

COEFFICIENT_DOMAIN = b"PACE-LaZer-tbox-coeff-v1"
POLYNOMIAL_DOMAIN = b"PACE-LaZer-tbox-poly-v1"


def vector_encoding(tag, vector, *, degree, modulus):
    """Typed, shape-bound residue encoding, with the upstream coder end bit."""
    if type(tag) is not int or not 0 <= tag < 2**32:
        raise ValueError("invalid vector tag")
    if type(degree) is not int or degree < 1:
        raise ValueError("invalid degree")
    if type(modulus) is not int or modulus < 2:
        raise ValueError("invalid modulus")
    prefix = tag.to_bytes(4, "little") + int(vector is not None).to_bytes(4, "little")
    if vector is None:
        return prefix
    bits = modulus.bit_length()
    result = bytearray(prefix)
    for value in (len(vector), degree, bits):
        result.extend(value.to_bytes(4, "little"))
    for polynomial in vector:
        if len(polynomial) != degree or any(type(c) is not int for c in polynomial):
            raise ValueError("invalid polynomial")
        # _uencode writes low bits of each nonnegative coefficient first.
        encoded = sum((c % modulus) << (bits * k) for k, c in enumerate(polynomial))
        encoded |= 1 << (bits * degree)  # coder_enc_end marker
        result.extend(encoded.to_bytes((bits * degree) // 8 + 1, "little"))
    return bytes(result)


def batch_seed(projection_seed, z3, z4, tg, *, degree, modulus):
    if type(projection_seed) is not bytes or len(projection_seed) != 32:
        raise ValueError("projection seed must be 32 bytes")
    message = COEFFICIENT_DOMAIN + projection_seed
    for tag, value in ((3, z3), (4, z4), (5, tg)):
        message += vector_encoding(tag, value, degree=degree, modulus=modulus)
    return hashlib.shake_128(message).digest(32)


def quad_seed(coeff_seed, h_batch, *, degree, modulus):
    if type(coeff_seed) is not bytes or len(coeff_seed) != 32:
        raise ValueError("coefficient seed must be 32 bytes")
    return hashlib.shake_128(POLYNOMIAL_DOMAIN + coeff_seed + vector_encoding(
        6, h_batch, degree=degree, modulus=modulus)).digest(32)


def fixture_vectors(degree):
    return tuple((tuple((j + 1) * (k + 1) * (-1 if k % 2 else 1)
                        for k in range(degree)),) for j in range(4))


def expected_probe(modulus, degree):
    seed = bytes(range(32))
    z3, z4, tg, h = fixture_vectors(degree)
    common = dict(degree=degree, modulus=modulus)
    original = batch_seed(seed, z3, z4, tg, **common)
    result = {"batch": original.hex(), "quad": quad_seed(original, h, **common).hex()}
    for index, name in enumerate(("z3", "z4", "tg")):
        vectors = [z3, z4, tg]
        changed = list(vectors[index][0])
        changed[1] += 1
        vectors[index] = (tuple(changed),)
        result[name] = batch_seed(seed, *vectors, **common).hex()
    changed_h = (tuple(value + (k == 1) for k, value in enumerate(h[0])),)
    result["h"] = quad_seed(original, changed_h, **common).hex()
    result["no_z3"] = batch_seed(seed, None, z4, tg, **common).hex()
    result["no_z4"] = batch_seed(seed, z3, None, tg, **common).hex()
    result["no_responses"] = batch_seed(seed, None, None, tg, **common).hex()
    return result


def checked_process(command, *, timeout, **options):
    """Retain compiler/loader diagnostics without counting failures as rejects."""
    try:
        return subprocess.run(command, text=True, capture_output=True, check=True,
                              timeout=timeout, **options)
    except subprocess.CalledProcessError as error:
        diagnostic = (error.stderr or error.stdout or "no diagnostics")[-6000:]
        raise RuntimeError(f"Native transcript probe failed ({error.returncode}): {diagnostic}") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Native transcript probe timed out; no successful result") from error


def native_probe(root, *, parameter_header=None, cc="gcc", timeout=120):
    """Compile against the real library. Crashes/timeouts are failures, not rejects."""
    root = Path(root).resolve()
    profile.check_checkout(root, require_native=True)
    source = (root / "src/lin-proofs.c").read_text()
    start = source.index("/* PACE_FS_HELPERS_BEGIN")
    stop = source.index("/* PACE_FS_HELPERS_END */", start)
    helpers = source[start:stop]
    harness = Path(__file__).with_name("fiat_shamir_probe.c").read_text()
    if parameter_header is not None:
        harness = harness.replace('"python/demo/demo_params.h"',
                                  json.dumps(str(Path(parameter_header).resolve())))
    with tempfile.TemporaryDirectory(prefix="pace-fs-probe-") as tmp:
        folder = Path(tmp)
        # These are generated probe build inputs, not changes to upstream.
        (folder / "pace_fs_helpers.h").write_text(helpers)
        executable = folder / "probe"
        compiled = checked_process([
            cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror=implicit-function-declaration",
            "-I", str(root), "-I", str(folder), "-x", "c", "-",
            "-L", str(root), "-Wl,-rpath," + str(root), "-llazer", "-lgmp", "-lmpfr", "-lm",
            "-o", str(executable),
        ], input=harness, timeout=timeout)
        run = checked_process([str(executable)], timeout=timeout)
    measured = json.loads(run.stdout)
    expected = expected_probe(measured["modulus"], measured["degree"])
    if measured["digests"] != expected or not measured["canonical_and_nonmutating"]:
        raise RuntimeError("Native Fiat--Shamir probe differs from independent oracle")
    return {"source_patch": profile.SOURCE_PATCH_ID, "native_probe_passed": True,
            "digest_comparisons": len(expected), "canonical_and_nonmutating": True,
            "layout": {**measured["layout"], "modulus": measured["modulus"]},
            "compiler_warnings": compiled.stderr, "proof_security_claim": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lazer-root", type=Path, default=profile.DEFAULT_ROOT)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.timeout < 1:
        parser.error("timeout must be positive")
    if args.output.exists():
        parser.error("choose a fresh output file")
    try:
        result = native_probe(args.lazer_root, cc=args.cc, timeout=args.timeout)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"TRANSCRIPT CHECK FAILED: {error}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Native transcript probe passed: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
