"""Regression checks for fresh batching domains and the full response bound.

Portable mode executes the exact patch helpers with an explicit integer test
adapter. Native mode uses the actual applied source and real LaZer arithmetic.
Neither mode implements a witness extractor or proves knowledge soundness.
"""

import argparse
import json
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from . import lazer_profile as profile
    from .fiat_shamir import checked_process
else:
    import lazer_profile as profile
    from fiat_shamir import checked_process

HELPERS = (("src/lin-proofs.c", "PACE_BATCH_DOMAIN"),
           ("src/lnp-quad.c", "PACE_RESPONSE_BOUND"))
EXPECTED_NORMS = {"zero": True, "boundary": True, "combined_oversize": False,
                  "z21_only_oversize": False, "residual_only_oversize": False,
                  "negative_boundary": True, "zero_allowance": False,
                  "individually_small_combined_oversize": False,
                  "aliased_vectors_counted_twice": False,
                  "last_polynomial_oversize": False}


def helper_sources(root=None):
    if root is None:
        # Complete added helper bodies, not invented copies of their logic.
        patch = profile.PATCH_FILES[2].read_text()
        additions = "\n".join(line[1:] for line in patch.splitlines()
                              if line.startswith("+") and not line.startswith("+++"))
        sources = {name: additions for name, _ in HELPERS}
    else:
        sources = {name: (Path(root) / name).read_text() for name, _ in HELPERS}
    result = []
    for name, tag in HELPERS:
        source = sources[name]
        start = source.index("/* " + tag + "_BEGIN")
        stop = source.index("/* " + tag + "_END */", start)
        result.append(source[start:stop])
    return "\n".join(result)


def validate_report(measured, *, portable):
    expected = {"batch_domains": [512, 513, 516, 517, 520, 521],
                "last_domain": 4294967295, "norm_cases": EXPECTED_NORMS,
                "small_domain_cases": 5265, "overflow_rejected": True,
                "native_sampler_checked": not portable, "portable_adapter": portable}
    if not portable:
        expected.update(same_domain_reproducible=True, distinct_domain_vectors=True)
    if measured != expected:
        raise RuntimeError("Backend check differs from the independent expected outcomes")


def probe(root=None, *, cc=None, timeout=120, portable=False):
    if not portable:
        if root is None:
            raise ValueError("native mode requires the pinned LaZer root")
        root = Path(root).resolve()
        profile.check_checkout(root, require_native=True)
    cc = cc or (shutil.which("cc") if portable else "gcc")
    if cc is None:
        raise RuntimeError("C compiler unavailable; checks were not executed")
    source = Path(__file__).with_name("backend_checks_probe.c").read_text()
    with tempfile.TemporaryDirectory(prefix="pace-backend-checks-") as temporary:
        folder = Path(temporary)
        (folder / "pace_backend_helpers.h").write_text(helper_sources(None if portable else root))
        executable = folder / "probe"
        command = [cc, "-std=c99", "-O2", "-Wall", "-Wextra",
                   "-Werror=implicit-function-declaration", "-I", str(folder)]
        if portable:
            command += ["-DPACE_PORTABLE_ADAPTER"]
        else:
            command += ["-I", str(root)]
        command += ["-x", "c", "-"]
        if not portable:
            command += ["-L", str(root), "-Wl,-rpath," + str(root), "-llazer",
                        "-lgmp", "-lmpfr", "-lm"]
        command += ["-o", str(executable)]
        compiled = checked_process(command, input=source, timeout=timeout)
        run = checked_process([str(executable)], timeout=timeout)
        measured = json.loads(run.stdout)
        validate_report(measured, portable=portable)
        invalid = []
        for flag in ("--overflow-domain", "--odd-lambda", "--invalid-repetition"):
            # No shell: a signal/nonzero from these deliberate bad-parameter
            # invocations is expected, never counted as native proof rejection.
            result = subprocess.run([str(executable), flag], cwd=folder,
                                    capture_output=True, text=True, timeout=timeout)
            if result.returncode != -signal.SIGABRT:
                raise RuntimeError(f"Batching guard did not abort as expected: {flag}")
            invalid.append(flag)
    return {"source_patch": profile.SOURCE_PATCH_ID,
            "mode": "portable_integer_adapter" if portable else "native_lazer",
            "checks_passed": True, "checks": measured,
            "invalid_parameter_guards": invalid,
            "compiler_warnings": compiled.stderr,
            "proof_security_claim": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lazer-root", type=Path, default=profile.DEFAULT_ROOT)
    parser.add_argument("--portable", action="store_true")
    parser.add_argument("--cc")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.timeout < 1 or args.output.exists():
        parser.error("positive timeout and fresh output file required")
    try:
        report = probe(args.lazer_root, cc=args.cc, timeout=args.timeout, portable=args.portable)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"BACKEND CHECK FAILED: {error}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Backend checks passed ({report['mode']}): {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
