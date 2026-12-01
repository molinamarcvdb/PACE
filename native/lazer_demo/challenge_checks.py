"""Exact published challenge-filter checks; never a knowledge-security test.

Portable mode executes the patched GMP predicate and a labelled sampler adapter.
Native mode also uses LaZer's real candidate sampler and independently checks its
outputs. Neither mode claims to run the security reduction's witness extractor.
"""

import argparse
import hashlib
import json
from pathlib import Path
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


def helper_sources(root=None):
    if root is None:
        patch = profile.PATCH_FILES[3].read_text()
        source = "\n".join(line[1:] for line in patch.splitlines()
                           if line.startswith("+") and not line.startswith("+++"))
    else:
        source = (Path(root) / "src/abdlop.c").read_text()
    result = []
    for tag in ("PACE_CHALLENGE_NORM", "PACE_CHALLENGE_SAMPLE"):
        start = source.index("/* " + tag + "_BEGIN")
        stop = source.index("/* " + tag + "_END */", start)
        result.append(source[start:stop])
    return "\n".join(result)


def reference_accepts(coefficients, eta):
    """Independent integer oracle: 64 successive products, not six squares."""
    if (type(eta) is not int or eta < 0 or eta >= 2**64
            or not isinstance(coefficients, (tuple, list))):
        raise ValueError("integer coefficients and uint64 eta required")
    d = len(coefficients)
    if (d < 2 or d > 256 or d & (d - 1)
            or any(type(c) is not int or not -(2**63) <= c < 2**63
                   for c in coefficients)):
        raise ValueError("power-of-two degree 2..256 and int64 coefficients required")
    if coefficients[d // 2] or any(coefficients[d - i] != -coefficients[i]
                                  for i in range(1, d // 2)):
        return False
    nonzero = [(i, c) for i, c in enumerate(coefficients) if c]
    power = [1] + [0] * (d - 1)
    for _ in range(64):
        product = [0] * d
        for i, a in enumerate(power):
            if not a:
                continue
            for j, b in nonzero:
                index = i + j
                product[index % d] += a * b * (-1 if index >= d else 1)
        power = product
    return sum(abs(c) for c in power) <= eta**64


def norm_cases():
    cases = []
    for d, omega, eta in ((64, 8, 140), (128, 2, 59)):
        for value in (0, 1, -1, eta, -eta, eta + 1, -eta - 1):
            cases.append(((value,) + (0,) * (d - 1), eta))
        dense = (omega,) * (d // 2) + (0,) + (-omega,) * (d // 2 - 1)
        cases.append((dense, eta))
        nonsymmetric = (0, 1) + (0,) * (d - 2)
        cases.append((nonsymmetric, eta))
        for index in range(6):
            raw = hashlib.shake_256(f"independent-filter-case:{d}:{index}".encode()).digest(d // 2)
            half = tuple(value % (2 * omega + 1) - omega for value in raw)
            cases.append((half + (0,) + tuple(-c for c in half[:0:-1]), eta))
        # This passes the published k=32 predicate but fails the stricter k=1
        # predicate: (1+2Y-2Y^3)^2 has l1 norm 17 > 4^2, with Y^4=-1.
        cancellation = [0] * d
        cancellation[0], cancellation[d // 4], cancellation[3 * d // 4] = 1, 2, -2
        cases.append((tuple(cancellation), 4))
    # Overflow and inclusive comparisons beyond 64-bit intermediate arithmetic.
    cases.extend([((2**63 - 1, 0), 2**63 - 1),
                  ((-(2**63), 0), 2**63), ((1, 0), 0), ((0, 0), 0)])
    return cases


def probe(root=None, *, cc=None, timeout=120, portable=False):
    if not portable:
        if root is None:
            raise ValueError("native mode requires the pinned LaZer root")
        root = Path(root).resolve()
        profile.check_checkout(root, require_native=True)
    cc = cc or shutil.which("cc")
    if cc is None:
        raise RuntimeError("C compiler unavailable; challenge checks not executed")
    cases = norm_cases()
    expected = [reference_accepts(c, eta) for c, eta in cases]
    payload = str(len(cases)) + "\n" + "\n".join(
        " ".join(map(str, (len(c), eta, *c))) for c, eta in cases) + "\n"
    source = Path(__file__).with_name("challenge_checks_probe.c").read_text()
    with tempfile.TemporaryDirectory(prefix="pace-challenge-checks-") as temporary:
        folder = Path(temporary)
        (folder / "pace_challenge_helpers.h").write_text(helper_sources(None if portable else root))
        executable = folder / "probe"
        command = [cc, "-std=c99", "-O2", "-Wall", "-Wextra",
                   "-Werror=implicit-function-declaration", "-I", str(folder)]
        if portable:
            command += ["-DPACE_PORTABLE_ADAPTER"]
            # Homebrew's compiler does not search its separate GMP prefix.
            prefix = Path("/opt/homebrew")
            if sys.platform == "darwin" and (prefix / "include/gmp.h").is_file():
                command += ["-I", str(prefix / "include"), "-L", str(prefix / "lib")]
        else:
            command += ["-I", str(root)]
        command += ["-x", "c", "-"]
        if not portable:
            command += ["-L", str(root), "-Wl,-rpath," + str(root), "-llazer", "-lmpfr"]
        command += ["-lgmp", "-lm", "-o", str(executable)]
        compiled = checked_process(command, input=source, timeout=timeout)
        run = checked_process([str(executable)], input=payload, timeout=timeout)
        measured = json.loads(run.stdout)
        if (measured.get("decisions") != expected
                or not measured.get("retries_checked")
                or measured.get("native_sampler_checked") is not (not portable)):
            raise RuntimeError("Challenge check differs from the independent expected outcomes")
        for sample in measured.get("native_samples", []):
            if (not reference_accepts(sample["coefficients"], sample["eta"])
                    or max(map(abs, sample["coefficients"])) > sample["omega"]
                    or not sample["reproducible"]):
                raise RuntimeError("Native challenge violates its independent filter checks")
        if not portable and len(measured.get("native_samples", [])) != 16:
            raise RuntimeError("Native candidate-sampler evidence is incomplete")
    return {"source_patch": profile.SOURCE_PATCH_ID,
            "mode": "portable_challenge_adapter" if portable else "native_lazer",
            "checks_passed": True, "proof_security_claim": False,
            "checks": {"norm_cases": len(cases), "rejected_dense_challenges": True,
                       "boundary_included": True, "retries_checked": True,
                       "native_sampler_checked": not portable},
            "measurements": measured, "compiler_warnings": compiled.stderr}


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
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"CHALLENGE CHECK FAILED: {error}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Challenge checks passed ({report['mode']}): {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
