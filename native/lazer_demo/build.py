"""Build the pinned LaZer linear-proof example in an isolated local directory.

No sudo, system package installation, Rust build, or project dependency changes.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import venv
from pathlib import Path

if __package__:
    from . import lazer_profile as profile
else:
    import lazer_profile as profile


class BuildError(RuntimeError):
    """A required tool, build step, or pinned source is unavailable."""


def version_tuple(value: str) -> tuple[int, ...]:
    match = re.search(r"\d+\.\d+(?:\.\d+)?", value)
    if match is None:
        raise BuildError(f"Cannot read a tool version from {value!r}")
    return tuple(int(part) for part in match.group().split("."))


def command_output(command: list[str]) -> str:
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=20
    )
    if result.returncode:
        raise BuildError(result.stderr.strip() or f"Command failed: {command!r}")
    return result.stdout.strip()


def find_compiler(explicit: str | None, candidates: tuple[str, ...]) -> str:
    if explicit:
        resolved = shutil.which(explicit)
        if not resolved:
            raise BuildError(f"Compiler not found: {explicit}")
        return resolved
    for name in candidates:
        resolved = shutil.which(name)
        if resolved:
            try:
                if version_tuple(command_output([resolved, "-dumpfullversion"])) >= (
                    13,
                    2,
                ):
                    return resolved
            except (BuildError, subprocess.TimeoutExpired):
                continue
    raise BuildError("GNU compiler >=13.2 not found; load a site compiler module")


def preflight(cc: str | None = None, cxx: str | None = None) -> dict:
    """Read-only platform/tool checks; collect every missing prerequisite."""
    errors = []
    report = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "upstream_revision": profile.UPSTREAM_REVISION,
        "source_patch": profile.SOURCE_PATCH_ID,
    }
    supported = report["system"] == "Linux" and report["machine"] in {"x86_64", "amd64"}
    if not supported:
        errors.append("This build targets Linux x86-64, not macOS/ARM")
    # This standalone entry point can be launched outside the project runtime.
    if sys.version_info < (3, 11):  # noqa: UP036
        errors.append("Use Python >=3.11")
    if supported:
        kernel = version_tuple(platform.release())
        if kernel < (4, 18):
            errors.append("Linux kernel >=4.18 is required")
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
            flags = set(cpuinfo.split())
            report["required_cpu_features"] = {
                feature: feature in flags for feature in ("avx512f", "aes")
            }
            if not all(report["required_cpu_features"].values()):
                errors.append("The CPU must expose AVX512F and AES instructions")
        except OSError as error:
            errors.append(f"Cannot check CPU features: {error}")
    for tool in ("git", "make", "cmake", "unzip"):
        report[tool] = shutil.which(tool)
        if report[tool] is None:
            errors.append(f"Missing executable: {tool}")
    for tool, minimum in (("make", (4, 2)), ("cmake", (3, 26))):
        if report[tool]:
            try:
                value = command_output([report[tool], "--version"])
                report[f"{tool}_version"] = value.splitlines()[0]
                if version_tuple(value) < minimum:
                    errors.append(f"{tool} >={'.'.join(map(str, minimum))} required")
            except (BuildError, subprocess.TimeoutExpired) as error:
                errors.append(str(error))
    for name, explicit, candidates in (
        ("cc", cc or os.environ.get("CC"), ("gcc-14", "gcc-13", "gcc")),
        ("cxx", cxx or os.environ.get("CXX"), ("g++-14", "g++-13", "g++")),
    ):
        try:
            report[name] = find_compiler(explicit, candidates)
            value = command_output([report[name], "-dumpfullversion"])
            report[f"{name}_version"] = value
            if version_tuple(value) < (13, 2):
                errors.append(f"{name} must be GNU >=13.2")
            vendor = command_output([report[name], "--version"])
            if "clang" in vendor.lower():
                errors.append(f"{name} must be GNU, not clang")
        except (BuildError, subprocess.TimeoutExpired) as error:
            errors.append(str(error))
    include_dir = Path(sysconfig.get_path("include"))
    if not (include_dir / "Python.h").is_file():
        errors.append(f"Python development header missing: {include_dir / 'Python.h'}")
    if supported and report.get("cc"):
        try:
            result = subprocess.run(
                [
                    report["cc"],
                    "-x",
                    "c",
                    "-shared",
                    "-fPIC",
                    "-",
                    "-lmpfr",
                    "-lgmp",
                    "-o",
                    os.devnull,
                ],
                input="#include <gmp.h>\n#include <mpfr.h>\nint main(void){return 0;}\n",
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            if result.returncode:
                errors.append(
                    "GMP/MPFR development headers or libraries missing: "
                    + result.stderr.strip()
                )
        except subprocess.TimeoutExpired:
            errors.append("GMP/MPFR compiler check timed out")
    report["errors"] = errors
    report["ready"] = not errors
    return report


def run(command: list[str], cwd: Path, environment: dict) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=environment, check=True)


def prepare_checkout(root: Path, environment: dict) -> None:
    if root.exists():
        profile.check_checkout(root, allow_unpatched=True)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    # Publish the checkout only after a successful fetch/validation. A network
    # failure therefore leaves no partial destination that prevents a retry.
    with tempfile.TemporaryDirectory(
        prefix="upstream-stage-", dir=root.parent
    ) as staging:
        staged_root = Path(staging) / "upstream"
        run(["git", "init", str(staged_root)], Path(staging), environment)
        run(
            ["git", "remote", "add", "origin", profile.UPSTREAM_URL],
            staged_root,
            environment,
        )
        run(
            ["git", "fetch", "--depth=1", "origin", profile.UPSTREAM_REVISION],
            staged_root,
            environment,
        )
        run(
            ["git", "checkout", "--detach", profile.UPSTREAM_REVISION],
            staged_root,
            environment,
        )
        profile.check_checkout(staged_root, allow_unpatched=True)
        staged_root.rename(root)


def prepare_runtime(runtime: Path, environment: dict) -> Path:
    """Create a linked interpreter and refuse to reuse a broken environment."""
    python = runtime / "bin" / "python"
    recovery = (
        f"The runtime is preserved at {runtime}. Move it to a backup path "
        "and rerun the build to create a fresh environment."
    )
    if not runtime.exists() and not runtime.is_symlink():
        try:
            # uv-managed Python locates libpython relative to its executable.
            # A copied executable looks inside the new venv for that library;
            # a symlink keeps lookup relative to the original installation.
            venv.EnvBuilder(with_pip=True, symlinks=True).create(runtime)
        except subprocess.CalledProcessError as error:
            detail = error.stderr or error.stdout or str(error)
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            raise BuildError(
                f"Python environment creation failed: {detail.strip()}\n{recovery}"
            ) from error
    try:
        result = subprocess.run(
            [str(python), "-m", "pip", "--version"],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BuildError(f"Cannot start runtime Python: {error}\n{recovery}") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise BuildError(
            f"Runtime Python/pip exited with {result.returncode}: {detail}\n{recovery}"
        )
    return python


def link_linear_library(root: Path, cxx: str, environment: dict) -> None:
    """Resolve the shared library's dependencies without patching upstream."""
    # The pinned Makefile's liblazer.so recipe omits LIBS. Linking HEXL only
    # into the CFFI extension can leave liblazer's references unresolved when
    # Python loads it. Link the existing PIC objects and archive directly.
    objects = [root / "src" / name for name in ("lazer_shared.o", "hexl_shared.o")]
    objects.extend(
        root / "third_party" / "Falcon-impl-20211101" / f"{name}_shared.o"
        for name in (
            "codec",
            "common",
            "falcon",
            "fft",
            "fpr",
            "keygen",
            "rng",
            "shake",
            "sign",
            "vrfy",
        )
    )
    missing = [str(path) for path in objects if not path.is_file()]
    if missing:
        raise BuildError(
            "Cannot link liblazer.so; missing objects: " + ", ".join(missing)
        )
    hexl = root / "third_party" / "hexl-development" / "build" / "hexl"
    archive = next(
        (
            path
            for path in (hexl / "lib64/libhexl.a", hexl / "lib/libhexl.a")
            if path.is_file()
        ),
        None,
    )
    if archive is None:
        raise BuildError(
            f"Cannot link liblazer.so; missing static HEXL archive under {hexl}"
        )
    run(
        [
            cxx,
            "-shared",
            "-Wl,-z,defs",
            "-o",
            str(root / "liblazer.so"),
            *(str(path) for path in objects),
            str(archive),
            "-lmpfr",
            "-lgmp",
            "-lm",
        ],
        root,
        environment,
    )


def build(report: dict, jobs: int, repetitions: int, timeout: int) -> None:
    if not report["ready"]:
        raise BuildError("Resolve the preflight errors before building")
    here = Path(__file__).resolve().parent
    root = profile.DEFAULT_ROOT
    runtime = here / ".build" / "runtime"
    environment = os.environ.copy()
    environment.update({"CC": report["cc"], "CXX": report["cxx"]})
    prepare_checkout(root, environment)
    profile.apply_local_patch(root)
    python = prepare_runtime(runtime, environment)
    run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            str(here / "requirements.txt"),
        ],
        here,
        environment,
    )
    # Only the linear ZK engine: no LaBRADOR succinct-proof libraries are built.
    run(
        [
            "make",
            f"-j{jobs}",
            "-W",
            "src/lazer.c",
            "lib-shared",
            f"CC={report['cc']}",
            f"CXX={report['cxx']}",
        ],
        root,
        environment,
    )
    link_linear_library(root, report["cxx"], environment)
    # Invoke the existing CFFI builders directly. The pinned parameter header
    # is already supplied by upstream; running its Makefile can trigger Sage.
    run([str(python), "lazer_cffi_build.py", ".."], root / "python", environment)
    run(
        [str(python), "../params_cffi_build.py", "demo_params.h", "../.."],
        root / "python" / "demo",
        environment,
    )
    profile.record_native_build(root)
    profile.check_checkout(root, require_native=True)
    # Successful compilation alone does not guarantee that ELF dependencies
    # load. A fresh process reports the full linker/import error before trials.
    run(
        [
            str(python),
            "-c",
            (
                "import sys; sys.path[:0] = sys.argv[1:]; "
                "import lazer; import _demo_params_cffi"
            ),
            str(root / "python"),
            str(root / "python" / "demo"),
        ],
        here,
        environment,
    )
    print("Native bindings loaded; running genuine proof checks.", flush=True)
    run(
        [
            str(python),
            str(here / "demo.py"),
            "--lazer-root",
            str(root),
            "--repetitions",
            str(repetitions),
            "--timeout",
            str(timeout),
        ],
        here,
        environment,
    )
    print("BUILD AND PROOF CHECKS PASSED", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Read-only prerequisite check"
    )
    parser.add_argument("--cc", help="GNU C compiler executable")
    parser.add_argument("--cxx", help="GNU C++ compiler executable")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--timeout", type=int, default=120, help="Seconds per native worker"
    )
    args = parser.parse_args(argv)
    if min(args.jobs, args.repetitions, args.timeout) < 1:
        parser.error("jobs, repetitions, and timeout must be positive")
    report = preflight(args.cc, args.cxx)
    print(json.dumps(report, indent=2), flush=True)
    if not report["ready"]:
        return 2
    if args.check:
        return 0
    try:
        build(report, args.jobs, args.repetitions, args.timeout)
    except (BuildError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f"BUILD FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
