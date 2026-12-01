"""Fixed upstream example profile; these are not PACE production parameters."""

import hashlib
import json
import subprocess
from pathlib import Path

UPSTREAM_URL = "https://github.com/lazer-crypto/lazer.git"
UPSTREAM_REVISION = "10eafeca4cd53ff4fc54193dce904dbd0026fefd"
PROFILE_ID = "pace-lazer-linear-demo-extraction-v5"
SOURCE_PATCH_ID = "pace-lazer-64bit-statement-hash-v4"
# Only complete, reviewed stages of this series may be upgraded. A mixture of
# files from different stages is not an approved checkout or native build.
# Stage 5 computes statement-hash buffer and coder lengths in 64 bits; it
# leaves every statement below 2^32 encoded bits unchanged.
SOURCE_STAGES = (
    {
        "src/abdlop.c": "983047effd19b3acd7211f88f5b59d6a3c803d631aaa60c9df957bdfef0671c9",
        "src/lnp-quad.c": "d72855a2785d1674699b845238c989725737997f7e917da50397eec3e3d15f06",
        "src/lin-proofs.c": "db8aceefdf69c00641a8d64e233c6225ad89d5a0f09b9c11a51d30e59ca3bc1f",
        "src/coder.c": "3302d9b6ba94ab025a8ece6a66fe651e513ba4894365eb075948c5e6c5c608e5",
        "src/lazer-in2.h": "b7d917182342b9363eac94dae9e2a9b4e92d5f5cb06f88448a11f8fae1296f94",
        "src/lnp.c": "bfcf10f0be138b0d33514c297a712fab99e3a7405be9f6b44e3b49b7119d1ffc",
        "python/lazer_cffi_build.py": "5af0c4415ce2a9461517ba57d2369f8fdd560545f44bc4bcfaf03fc1b8111bd8",
    },
    {
        "src/abdlop.c": "983047effd19b3acd7211f88f5b59d6a3c803d631aaa60c9df957bdfef0671c9",
        "src/lnp-quad.c": "ae979100e6260a00d854a10bb4c50999bc91df9a2ef923f03d5a7b02f3042fc7",
        "src/lin-proofs.c": "db8aceefdf69c00641a8d64e233c6225ad89d5a0f09b9c11a51d30e59ca3bc1f",
        "src/coder.c": "3302d9b6ba94ab025a8ece6a66fe651e513ba4894365eb075948c5e6c5c608e5",
        "src/lazer-in2.h": "b7d917182342b9363eac94dae9e2a9b4e92d5f5cb06f88448a11f8fae1296f94",
        "src/lnp.c": "bfcf10f0be138b0d33514c297a712fab99e3a7405be9f6b44e3b49b7119d1ffc",
        "python/lazer_cffi_build.py": "5af0c4415ce2a9461517ba57d2369f8fdd560545f44bc4bcfaf03fc1b8111bd8",
    },
    {
        "src/abdlop.c": "983047effd19b3acd7211f88f5b59d6a3c803d631aaa60c9df957bdfef0671c9",
        "src/lnp-quad.c": "ae979100e6260a00d854a10bb4c50999bc91df9a2ef923f03d5a7b02f3042fc7",
        "src/lin-proofs.c": "c08b59fac50d71ebfa1fbc7b1aadb1cebf44210a6e823c95701044f8bfacd906",
        "src/coder.c": "3302d9b6ba94ab025a8ece6a66fe651e513ba4894365eb075948c5e6c5c608e5",
        "src/lazer-in2.h": "b7d917182342b9363eac94dae9e2a9b4e92d5f5cb06f88448a11f8fae1296f94",
        "src/lnp.c": "bfcf10f0be138b0d33514c297a712fab99e3a7405be9f6b44e3b49b7119d1ffc",
        "python/lazer_cffi_build.py": "5af0c4415ce2a9461517ba57d2369f8fdd560545f44bc4bcfaf03fc1b8111bd8",
    },
    {
        "src/abdlop.c": "983047effd19b3acd7211f88f5b59d6a3c803d631aaa60c9df957bdfef0671c9",
        "src/lnp-quad.c": "faceec7d7774f8a4150d12ef071b61a4bbd8e3a57deee51374cc9b0d570f9c63",
        "src/lin-proofs.c": "47bbe488afa76735516bf2494a373889fcf2e3b2e14c6c2dd31b23f9b07a5420",
        "src/coder.c": "3302d9b6ba94ab025a8ece6a66fe651e513ba4894365eb075948c5e6c5c608e5",
        "src/lazer-in2.h": "b7d917182342b9363eac94dae9e2a9b4e92d5f5cb06f88448a11f8fae1296f94",
        "src/lnp.c": "bfcf10f0be138b0d33514c297a712fab99e3a7405be9f6b44e3b49b7119d1ffc",
        "python/lazer_cffi_build.py": "5af0c4415ce2a9461517ba57d2369f8fdd560545f44bc4bcfaf03fc1b8111bd8",
    },
    {
        "src/abdlop.c": "a35730e4c72c3c8e9ac2be9eda88d3964365bebee7cff47c08b36f8fa587c202",
        "src/lnp-quad.c": "4d8e19c5935b522b0dcde9d712808fb5dc83911322f6bfde982276bd2b1afd0c",
        "src/lin-proofs.c": "47bbe488afa76735516bf2494a373889fcf2e3b2e14c6c2dd31b23f9b07a5420",
        "src/coder.c": "3302d9b6ba94ab025a8ece6a66fe651e513ba4894365eb075948c5e6c5c608e5",
        "src/lazer-in2.h": "b7d917182342b9363eac94dae9e2a9b4e92d5f5cb06f88448a11f8fae1296f94",
        "src/lnp.c": "bfcf10f0be138b0d33514c297a712fab99e3a7405be9f6b44e3b49b7119d1ffc",
        "python/lazer_cffi_build.py": "5af0c4415ce2a9461517ba57d2369f8fdd560545f44bc4bcfaf03fc1b8111bd8",
    },
    {
        "src/abdlop.c": "a35730e4c72c3c8e9ac2be9eda88d3964365bebee7cff47c08b36f8fa587c202",
        "src/lnp-quad.c": "4d8e19c5935b522b0dcde9d712808fb5dc83911322f6bfde982276bd2b1afd0c",
        "src/lin-proofs.c": "ac2625a27e2332352745a6f9daa7fe8279b73da688cacc8772d248399f771b10",
        "src/coder.c": "435062a219d9424b7b1357bcfde6ea74dc02aaee27747c29feff55edf4845802",
        "src/lazer-in2.h": "95789b6cea45cb2811b24303bb7aee2da8daeb3eef526effb45805a5d60a287b",
        "src/lnp.c": "b864c915859fb9267a72797a47246e55a9b5c38d6235626610a31f2894891621",
        "python/lazer_cffi_build.py": "48a0815138683aacc52cfe7d930c62eb339c69b9de66df336a778f6ff1ada4f4",
    },
)
SOURCE_HASHES = {name: (SOURCE_STAGES[0][name], SOURCE_STAGES[-1][name])
                 for name in SOURCE_STAGES[0]}
PATCH_FILES = tuple(Path(__file__).resolve().parent / "patches" / name for name in (
    "0001-rej2-use-second-mask-variance.patch",
    "0002-tbox-bind-fiat-shamir-stages.patch",
    "0003-tbox-independent-batches-and-complete-response-bound.patch",
    "0004-lnp-published-challenge-filter.patch",
    "0005-64bit-statement-hash-lengths.patch",
))
BUILD_MANIFEST = ".pace-native-build.json"
PARAMETER_HASHES = {
    "python/demo/demo_params.h": (
        "7949a241fb1f548dacdae51f72edc1d2b83cd90d184654b424db116d754369cf"
    ),
    "python/demo/demo_params.py": (
        "7ccfa89cf87d2cf8f726653b9f91cf966837b20ddab1d3e17dd73a0d65a91140"
    ),
}
RING_DEGREE = 256
RING_MODULUS = 2**32 - 4607
MATRIX_ROWS = 4
WITNESS_POLYNOMIALS = 8
WITNESS_NORM_SQUARED = 2048
MAX_PROOF_BYTES = 256 * 1024
MAX_WORKER_INPUT_BYTES = 1024 * 1024
# The upstream decoder does not take an input-buffer length. This guard only
# supports an isolated laboratory experiment, not a network-facing parser.
DECODER_GUARD_BYTES = 1024 * 1024
DEFAULT_ROOT = Path(__file__).resolve().parent / ".build" / "upstream"


def check_checkout(
    root: Path, *, allow_unpatched: bool = False, require_native: bool = False
) -> None:
    """Permit only the pinned tree and our exact, hash-checked corrections.

    Pristine or partially patched sources are allowed only during build preparation. Native workers
    also require the build record, so changing source alone cannot bless an old
    shared library. This is a reproducibility guard, not a binary attestation.
    """
    root = root.resolve()
    if not (root / ".git").is_dir():
        raise RuntimeError(f"Not a dedicated LaZer Git checkout: {root}")
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip() != UPSTREAM_REVISION:
        raise RuntimeError(f"LaZer must be pinned to {UPSTREAM_REVISION}")
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", "HEAD", "--"],
        check=True,
        capture_output=True,
        text=True,
    )
    changed = set(result.stdout.splitlines())
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in SOURCE_HASHES}
    expected_changes = {name for name, digest in hashes.items()
                        if digest != SOURCE_HASHES[name][0]}
    if changed != expected_changes or hashes not in SOURCE_STAGES:
        raise RuntimeError("Unexpected LaZer source changes; refusing this profile")
    fully_patched = all(hashes[name] == pair[1] for name, pair in SOURCE_HASHES.items())
    if not fully_patched and (not allow_unpatched or require_native):
        raise RuntimeError("LaZer needs the local backend patches; rerun build.py")
    for relative, expected in PARAMETER_HASHES.items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Unexpected LaZer parameter file: {relative}")
    if require_native:
        check_native_build(root)


def apply_local_patch(root: Path) -> None:
    """Apply the reviewed series once, preserving/refusing unrelated changes."""
    check_checkout(root, allow_unpatched=True)
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in SOURCE_HASHES}
    stage = SOURCE_STAGES.index(hashes)
    for patch_file in PATCH_FILES[stage:]:
        command = ["git", "-C", str(root.resolve()), "apply"]
        subprocess.run(command + ["--check", str(patch_file)], check=True)
        subprocess.run(command + [str(patch_file)], check=True)
    check_checkout(root)


def record_native_build(root: Path) -> None:
    """Record the corrected source and freshly linked shared library."""
    check_checkout(root)
    manifest = {
        "upstream_revision": UPSTREAM_REVISION,
        "source_patch": SOURCE_PATCH_ID,
        "source_sha256": {name: pair[1] for name, pair in SOURCE_HASHES.items()},
        "library_sha256": hashlib.sha256((root / "liblazer.so").read_bytes()).hexdigest(),
    }
    (root / BUILD_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")


def check_native_build(root: Path) -> None:
    """Reject missing build provenance or a stale/replaced shared library."""
    try:
        actual = json.loads((root / BUILD_MANIFEST).read_text())
        expected = {
            "upstream_revision": UPSTREAM_REVISION,
            "source_patch": SOURCE_PATCH_ID,
            "source_sha256": {name: pair[1] for name, pair in SOURCE_HASHES.items()},
            "library_sha256": hashlib.sha256(
                (root / "liblazer.so").read_bytes()
            ).hexdigest(),
        }
    except (OSError, ValueError) as error:
        raise RuntimeError("Patched native build record missing; rerun build.py") from error
    if actual != expected:
        raise RuntimeError("Native library differs from corrected build; rerun build.py")
