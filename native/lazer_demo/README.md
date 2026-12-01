# Standalone LaZer C/Python proof experiment

This is the first executable proof-engine step, **not an OPA input-validity
verifier**. It uses LaZer's existing C implementation through its supplied
Python/CFFI interface. There is no Rust dependency and no change to PACE's
committee, upload format, or admission rules.

The prepared code must be compiled and exercised on Linux. Native proof
generation and verification have **not been run on the development Mac**.

The user-provided server log on 3 October 2026 records a successful run:
3 valid acceptances, 21 tampered rejections, and no worker failures. Median
native proving/verification times were 45.18/26.14 ms, with proofs of
22,939--22,943 bytes. These measurements concern the unchanged generic
linear example below, not OPA accepted-input validity.

The next, separately parameterized [OPALWR arithmetic experiment](../../docs/opalwr_input_relation.md)
is now prepared. It checks the exact floor/codec/Shamir equations with binary
range constraints, and records the missing SHAKE and recipient-commitment
constraints explicitly. The subsequent supplied server log records
3 genuine arithmetic acceptances, 24 rejections, no worker failures,
678.07/443.25 ms median prove/verify, and 91,078--91,124-byte proofs.
These are tiny teaching parameters, not full input validity or deployment costs.

The separate [share-binding experiment](../../docs/opalwr_share_binding.md)
now adds commitments over the same private Shamir share bits and encrypted
recipient openings. Sage generation and all 3 native proof/recipient trials
passed on server: 30 changed-statement/encoding rejections, 9 valid
recipient openings, 9 bad signed-delivery rejections, 3 replay rejections
and no worker failures. Median native prove/verify was 2.535/1.830 s, with
235,710--235,807-byte proofs. The guide links the raw result and explicitly
nonsecure teaching profile. Both older profiles and committee admission
remain unchanged.

The [exact finite hash-lookup experiment](../../docs/opalwr_hash_lookup.md)
now additionally proves that both second-mask coordinates are the exact
SHAKE/rejection outputs of the same shared seed, over all 257 teaching
seeds. Its separate 75-row/1,814-column profile passed 3 genuine trials on
server, including 6 native omitted-hash-row rejections. Median native
prove/verify was 3.497/2.929 s, with 336,428--336,576-byte valid proofs.
This completes that functional relation for the tiny profile, not a
security-sized hash circuit. Earlier profiles and live admission are unchanged.

The separate [verifiable-noise experiment](../../docs/verifiable_noise_experiment.md)
links committed private coins and a public challenge to a certified finite
Gaussian sampling interval and the same protected noise value. Its new
110-row/2,184-column profile passed three genuine trials on server,
including six native rejections of forged proofs omitting an interval row.
Median native prove/verify was 5.279/4.311 s, with 401,485–401,535-byte proofs.
The worker provisions a 64 MiB stack for this larger profile. This is a
one-coordinate functional experiment with explicit sampling error, not
live release admission, a distributed beacon or a 128-bit security claim.
The exact sampler, older profiles and training results remain unchanged.

## Independent proof setup and submission binding

### Published challenge norm filter (25 October 2026)

The pinned series now includes `0004-lnp-published-challenge-filter.patch`.
It restores the exact `k=32` predicate from LNP Section 2.5:
`||sigma_-1(c^32)c^32||_1 <= eta^64`. The candidate sampler already supplies
`sigma_-1(c)=c`, so the implementation checks `||c^64||_1 <= eta^64` using
six exact negacyclic squares with GMP integers. Equality passes. No intermediate
power is reduced modulo q or rejected using an approximate bound.

The same helper serves both prover/verifier calls in the standalone opening
and quadratic paths. The retry encoding is the byte string
`PACE-LaZer-challenge-filter-v1`, followed by the existing 32-byte challenge seed,
three unsigned 64-bit little-endian fields (degree, omega, eta), and the unsigned
32-bit little-endian attempt. SHAKE128 derives each 32-byte candidate seed; the
existing uniform automorphism-stable sampler uses domain zero with that seed.
Attempts start at zero and cannot wrap. This is our byte-level instantiation of
the published rejection procedure, not a claim that LNP specifies these bytes.

The source guard upgrades all four earlier complete stages to
`pace-lazer-published-challenge-filter-v3` and binds all three modified source
files plus the rebuilt library. Old proofs/results are not relabelled. The
runner generates fresh `*-context-v3-backend-v3` profiles and retains older ones.
Submission binding, setup policy and the proof-field layout remain unchanged.

Run **on the Mac** to transfer, rebuild, check and retrieve:

```bash
bash <repo>/scripts/runners/run_lazer_challenge_server.sh --repetitions 3
```

The new `challenge_checks.py` probe checks the actual GMP helper against an
independent repeated-multiplication oracle, inclusive and oversized boundaries,
symmetry, large intermediates, forced-retry control flow, and native degree-64/128
candidate outputs. The portable mode uses an explicitly labelled sampler adapter,
not LaZer proofs. Native arithmetic/share/hash acceptance, tampering and metadata
checks still run. None of these tests executes a witness extractor or certifies
the full parameter security or public-expansion proof model.

### Independent batching and complete response bound (24 October 2026)

The pinned series includes
`0003-tbox-independent-batches-and-complete-response-bound.patch`:

- Coefficient checks use separate randomness domains for every repetition and
  exact-L2 equation group. Prover and verifier use the same domain allocation.
- The quadratic verifier checks both the transmitted `z21` block and the
  reconstructed residual against one norm allowance. It subtracts nonnegative
  squares from the remaining allowance, avoiding an aggregate-sum overflow.

The helper expects the centered coefficient representatives already supplied
by its production caller. It may convert CRT caches; it is not a byte-preserving
serialization routine. This patch does not change the standalone `abdlop_verify`
API or the hint-range convention. Its scope is the full binary toolbox's
`lnp_quad_verify` path. Algebraic parameter dimensions and submission metadata
are unchanged. Domain changes require new proofs and a freshly linked library.

The source guard upgrades exactly pristine, width-only or earlier FS-patched
checkouts, refuses unrelated/partially edited sources, and checks new source
and library hashes. That stage's version was `pace-lazer-batching-and-response-bound-v2`;
the latest version and filter are described above.
Earlier native measurements are not measurements of this new patch.

Run on the Mac to transfer, rebuild, exercise genuine proofs and fetch results:

```bash
bash scripts/runners/run_lazer_backend_server.sh --repetitions 3
```

The native regression probe uses the actual patched helper bodies with real
LaZer vectors/arithmetic and sampler. It checks complete-response boundaries,
oversized blocks, an overflow case and independent domain assignments. The
portable mode uses an explicit integer adapter instead of the native library;
its reports cannot satisfy the native-mode checks. Mutation regressions detect
reintroducing either coefficient reuse or the missing response component.
These checks support the implementation correspondence, not a completed
full-execution extraction theorem.

### Local toolbox Fiat--Shamir correction (24 October 2026)

The pinned checkout requires the full local patch series, including
`0002-tbox-bind-fiat-shamir-stages.patch`. In the full linear/binary backend:

1. The coefficient-batching seed hashes the original projection seed and the
   public `z3`, `z4`, and `tg` messages, including optional-message presence.
2. The z3/z4 helpers receive two seeds. Their coefficient matrix uses the new
   post-response seed; reconstruction of the original R/Rprime projections
   still uses the original seed. All branches use this separation.
3. The next seed hashes the intermediate batching vector `h` before sampling
   polynomial-batching coefficients. This `h` is neither a compression hint
   nor a PACE noise share.

Hashing uses tagged shapes, canonical modular representatives and independent
stage domains. It normalizes copies, preserving the proof messages. The witness
relation, independent setup seed and complete submission-metadata binding are
unchanged. There are no new proof fields. Challenge derivation changes, so old
proofs must not be reused with the corrected backend. This is a local patch,
not an upstream release or a demonstrated native forgery.

`build.py` upgrades pristine, width-only or earlier FS-patched checkouts, forces rebuilding,
and records hashes of both corrected source files and the linked library.
Workers refuse old build manifests. Algebraic parameter dimensions need not
change for this transcript correction, but the runner generates fresh profiles
in new `*-context-v3-backend-v3` directories and preserves earlier evidence.

Run on the Mac to transfer, build, check, and fetch:

```bash
bash scripts/runners/run_lazer_fs_server.sh --repetitions 3
```

This covers the core arithmetic, share-binding and finite-hash relations.
The optional DP-noise profiles are not required for this seed/mask check.
The C transcript probe compares the exact patched helper functions with an
independent Python encoder, including changed messages, absent responses,
negative/positive representatives, in-place hash output and nonmutation.
The binary native tests additionally check honest proof acceptance and native
rejection after changing an unrestricted `tg` or `h` coefficient. Existing
metadata and omitted-equation checks also run. Native execution is still
required on Linux/x86-64; source/oracle tests do not establish knowledge
extraction or close the complete multi-release simulation argument by themselves.

For a one-command Mac-to-server transfer, build, proof check and result
retrieval, see [the remote runner guide](../../docs/lazer_context_server.md).

The OPALWR arithmetic/share-bound, finite-hash, and noise runners now use
`context-v3` parameter profiles. Preparing a profile samples one independent
32-byte public `proof_setup_seed` and records it in `profile.json`. Both prover
and verifier load that same seed from locally approved configuration. It is
never derived from a submission digest or accepted from a remote upload.
The backend also accepts `expected_setup_seed=...` to pin the approved seed.
The local manifest is trusted configuration, not a signed setup certificate.

The compiler separately binds the complete public statement digest, including
submission identity, upload ID, instance label and metadata. It encodes all
256 digest bits as four public degree-64 binary polynomials and appends four
identity equations fixing those polynomials. LaZer's existing statement hash
therefore includes this context while its commitment matrices remain unchanged
across submissions. This statement-binding layer requires no private hash
circuit or additional LaZer C changes beyond the backend patch above.
These public columns do not add entropy to or reveal the private witness.

Old generated parameters cannot serve this enlarged relation and are rejected.
Generate new parameters with the relevant runner's `--prepare` command and a
new parameter directory; do not overwrite earlier results or headers. Native
proofs must then be rerun on Linux. This setup/binding correction does not by
itself certify deployment parameters or complete the simulation proof.

Platform-independent regression tests:

```bash
python -m unittest discover -s tests -p test_lazer_statement_binding.py -v
```

For genuine arithmetic proof acceptance and metadata rejection after rebuilding:

```bash
env PACE_LAZER_ROOT="$PWD/native/lazer_demo/.build/upstream" \
  PACE_LAZER_ARITHMETIC_PARAMETERS="$PWD/native/lazer_demo/.build/opa-arithmetic-context-v3" \
  PACE_LAZER_REQUIRE_NATIVE=1 \
  native/lazer_demo/.build/runtime/bin/python \
  -m unittest discover -s tests -p test_lazer_statement_binding.py -v
```

## What is proved

For a public matrix `A` and target `t`, the prover knows a private vector `w`
such that

```text
A*w + t = 0 in R_p
R_p = Z_p[X]/(X^256 + 1), p = 2^32 - 4607
A has 4 rows and 8 columns over R_p
||w||_2^2 <= 2048
```

We reuse the upstream linear example's parameter header unchanged. The
demonstration samples a **fresh private witness** for every trial; its seed
is independent of the public matrix seed. The witness, its seed, and its
coefficients are never included in results. A public context determines the
proof's public-parameter seed. This tests context binding, not authenticated
setup or a complete protocol session.

For each genuine proof, the runner requires:

- acceptance of the original statement and proof;
- rejection after changing the target, matrix, context, or a proof byte;
- rejection of truncated, appended, and empty proof encodings.

The verifier requires the C function to return `1` **and** consume exactly
the supplied proof length. Empty encodings are rejected before verification;
trailing bytes are rejected by the consumed-length check. The output labels
distinguish these checks from the native cryptographic verifier's rejection.
Crashes, missing libraries, or timeouts fail the experiment, rather than
counting as successful rejection. Each native operation runs in a separate
process. Timings cover the C prove/verify calls, not process startup or transport.

## On server

Run from the **inner Python project** directory containing `native/`,
`tests/`, and `pyproject.toml`. Check with `pwd` and `ls native/lazer_demo`.
If these new sources have not been transferred, copy this directory and
`tests/test_lazer_demo.py` through your usual Git/SSH workflow first.

```bash
uv run --no-project python native/lazer_demo/build.py --check
```

The read-only check requires Linux x86-64, kernel >=4.18, AVX512F/AES,
GNU C/C++ >=13.2, GNU Make >=4.2, CMake >=3.26, Git, unzip, Python >=3.11
with its development header, and GMP/MPFR development headers/libraries.
If a compiler module is required, load your site's module before running.
To choose installed compilers explicitly:

```bash
uv run --no-project python native/lazer_demo/build.py --check \
  --cc gcc-13 --cxx g++-13
```

Then build and run three real proof trials:

```bash
uv run --no-project python native/lazer_demo/build.py --jobs 4 --repetitions 3
```

Pass `--cc`/`--cxx` here too if you selected them above. The script creates
an isolated checkout and Python runtime under `native/lazer_demo/.build/`,
installs only the pinned CFFI build dependencies into that runtime, builds
the linear C library and bindings, and runs the proof checks. It never uses
`sudo`, changes the project virtual environment, or installs system packages.
Build downloads require Internet access. Existing unrelated or modified
checkouts are refused rather than reset or overwritten.

The runtime links to the original Python executable. This keeps uv-managed
Python's shared-library lookup working instead of copying the executable to
a directory without `libpython`. The build checks that runtime Python and pip
start successfully before installing dependencies.

If an earlier build stopped at `ensurepip` and runtime Python reports a missing
`libpython3.11.so.1.0`, first transfer the corrected `build.py`. On Linux, move
only the failed runtime aside and retry:

```bash
mv -nT native/lazer_demo/.build/runtime \
  native/lazer_demo/.build/runtime-before-symlink-fix
uv run --no-project python native/lazer_demo/build.py \
  --jobs 4 --repetitions 3 --cc gcc --cxx g++
```

The backup is retained. `mv -nT` refuses to overwrite an existing backup.
The pinned LaZer checkout receives the single reviewed local patch described
below. Other tracked source modifications are refused.

The pinned Makefile's shared-library recipe omits the library dependencies.
After building its objects, our script links the static Intel HEXL archive,
MPFR, GMP, and the C++ runtime into `liblazer.so`, requiring all symbols to
resolve. It then loads both Python bindings in a fresh process before any
proof trial. No upstream source or proof parameter is changed.

If an older build reports an undefined Intel HEXL symbol in `liblazer.so`,
transfer the corrected `build.py` and `demo.py` and run the build command
again. Keep the existing runtime and compiled objects. The script repeats
the link and binding checks, and reports the original loader diagnostic on
failure instead of hiding it behind a generic missing-binaries message.

Sage is **not needed for this unchanged example**: its generated parameter
header is already included upstream. New OPA-specific parameters will need
their own specification, generation, and review.

The final success line appears only after compilation and all actual proof
checks finish:

```text
BUILD AND PROOF CHECKS PASSED
```

To rerun without rebuilding and save a new result file:

```bash
native/lazer_demo/.build/runtime/bin/python native/lazer_demo/demo.py \
  --repetitions 10 --output results/lazer_demo/linear-proof-01.json
```

Use a new output filename for each run. Existing results are not overwritten.
The JSON includes the revision, scope, proof lengths, timings, and individual
check outcomes. It contains no proof witness. Build products and `results/`
are ignored by Git.

## Tests

Platform-independent runner/profile tests, usable on the Mac:

```bash
.venv/bin/python -m unittest discover -s tests -p test_lazer_demo.py -v
```

These unit tests use public encoding fixtures and subprocess-control mocks,
not substitute provers. They do **not** demonstrate cryptographic correctness.
The genuine native test is explicitly skipped without a configured backend.

Require the real native test after the Linux build:

```bash
env PACE_LAZER_ROOT="$PWD/native/lazer_demo/.build/upstream" \
  PACE_LAZER_REQUIRE_NATIVE=1 \
  native/lazer_demo/.build/runtime/bin/python \
  -m unittest discover -s tests -p test_lazer_demo.py -v
```

With `PACE_LAZER_REQUIRE_NATIVE=1`, missing native configuration is an error,
not a successful test run with skipped cryptography.

## Security and implementation scope

- The fixed upstream example is a norm-bounded polynomial-ring relation,
  not PACE's exact floor/rounding, two-mask, Shamir, or encrypted-delivery relation.
- Its `wlinf=1` is parameter-generation information, not a proved infinity
  bound. Its `wrej=0` is retained only for fresh demonstration witnesses.
  Do not reuse these parameters for arbitrary, reused OPA inputs.
- This profile does **not** establish 128-bit end-to-end PACE security.
  The supplied header reports a knowledge error of `2^-127.0` under its
  stated lattice assumptions; parameter generation and composed security
  need separate justification for the actual protocol.
- Upstream's C decoder does not accept a buffer length. The runner provides
  a zero-filled guard and process isolation for the laboratory cases.
  This is **not a reviewed parser for arbitrary hostile network proofs**.
  A length-aware decoder and resource review are required before admission use.
- The complete accepted-input construction still needs commitments binding
  every delivered share, recipient opening checks, the actual masking and
  sharing relation, and extraction/simulation compatible with the second mask.
- There is no claim of honest training, correct Gaussian sampling, or
  privacy-budget enforcement from this proof alone.

The next step after a successful engine demonstration is to encode and review
the required relation. This experiment is deliberately not wired into
`PrivatiserCommittee` or advertised as completing its accepted-input requirement.

## Sources and reproducibility

LaZer is pinned to the authors' original-paper reproduction revision
`10eafeca4cd53ff4fc54193dce904dbd0026fefd`. The supplied parameter header and
specification are SHA-256 checked before building or loading. The build uses
only `lib-shared`, an explicit dependency-resolving link of its existing PIC
objects, and the existing CFFI builders, not the LaBRADOR succinct libraries.
The bundled HEXL source pins its fetched `cpu_features` dependency
to `32b49eb5e7809052a28422cfde2f2745fbb0eb76`.

### Local rejection-width correction

`patches/0001-rej2-use-second-mask-variance.patch` changes only the variance
argument of the second response's mode-2 rejection call in `src/lnp-quad.c`:
`params->stdev1sqr` becomes `params->stdev2sqr`. This matches the variance
associated with that response's sampled mask. Neither the application
witness, the DP noise sampler, nor the generated parameter values change.

The build applies this patch only to the exact pinned source, verifies the
complete resulting file hash, and refuses other tracked changes. It explicitly
rebuilds the C proof engine before relinking. A build record binds the patch
identifier and `liblazer.so` hash. Native workers refuse older libraries without
this record, so updating source alone is insufficient. The record is an
accidental-staleness guard, not a security attestation of arbitrary binaries.

After copying these source changes to the supported Linux machine, run from
the `asyncddp` directory:

```bash
source /opt/rh/gcc-toolset-13/enable
uv run --no-project python native/lazer_demo/build.py \
  --jobs 4 --repetitions 3 --cc gcc --cxx g++
```

Existing generated relation parameters need not be regenerated for this
argument correction. Native proof checks must be rerun with the corrected
library. Historical measurements remain historical; they are not relabelled as
measurements of the patched build. New generic-demo results identify the patch
as `pace-rej2-second-mask-variance-v1`.

The correction addresses a parameter mismatch. A full application-witness
attack was not established, and this change does not by itself prove the joint
accepted-input simulation needed by PACE. The bounded source/theory assessment
is in `docs/research-map/lazer_rejection_width_theory_check_20261023.md` at the
repository root. No upstream issue or PR has been sent.

- [LaZer repository and build requirements](https://github.com/lazer-crypto/lazer)
- [Pinned linear example](https://github.com/lazer-crypto/lazer/tree/10eafeca4cd53ff4fc54193dce904dbd0026fefd/python/demo)
- [Pinned Python/CFFI implementation](https://github.com/lazer-crypto/lazer/blob/10eafeca4cd53ff4fc54193dce904dbd0026fefd/python/lazer.py)
- [OPA's proposed malicious-input validation](https://arxiv.org/html/2410.22303v3#S8)

The generic engine demonstration has passed in the supplied Linux log.
Keep the new OPALWR arithmetic profile's execution status separate, and do
not infer complete accepted-input validation from either experiment.
# Wrapped-codec profile migration, 23 October 2026

The current OPA experiments require `p = M * N_max * B`. The teaching
arithmetic/share/hash profiles now use `p=8`, not `17`; the optional
verifiable-noise profile uses `p=44`, not `101`. Fresh manifests include
`codec: wrapped-modular-v2` and new relation fingerprints. Old generated
parameter bindings are intentionally rejected. That codec change used
`*-wrapped-v2` directories; the independent-setup change above now requires
fresh `*-context-v3` profiles. Do not overwrite or relabel
old headers. Native timings and proof results recorded below belong to
the earlier profiles until explicitly rerun. See
[the migration note](../../docs/opalwr_codec_wrapping_fix.md).
