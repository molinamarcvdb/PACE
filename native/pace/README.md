# pace: a Rust reference implementation of PACE (no proof levers)

PACE lets a committee of `m` privatisers enforce a per-client differential-privacy
cap in buffered asynchronous federated learning, without a trusted server or
trusted hardware. This crate implements the complete base configuration of the
paper, over OPA-style LWR secure aggregation at parameters whose LWR instance is
estimated above 128 bits.

* **Clients** send one signed upload and may leave: the masked vector, plus one
  IND-CCA2 envelope per privatiser that carries its Shamir shares of both masks'
  secrets. Each envelope is sealed under a context fixed before encryption, and
  the signed statement binds every envelope's digest, so the consistency
  challenge depends on the exact ciphertexts.
* **Privatisers** each keep their own ledgers, retired set, consumed uploads and
  state digest, and verify every message themselves. A release goes through:
  1. buffer admission and a buffer certificate;
  2. exact discrete-Gaussian noise shares, each protected like an upload and
     carrying κ check masks;
  3. a certificate on the noise list, since each member releases check values for
     one certified list per buffer. Members vote on, and release check values
     for, only lists of at least `m - d_p` signed noise inputs from distinct
     roster members, none already used in a check this member released, so
     every check value carries at least `h_min` fresh honest masks;
  4. the masked pre-commit consistency check, with a per-input fallback that
     drops inconsistent sharings before anything is charged. The fallback also
     runs when the check certificate leaves out a member whose values arrived.
     It has three rounds: every member deals a fresh mask per input, sealed to
     each member; the members certify one dealer set of at least `m - d_p`
     dealings per list; and each member releases per-input values, covering
     every shared coordinate including check masks, once and only for the
     certified set, under a challenge drawn after it;
  5. the release record;
  6. prepare and commit, which save the charges before any opening share leaves
     a member. Prepare enforces each client's cap and the cap `T_c` on committed
     records. Prepare and commit votes are bound to a voting view: a member
     votes for one record or handoff per view of a state, and once it has
     prepared it admits no other buffer in that view. An honest server
     proposes in a fresh view, so a state whose votes a malicious server split
     between records stays live. A member acknowledges a prepare certificate
     only from its current view or a later one. Commit rechecks the record; a
     member that no longer holds the record's buffer commits it from its
     inputs. A member that committed is locked on that record until it sees
     its commit certificate: it votes for it again in later views, admits no
     buffer of the next state, and returns to the earlier state only on a
     prepare certificate for another record from a view after its lock, which
     quorum intersection rules out once a commit certificate exists. An honest
     server finishes a record that only some members committed by certifying
     it again in a fresh view (`Committee::complete_pending`), and a member
     left behind catches up from the commit certificate
     (`Committee::catch_up`; `tests/views.rs`);
  7. signed opening responses, fixed at commit and cached per record, so an
     earlier record can still be opened, or retried, after a later one commits.
* **Rotation and eviction.** A certified handoff moves the public committed
  state (ledgers, retirements, consumed uploads) to a new roster without
  resharing. It uses the release's quorums and the same one-vote-per-view
  rule. `Committee::evictable(k)` lists members with `k` attributed
  post-commit aborts, which an honest relay can attribute. The counts are
  kept per signing key in `Committee::abort_history` and carried through
  every handoff, so a member that stays on, or is readmitted under the same
  key, keeps its count (`abort_counts_survive_rotation_and_readmission`).
* **The server** proposes, relays and reconstructs from `n_open = r + f_p`
  mutually consistent responses of check-certificate members. The check makes
  their honest shares consistent, so every passing set yields the same aggregate.

Nothing here is constant-time, side-channel hardened or audited. Members run in
one process by default. The networked mode runs each member in its own process
over TCP.

## Build, test and check

Run the two `sage/` scripts with the Python of a SageMath environment, for
example `micromamba run -n sage python ...`.

```sh
cargo test --release                      # 20 unit + 38 protocol + 12 attack + 10 view + 2 TCP tests
cargo run --release --bin vectors > sage/vectors.json
python sage/check_vectors.py sage/vectors.json ../../asyncddp/prototype/opalwr.py
python sage/estimate_profiles.py <lattice-estimator> sage/vectors.json
cargo run --release --bin bench -- --profile pace128-ring --m 8,16,32 --d 1024,10766,45054 --k 200
```

`check_vectors.py` recomputes every arithmetic component independently in
SageMath (160 checks): GF(q) arithmetic and primality, Shamir sharing,
uniform and ring LWR masks in GF(q)[X]/(X^n+1), the SHAKE256 second mask, a full
two-mask open-and-decode pipeline, a chi-square test of the discrete Gaussian
against its exact pmf, the subsampled-Gaussian RDP at 200-bit precision, and the
profile relations. It also checks the pipeline against the Python reference
`asyncddp/prototype/opalwr.py`.

## Networked releases

`netbench` starts `m` `pace-member` processes. Every process derives the same
public setup from a shared seed and keeps only its own member. Optionally each
member sits behind a `pace-link` emulator, which applies a one-way delay and a
rate limit in each direction, the job of `tc netem` or Toxiproxy. `netbench`
then drives releases over length-prefixed bincode frames. With
`--digest-admission 1`, each member receives inputs without their masked
vectors and with only its own envelope; the statement binds the vector through
its hash.

```sh
cargo run --release --bin netbench -- --m 8 --d 45054 --k 200 --delay-ms 25 --mbit 100 --digest-admission 1
```

The test `tests/net.rs` checks that a release over TCP, in either mode, opens
exactly the sum the in-process committee opens.

## Python bindings: training through the committee

The `python` feature builds the module `pace_native`, whose `Committee` runs
one whole release per call: Python passes each buffered client's value
`z·x` as int64 values and gets back the opened noisy sum.
`asyncddp/rust_committee.py` maps the simulator's parameters onto it:
- **Noise multiplier and sensitivity.** The integer sensitivity is
  ⌈L + √d⌉, and the multiplier is rounded up, so the committee's noise is never
  below the simulator's and its charge is never above it.
- **Application modulus.** It is sized to K·L plus a 12σ noise tail.
- **Ledger audit.** After every release, the members' own ledgers must retire
  exactly the clients the simulator retires.

```sh
maturin build --release --features extension-module && pip install target/wheels/pace_native-*.whl
python -m unittest tests.test_rust_committee                 # from the repository root
python scripts/runners/run_rust_committee.py --all --accountant v2 --output-dir RUNS
```

With L = 2^15 levels and K = 200, the modulus is M = 2^24, so p ≈ 2^100: this is
the `pace128-ring-emnist` row below. The released variance is m/h_min times
the target when every member is online, because each noise input is sized so
that h_min honest members alone reach the target.

The optional ledger policy starts with the configured multiplier for ten
committed releases. For release 11 it selects the smallest supported multiplier
at which recently charged clients can afford 1.1K charges per remaining
release in aggregate, allowing at most one charge per client per remaining
release. It then raises this policy floor only when the projected capacity
falls short. Each member uses its own committed ledger and still raises the
certified multiplier if a proposed client needs more noise. The certificate
binds the charge, policy floor and updated participation history; retries
do not advance them, and a handoff transfers them in its certified snapshot.
For the adaptive policy, a client that cannot afford the current floor can
become eligible again if the floor rises.

Enable it on the Python bridge with `recalibration_horizon=100`; the application
modulus is sized for `recalibration_max_sigma_milli` rather than the initial
multiplier. `planning()` returns the committee's next floor and affordable
clients. The release reports its certified `sigma_milli` and exact `rdp_charge`.

## Parameter profiles

| profile               | LWR                     | n    | q               | p                                             | padding B                                        | LWR estimate (lattice-estimator)        |
| --------------------- | ----------------------- | ---- | --------------- | --------------------------------------------- | ------------------------------------------------ | --------------------------------------- |
| `pace128-ring`        | ring                    | 4096 | 2^128 − 0x53fff | M·N_max·B ≈ 2^92.0                            | 2^66: d(N−1)/B ≤ 2^−40 for d ≤ 45,054, N ≤ 1,032 | 178.4 bits core-SVP; 204.4 bits default |
| `pace128-ring-emnist` | ring                    | 4096 | same            | M·N_max·B ≈ 2^100.0, M = 2^24 for EMNIST sums | 2^66, as above                                   | 143.1 bits core-SVP; 170.4 bits default |
| `opa-uniform`         | uniform (OPA Constr. 1) | 2048 | same            | ≈ 2^53, as in OPA §9                          | 2^27: no statistical padding at d = 45,054       | 290.5 bits core-SVP                     |

`sage/estimate_profiles.json` records the estimator commit and every attack
cost. LWR is modelled as LWE with uniform error of width q/p, the same
conversion as OPA §9. The ring profile additionally assumes ring-LWR. The
second-mask secret is one element of F_q, so about 128 bits.

## Architecture & Flow Diagrams

### Crate Layers

```mermaid
graph TD
    subgraph Entrypoints["Entrypoints & Setup"]
        Py["python.rs (PyO3 pace_native)"]
        Bin["src/bin/* (bench, netbench, pace-member, vectors)"]
        Setup["setup.rs (Profile, Setup, build)"]
    end

    subgraph Transport["Coordinator & Transport"]
        Srv["server.rs (Committee&lt;M&gt;, MemberApi)"]
        Net["net.rs (RemoteMember, TCP bincode frames, Link)"]
    end

    subgraph Protocol["PACE Protocol (src/protocol/)"]
        Cfg["protocol.rs (Config, Public)"]
        Inp["protocol/input.rs (Client, Input, protect)"]
        Msg["protocol/messages.rs (VoteKind, Certificate&lt;K&gt;, ReleaseRecord, Handoff)"]
        Mem["protocol/member.rs (Honest Member state machine)"]
        Rec["protocol/reconstruct.rs (check search, misfits, reconstruct_aggregate)"]
        Flt["protocol/faulty.rs (FaultyMember, Behaviour for tests)"]
    end

    subgraph Primitives["DP & Cryptographic Primitives"]
        DP["accountant.rs, policy.rs, noise.rs (RDP ledger, recalibration, DiscreteGaussian)"]
        LWR["codec.rs, lwr.rs, ntt.rs, hashmask.rs (OPA LWR + wrapping codec)"]
        Sec["field.rs, shamir.rs, crypto.rs (GF(q), Shamir, Ed25519, X25519+AEAD)"]
    end

    Py --> Srv
    Bin --> Srv
    Bin --> Net
    Setup --> Srv
    Srv --> Mem
    Srv --> Rec
    Net --> Mem
    Flt -. "wraps Member (tests)" .-> Mem
    Mem --> Inp
    Mem --> Msg
    Mem --> DP
    Inp --> LWR
    Inp --> Sec
    Rec --> LWR
    Rec --> Sec
```

### Single-Release Protocol Flow (`Committee::run`)

Each privatiser holds its own committed `ledgers`, `retired` set, `consumed` uploads and `state` digest, plus a transient `ActiveBuffer` (`CheckedNoise` → `FallbackState`) that is atomically consumed on `commit`. Quorum certificates are domain-separated and statically typed (`Certificate<BufferCert>`, `Certificate<NoiseListCert>`, `Certificate<DealerSetCert>`, `Certificate<PrepareCert>`, `Certificate<CommitCert>`).

```mermaid
sequenceDiagram
    autonumber
    participant C as Clients (K)
    participant S as Server (Committee)
    participant P as Privatisers (1..m, Member)

    C->>S: Signed Input (masked vector + m X25519 envelopes)
    Note over S,P: Phase 1 — Buffer Admission
    S->>P: admit(BufferProposal)
    P-->>S: Vote(Buffer) [checks ledgers, retired, replay, envelopes]
    Note over S: Form Certificate<BufferCert> (quorum r)

    Note over S,P: Phase 2 — Protected Discrete-Gaussian Noise
    S->>P: contribute_noise(&Certificate<BufferCert>)
    P-->>S: Noise Input (DiscreteGaussian + κ check masks)

    Note over S,P: Phase 3 — Certified Noise List & Masked Check
    S->>P: vote_noise(noise_list) [>= m - d_p fresh members]
    P-->>S: Vote(NoiseList)
    S->>P: check_values(noise_list, &Certificate<NoiseListCert>)
    P-->>S: CheckValue (κ challenged linear combinations)

    alt Incomplete or failing check certificate
        Note over S,P: Phase 4 — 3-Round Per-Input Fallback (no DP charge yet)
        S->>P: deal_fallback_masks(nd, K + |noise|)
        P-->>S: MaskDeal
        S->>P: vote_dealers(nd, deals) [>= m - d_p dealers]
        P-->>S: Vote(Dealers)
        S->>P: per_input_values(nd, deals, &Certificate<DealerSetCert>)
        P-->>S: PerInputValues
        Note over S: find_misfits() -> drop bad client uploads (re-admit) or exclude_noise() (retry noise)
    end

    Note over S,P: Phase 5 — Prepare & Commit (Commit-Before-Open)
    S->>P: prepare(ReleaseRecord) [verifies check cert, aggregate digest & successor]
    P-->>S: Vote(Prepare) [one vote per view of the state]
    S->>P: commit(ReleaseRecord, &Certificate<PrepareCert>)
    P-->>S: Vote(Commit) [atomically charges ledgers, retires at cap, caches OpeningResponse]

    Note over S,P: Phase 6 — Opening & Reconstruction
    S->>P: open(record_digest, &Certificate<CommitCert>)
    P-->>S: Cached OpeningResponse (sum of LWR seed shares + hash-mask shares)
    Note over S: reconstruct_aggregate() from n_open = r + f_p consistent check-cert members
```

### `Member` State Machine Lifecycle

```mermaid
stateDiagram-v2
    [*] --> IdleCommitted: Member::new / Member::from_handoff
    IdleCommitted --> Admitted: admit(proposal) -> Vote(Buffer)
    Admitted --> Admitted: admit(reduced_proposal with MisfitEvidence)
    Admitted --> NoiseProtected: contribute_noise(BufferCert)
    NoiseProtected --> NoiseVoted: vote_noise(list) -> Vote(NoiseList)
    NoiseVoted --> Checked: check_values(NoiseListCert)
    Checked --> Fallback: deal_fallback_masks / vote_dealers / per_input_values
    Fallback --> Admitted: exclude_noise(evidence) [resets noise attempt]
    Checked --> Prepared: prepare(record) -> Vote(Prepare)
    Fallback --> Prepared: prepare(record) [if check cert stood]
    Prepared --> IdleCommitted: commit(PrepareCert) [charges ledgers, advances state, caches opening]
    IdleCommitted --> HandoffPrepared: prepare_handoff(handoff) -> Vote(HandoffPrepare)
    HandoffPrepared --> HandedOff: commit_handoff(HandoffPrepareCert)
    HandedOff --> [*]
```

## Layout

| module                  | contents                                                                                        |
| ----------------------- | ----------------------------------------------------------------------------------------------- |
| `field`                 | F_q, q = 2^128 − 0x53fff, Montgomery arithmetic, exact ⌊p·x/q⌋                                  |
| `shamir`                | vector sharing, Lagrange interpolation, degree-below-r consistency                              |
| `ntt`, `lwr`            | negacyclic NTT; `MaskGenerator` for uniform and ring LWR                                        |
| `hashmask`, `codec`     | OPA's second mask; OPA's wrapping codec with padding                                            |
| `noise`                 | exact discrete Gaussian (Canonne, Kamath and Steinke 2020)                                      |
| `accountant`, `policy`  | per-client RDP filter at a fixed order; MinNoise; retirement; adaptive ledger recalibration     |
| `crypto`                | Ed25519; X25519 + HKDF + ChaCha20-Poly1305 envelopes; transcripts                               |
| `protocol`              | `Config` and `Public` parameters; re-exports the protocol submodules below                      |
| `protocol::input`       | `Client` uploads, OPA two-mask protection (`protect`), Shamir `InputShare` envelopes            |
| `protocol::messages`    | wire types, `VoteKind`, typed `Certificate<K>`, challenges, `Snapshot` and `Handoff`            |
| `protocol::member`      | purely honest `Member` state machine (`ActiveBuffer`, `CheckedNoise`, `FallbackState`)          |
| `protocol::reconstruct` | server-side `find_check_certificate`, `find_misfits`, `release_record`, `reconstruct_aggregate` |
| `protocol::faulty`      | `FaultyMember` wrapper, `Behaviour` faults, and `forge_envelopes` for the envelope-binding test |
| `server`                | honest `Committee<M>` driving phased releases and handoffs over `MemberApi`; per-phase metrics  |
| `net`                   | TCP transport (`RemoteMember`, `serve`, `Link` delay/rate shaper) over length-prefixed bincode  |
| `setup`, `python`       | parameter `Profile`s, test/bench `Setup` builder, and PyO3 `pace_native.Committee` bindings     |
