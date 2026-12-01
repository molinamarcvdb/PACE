# TLA+ models of the PACE release vote

These modules model the vote that fixes, for each state $\mathsf{dg}_t$, the one release record (or handoff) whose charges are saved before anything opens. The source of truth is `manuscripts/sp2027/main_reframed.tex`: Section 4.6 (Certified Release and Budget Update), Section 4.8 (Liveness Extension), Appendix B (facts (a)–(c)) and Appendix D (paragraphs "One record per state", "Commitment before opening", "One history and consumed uploads"). The exact rules of the two-phase vote follow `src/protocol/member.rs` (`prepare_with`, `commit_with`, `catch_up`, `finalize`/`open`/`make_final`, `rollback`, `Undo`, `prepare_handoff_in`, `commit_handoff`). TLC results are under "Status" at the end.

| File | Contents |
|---|---|
| `PaceCommon.tla` | Constants, quorum size, records and states, symmetry |
| `PaceCoreVote.tla` | Core single saved vote (Section 4.6) with catch-up |
| `PaceTwoPhase.tla` | Prepare/commit with views, locks, rollback, catch-up, handoffs (Section 4.8, `member.rs`) |
| `PaceTwoPhaseLive.tla` | Optional liveness property: malicious era, GST, then a fair honest server |
| `*.cfg` | TLC model configurations (table below) |

## Model

**Members.** `Honest` is a set of model values and `F` is $f_p$, so $m = |\mathit{Honest}| + F$ and `Q` $= q_{\rm cert} = \lfloor 2m/3\rfloor + 1$. Byzantine members are not named. They sign every message, including equivocating ones, so `ByzSigners` (= `F` in every safety configuration) of their signatures join any certificate. Signing more never removes a behaviour, so this is the strongest Byzantine signer. Only honest votes are stored, which keeps the state space small. $d_p = 0$ throughout, since silence is just a member that takes no steps.

**Server.** It is fully malicious and is not a process in the model. Each honest step that needs a certificate is enabled as soon as enough votes exist and stays enabled forever, so delivering to any subset, withholding, reordering and replaying old certificates are all interleavings. Proposals are unsigned, so the server can propose any candidate record of a member's state in any view, several per state and per view.

**Cryptography.** A certificate on (record, view) exists iff at least `Q` distinct members signed it: `PC(r, v)` and `CC(r, v)` count honest signers plus `ByzSigners`. Only a member can sign for itself, because only honest members add honest votes, and only in their own actions.

**States and records.** A state is the sequence of record values released so far ($\mathsf{dg}_0 = \langle\rangle$). A record is `[pred |-> s, val |-> x]`: it binds its predecessor state (via $\mathsf{bd}_t$ in the paper), and every honest member computes the same successor `Succ(r) = Append(s, x)` (the $\mathsf{dg}_{t+1}$ of Eq. (release-ledger-update)). `Values` are release candidates per state and `Handoffs` handoff candidates; a state ending in a handoff, or of length `NumStates` ($T_{\rm c}$), is terminal. A member's state is `hist[m]`; in the two-phase model `lockView[m]` is the view of its `Undo` lock and the locked record is the last element of `hist[m]`. `Base(m)` is the last state `m` knows to be final: the one it votes in.

## Actions and the rules they model

### `PaceCoreVote` (Section 4.6)

| Action | Paper rule | Notes |
|---|---|---|
| `Vote(m, r)` | "A member votes for at most one release record per state. Before voting for $F_t$, it atomically saves the successor ledgers ... It then returns ... $\mathsf{vote}_{t,j}$" (Eq. commit-vote) | Saves `Succ(r)` and signs in one step. A member votes only with nothing pending, and leaves a state only on a commit certificate, so it votes once per state. |
| `Finalize(m)` | "The server relays $q_{\rm cert}$ votes on the same $F_t$ to every member as the commit certificate"; Appendix D, "One history": a member admits a buffer for $\mathsf{dg}_{t+1}$ only after verifying a commit certificate | Clears `pending`, so the member may vote in the next state. |
| `Open(m, r)` | "Opening": "Only after verifying a commit certificate does a privatiser send its opening response" | Records `r` in `opened`. Opening the pending record also makes it final. Retries are idempotent. |
| `CatchUp(m, r)` | Section 4.8 "Catch-up"; Appendix D: "A member that voted for another record and then verifies a commit certificate for $F_t$ leaves its vote" | Discards its own saved vote, if any, and adopts `Succ(r)`. |

### `PaceTwoPhase` (Section 4.8 and `member.rs`)

| Action | Paper rule | Code |
|---|---|---|
| `Prepare(m, r, v)` | "each privatiser signs $F_t$ with the view, saving nothing, and refuses to sign a different record in the same view"; a locked member "votes for no other record of $\mathsf{dg}_t$"; "If a prepare certificate for another record of the state forms in a later view than its lock ... the member returns to its previous state" | `prepare_with` / `prepare_handoff_in`: `view >= self.view`; one `prepare_vote` per view; locked on `r`: vote again; locked elsewhere: only with a justification `j` for `r` with `u.view < j.view <= view`, after `rollback()` |
| `Commit(m, r, v)` | "Only on verifying [a prepare certificate] from its current or a later view does a member save the update and cast its vote, with the view." Locked until it sees a commit certificate | `commit_with` / `commit_handoff`: `view >= self.view`; `apply_commit` saves and sets `Undo{view}`; `locked_here` raises `u.view`; locked on another record of the state with `view > u.view`: `rollback()` then commit |
| `CommitAgain(m, r, v)` | (not in the paper) | `commit_with`, "Already final: acknowledging again changes nothing": re-signs a commit vote for a final record in any view that has a prepare certificate |
| `Finalize(m)` | "Until it sees a commit certificate, the member is locked" | `finalize` → `make_final`: drop `Undo`, view 0 of the next state |
| `Open(m, r)` | "Opening" (Section 4.6) | `open`: needs `committed[r]` and a verified commit certificate; calls `make_final` |
| `CatchUp(m, r)` | "Catch-up"; Appendix D: "A member that has not committed $F_t$ may therefore commit it from its commit certificate alone, whatever its view or lock" | `catch_up`: rolls back from a lock on another record of the state without a view check, `apply_commit`, `make_final`. Signs nothing. |
| `EnterView(m, v)` | A new view per attempt | `enter_view`. Only in `SpecWithViewChange` (see below). |

Handoff records are candidates of the same state and use the same `Prepare`, `Commit` and lock (Appendix B, "Rotation": "its prepare votes use the same vote per view, and its commit the same lock"). The constant `HandoffCatchUp` chooses between the paper (`TRUE`: a handoff can be finalized and caught up from) and `member.rs` (`FALSE`: `finalize` and `catch_up` take only a release `CommitCert` and look the record up in `committed`, which `commit_handoff` never fills, so a member that committed a handoff stays locked on it for ever).

## Properties

| # | TLA+ name | Kind | Paper |
|---|---|---|---|
| 1 | `OneRecordPerState` | invariant | Appendix D "One record per state"; Section 4.6 "fixes ... the one record of the state that can be opened" |
| 2a | `OpenedHaveCert` | invariant | Section 4.6 "Opening"; Appendix D "Commitment before opening" |
| 2b | `CertsHaveSavedSigners` | invariant | Appendix D: "A commit certificate has at least $q_{\rm cert}-f_p\geq1$ honest signers, each of which saved $\mathsf{dg}_{t+1}$ before signing" (each vote carries a ghost flag `saved`, computed from the member's state in the signing step) |
| 2c | `CertSignersKeepUpdate` | invariant | Appendix D: "no member of $\mathcal S$ returns to $\mathsf{dg}_t$" (every honest signer of a commit certificate still holds the successor) |
| 3 | `OneChain`, `CertifiedChain`, `FinalRecordsCertified` | invariants | Appendix D "One history": final states of all honest members are prefixes of one sequence; certified records form one chain; a member is final only on certified records |
| 4 | `NoRollbackFromCertified` | action property | Section 4.8: "If a prepare certificate for another record of the state forms in a later view than its lock, $F_t$ cannot have a commit certificate"; Appendix D: "a member returns to an earlier state only for a record that ... has no commit certificate" |
| 4' | `NoRollbackFromLockCertified` | action property | What the proof supports: no rollback from a record with a commit certificate from a view at or before the member's lock view |
| – | `FinalNeverUndone` | action property | A final state (hence every record a member opened) is never undone |
| – | `OnePreparePerView`, `NoConflictingPrepareAfterCommit`, `LocksArePrepared`, `ViewsMonotone` | invariants / action property | Steps of the two-phase proof in Appendix D. `NoConflictingPrepareAfterCommit` is stated for *fresh* commit certificates (see below) |
| – | `NoConflictingPrepareAfterAnyCommit` | invariant | The same step for every commit certificate. **Expected to fail** (`TwoPhase_reack_literal.cfg`) |
| L | `Liveness` (`PaceTwoPhaseLive`) | temporal | Section 4.8 "Liveness" and Appendix B: after an honest, fair server takes over, every honest member finishes |

In `PaceCoreVote`, property 4 is checked literally. In `PaceTwoPhase` the literal property 4 is **expected to fail** (configuration `TwoPhase_rollback_literal.cfg`), and the main configurations check 4' instead. The counterexample needs three views (m = 4, honest A, B, C, Byzantine D):

1. View 0: A and B prepare $r$, so with D there is a prepare certificate for $r$ in view 0. Only B commits it (lock $r$@0).
2. View 1: A and C, still unlocked, prepare $r'$, which gives a prepare certificate for $r'$ in view 1. Nobody commits it.
3. View 2: A and C prepare $r$ again, then commit it, so $r$ has a commit certificate in view 2 (A, C, D) and may be opened.
4. The server now gives B the view-1 certificate for $r'$. Since $1 > 0$, B's lock view, `commit_with` (or `prepare_with` with that justification) calls `rollback()`, so B undoes the charges of $r$, which has a commit certificate.

This trace does not violate safety: $r'$ can never be certified after view 2 (A and C stay locked at view 2, invariant `NoConflictingPrepareAfterCommit`), B never opened $r$ (opening makes a record final), and B later catches up from $r$'s commit certificate. All of properties 1–3 and 4' hold in this trace. What is false is the claim as written: a prepare certificate in a later view than a lock rules out a commit certificate only in views up to that prepare certificate's view, not in later ones. The Python mirror described under "Status" finds exactly this trace. The `Undo` doc comment in `member.rs` repeats the same overclaim ("which quorum intersection rules out once a commit certificate for this one exists").

A second, smaller gap comes from the re-acknowledgement path of `commit_with` ("Already final: acknowledging again changes nothing"), modelled as `CommitAgain`. A member that is final on $r$ signs a new commit vote for $r$ in the view of *any* prepare certificate for $r$, without the `view >= self.view` check. In the trace above, once A is final on $r$ (it opened it), the server hands it the view-0 prepare certificate for $r$. A's new view-0 commit vote, B's old view-0 commit vote and D's signature then form a commit certificate for $r$ in view 0, below the view-1 prepare certificate for $r'$. The Appendix D step "no view after $v$ certifies another record", for a commit certificate in view $v$, then fails for $v = 0$. The record already had a commit certificate (view 2), so properties 1–3 are untouched. However, any argument or tool that reasons from a certificate's view, such as an auditor that reads "certified in view 0" as "locked at view 0", would be misled. Each commit vote therefore carries a ghost flag `fresh`, which is FALSE for re-acknowledgements, and `NoConflictingPrepareAfterCommit` and property 4' are stated for fresh certificates. Two possible fixes in the code: re-acknowledge only in a view at least the member's own commit view, or resend the stored commit vote instead of signing a new one. The prototype now uses the second: `commit_with` and `commit_handoff` keep the last commit vote a member sent for each record or handoff, resend it when asked in that view, and refuse with `Refusal::AlreadyFinal` in any other view (test `a_final_member_resends_its_commit_vote_and_signs_none_in_another_view`). The `_fixed` configurations (`ReAck = FALSE`) model this code, and the `_code` configurations model the earlier one.

## Configurations

All safety configurations use `SYMMETRY Symmetry` (permutations of honest members, and of release values; handoff values stay fixed). This is sound because no definition uses `CHOOSE` over these sets and every property is symmetric. The liveness configuration uses no symmetry.

| Configuration | Module / spec | m, f_p, q | States | Candidates per state | Views | Expected |
|---|---|---|---|---|---|---|
| `CoreVote_m4.cfg` | Core / `Spec` | 4, 1, 3 | 2 | v1, v2 | – | all hold |
| `CoreVote_m4_handoff.cfg` | Core / `Spec` | 4, 1, 3 | 2 | v1, v2, hd | – | all hold |
| `CoreVote_m7.cfg` | Core / `Spec` | 7, 2, 5 | 2 | v1, v2 | – | all hold |
| `CoreVote_overbound.cfg` | Core / `Spec` | 4, **2**, 3 | 1 | v1, v2 | – | **violates** `OneRecordPerState` (sanity) |
| `TwoPhase_m4_s1.cfg` | TwoPhase / `Spec` | 4, 1, 3 | 1 | v1, v2 | 0..2 | all hold |
| `TwoPhase_m4_s2_v2.cfg` (overnight) | TwoPhase / `Spec` | 4, 1, 3 | 2 | v1, v2 | 0..1 | all hold |
| `TwoPhase_m4.cfg` (stretch) | TwoPhase / `Spec` | 4, 1, 3 | 2 | v1, v2 | 0..2 | all hold |
| `TwoPhase_m4_handoff.cfg` | TwoPhase / `Spec`, `HandoffCatchUp = FALSE` | 4, 1, 3 | 2 | v1, hd | 0..1 | all hold |
| `TwoPhase_m4_viewchange.cfg` | TwoPhase / `SpecWithViewChange` | 4, 1, 3 | 1 | v1, v2 | 0..2 | all hold |
| `TwoPhase_m7.cfg` | TwoPhase / `Spec` | 7, 2, 5 | 1 | v1, v2 | 0..1 | all hold |
| `TwoPhase_m7_v3.cfg` (stretch) | TwoPhase / `Spec` | 7, 2, 5 | 1 | v1, v2 | 0..2 | all hold |
| `TwoPhase_rollback_literal.cfg` | TwoPhase / `Spec` | 4, 1, 3 | 1 | v1, v2 | 0..2 | **violates** `NoRollbackFromCertified` |
| `TwoPhase_reack_literal.cfg` | TwoPhase / `Spec` | 4, 1, 3 | 1 | v1, v2 | 0..2 | **violates** `NoConflictingPrepareAfterAnyCommit` |
| `TwoPhase_overbound.cfg` | TwoPhase / `Spec` | 4, **2**, 3 | 1 | v1, v2 | 0..1 | **violates** `OnePreparePerView` (sanity) |
| `TwoPhaseLive_m4.cfg` | Live / `LiveSpec` | 4, 1, 3 | 1 | v1, v2 | 0..2 | `Liveness` holds |

Facts (a) and (b) hold in every configuration except the two `overbound` ones: at m = 4, f_p = 1, $2q-m = 2 \geq f_p+1$ and $m - f_p = 3 \geq q$; at m = 7, f_p = 2, $2q - m = 3 \geq 3$ and $m-f_p = 5 \geq 5$. The `overbound` runs show that the model is not vacuous: with $f_p = 2$ at $m = 4$, one honest vote per record plus two Byzantine signatures certify both records.

`EnterView` is left out of `Spec` because it never enables anything: it only raises `view[m]`, which can only disable later `Prepare` and `Commit` steps (a prepare in a fresh view is already possible by preparing in that view directly). Every behaviour of `SpecWithViewChange` therefore projects, with the same votes, histories and locks, onto a behaviour of `Spec`, and no property except `ViewsMonotone` mentions `view`. `TwoPhase_m4_viewchange.cfg` cross-checks this on one state.

## Running TLC

Download `tla2tools.jar` (TLC 2.19, from the TLA+ GitHub releases) and a Java 11+ runtime. The logs of the runs reported in the paper are in `tlc-logs/` (`out3/` holds the runs with the re-acknowledgement fix). From this directory:

```sh
TLC="java -XX:+UseParallelGC -Xmx64g -cp tla2tools.jar tlc2.TLC -workers 28 -deadlock -checkpoint 60"

# Core vote (minutes)
$TLC -config CoreVote_m4.cfg         PaceCoreVote.tla
$TLC -config CoreVote_m4_handoff.cfg PaceCoreVote.tla
$TLC -config CoreVote_m7.cfg         PaceCoreVote.tla
$TLC -config CoreVote_overbound.cfg  PaceCoreVote.tla     # must fail

# Two-phase vote
$TLC -config TwoPhase_m4_s1.cfg            PaceTwoPhase.tla
$TLC -config TwoPhase_rollback_literal.cfg PaceTwoPhase.tla   # must fail (trace above)
$TLC -config TwoPhase_reack_literal.cfg    PaceTwoPhase.tla   # must fail (re-acknowledgement)
$TLC -config TwoPhase_overbound.cfg        PaceTwoPhase.tla   # must fail
$TLC -config TwoPhase_m4_viewchange.cfg    PaceTwoPhase.tla
$TLC -config TwoPhase_m4_handoff.cfg       PaceTwoPhase.tla
$TLC -config TwoPhase_m7.cfg               PaceTwoPhase.tla
$TLC -config TwoPhase_m4_s2_v2.cfg         PaceTwoPhase.tla   # overnight run
$TLC -config TwoPhase_m4.cfg               PaceTwoPhase.tla   # stretch; see estimates
$TLC -config TwoPhase_m7_v3.cfg            PaceTwoPhase.tla   # stretch; see estimates

# Random deep exploration of a stretch configuration, if the exhaustive run is too big
$TLC -simulate -depth 80 -config TwoPhase_m4.cfg PaceTwoPhase.tla

# Optional liveness (no symmetry; -lncheck final defers the liveness check to the end)
$TLC -lncheck final -config TwoPhaseLive_m4.cfg PaceTwoPhaseLive.tla
```

`-deadlock` turns off deadlock checking: every run ends in states where nothing is enabled (all members final at the last state), which is expected. `-workers 28` uses every core; `-checkpoint 60` writes a checkpoint every hour so a run can be resumed with `-recover <dir>`. Add `-continue` to keep exploring after a violation, for instance to collect several counterexamples. To check only syntax and semantics first, run `java -cp tla2tools.jar tla2sany.SANY PaceTwoPhaseLive.tla`, which parses all four modules.

## State-space estimates

These figures come from a Python re-implementation of the same transition relations (outside the repository), without symmetry unless stated. TLC's distinct-state count under `SYMMETRY` should be roughly the raw count divided by 11 at m = 4 (measured ratio for the union of member and value permutations) and by about 100 at m = 7. TLC's own progress lines (distinct states, queue size, per minute) are the authority. The first minutes of each run tell whether it will finish.

| Configuration | Measured | Expected TLC distinct states | Expected time on 28 cores |
|---|---|---|---|
| `CoreVote_m4.cfg` | 935 states under symmetry (8,287 raw) | ~10^3 | seconds |
| `CoreVote_m4_handoff.cfg` | 2,224 under symmetry | ~10^3 | seconds |
| `CoreVote_m7.cfg` | 20,301 under symmetry | ~10^4 | seconds |
| `TwoPhase_m4_s1.cfg` | 7.6 × 10^6 raw without the `fresh` flag, 5.1 × 10^6 raw at BFS depth 12 with it and still growing 1.7× per level | 1–3 × 10^6 | minutes |
| `TwoPhase_m4_viewchange.cfg` | – (`view` becomes independent, up to 27× more) | 10^7–10^8 | up to an hour or two |
| `TwoPhase_m7.cfg` | 7.1 × 10^6 raw at depth 11, growing 2.6× per level | 10^6–10^7 | minutes to an hour |
| `TwoPhase_m4_handoff.cfg` | – | 10^6–10^8 | under an hour to a few hours |
| `TwoPhase_m4_s2_v2.cfg` | 4.5 × 10^6 raw at depth 12, growing 2.3× per level | 10^7–10^8 | a few hours |
| `TwoPhase_m4.cfg` | – (two states with views 0..2 and one release plus one handoff per state reached 4.2 × 10^6 raw at depth 10, growing 3.7× per level) | 10^9 or more | may not finish overnight |
| `TwoPhase_m7_v3.cfg` | – | 10^8–10^9 | may not finish overnight |
| `TwoPhaseLive_m4.cfg` | 1.04 × 10^7 states without the `fresh` flag (2.8 × 10^6 after GST); the liveness property holds in the mirror | 2–3 × 10^7 (no symmetry) | one to a few hours, plus the liveness check |

Most of the growth comes from two sources: each honest member can vote for either record in each view of each state, and the second state replays the whole first-state game for every way the first state can end. Raising `MaxView` or `NumStates` by one multiplies the count by one to two orders of magnitude. The expected-failure configurations stop within seconds, at depths of 2 (`overbound`), about 10 (`TwoPhase_rollback_literal`) and about 11 (`TwoPhase_reack_literal`). TLC needs about 8 bytes per fingerprint, so `-Xmx64g` covers several billion states. For larger runs add `-fpmem 0.6`, or let TLC spill its fingerprint set to disk.

## Simplifications relative to the paper and the code

* **Record checks are abstract.** Every candidate passes a member's checks (buffer, noise list, check certificate, caps, $T_{\rm c}$, recomputed successor). This only adds honest votes. The buffer-level rules in `admit` (no other buffer after a prepare vote, never return to an `abandoned` buffer) and the rebuild of a buffer from `RecordInputs` are dropped for the same reason: they only refuse votes, and the server is assumed to supply inputs whenever a step needs them.
* **Byzantine signatures are implicit and always available.** The liveness property is therefore checked with corrupt members that sign everything, not with corrupt members that withhold. At m = 4, f_p = 1 the honest members alone reach q_cert (fact (b)), and the honest-server argument uses only honest votes; set `ByzSigners = 0` in a copy of the liveness configuration to check withholding as well (this also weakens the malicious era).
* **One opening set.** `opened` records which release records some honest member opened, not which member. Per-member opening is implied by the actions: a member opens only records in its chain, and opening makes them final.
* **Handoffs.** Modelled as ordinary candidates of a state whose successor is terminal; the incoming roster (`from_handoff`) is not modelled. `prepare_handoff_in` has no justified unlock (a member locked on another record can never prepare a handoff); the model allows it, as the paper describes, which only adds behaviours.
* **Re-acknowledgements.** `CommitAgain` fires only for a (record, view) the member has not signed yet, since re-signing the same message adds nothing. Without this guard the ghost flag `fresh` would split identical vote sets and multiply the state space about tenfold.
* **Views per state.** Views restart at 0 in each state, as `make_final` does, and are bounded by `MaxView`.
* **Not modelled:** buffer and noise certificates, share consistency, budget arithmetic, eviction and attributions, storage loss.

## Status

TLC 2.19 checked every configuration below exhaustively and found no errors other than the intended ones. Distinct-state counts are under symmetry, except for the liveness run.

| Configuration | Result | Distinct states |
|---|---|---|
| `CoreVote_m4.cfg` | all hold | 864 |
| `CoreVote_m4_handoff.cfg` | all hold | 2,118 |
| `CoreVote_m4_s3.cfg` | all hold | 22,312 |
| `CoreVote_m7.cfg` | all hold | 17,616 |
| `CoreVote_overbound.cfg` | violates `OneRecordPerState`, as intended | – |
| `TwoPhase_m4_s1_fixed.cfg` | all hold | 499,731 |
| `TwoPhase_m4_viewchange_fixed.cfg` | all hold | 4,530,418 |
| `TwoPhase_m7_fixed.cfg` | all hold | 1,018,693 |
| `TwoPhase_m4_s2_v2_fixed.cfg` | all hold | 80,684,460 |
| `TwoPhase_m4_handoff_fixed.cfg` (`HandoffCatchUp = FALSE`) | all hold | 44,917,279 |
| `TwoPhaseLive_m4_fixed.cfg` | `Liveness` holds | 8,633,844 |
| `TwoPhase_m4_s1_code.cfg` | all hold except `CertSignersKeepUpdate`, which it leaves out | 2,714,535 |
| `TwoPhase_m4_s1.cfg` (`ReAck = TRUE`, all invariants) | violates `CertSignersKeepUpdate` (the re-acknowledgement gap) | – |
| `TwoPhase_rollback_literal.cfg` | violates `NoRollbackFromCertified`, as predicted | – |
| `TwoPhase_reack_literal.cfg` | violates `NoConflictingPrepareAfterAnyCommit`, as predicted | – |
| `TwoPhase_overbound.cfg` | violates `OnePreparePerView`, as intended | – |

`TwoPhase_m4_s2_v2_code.cfg` was stopped before it finished, and the stretch configurations (`TwoPhase_m4.cfg`, `TwoPhase_m7_v3.cfg`) were not run.

Before Java was available, a Python re-implementation checked the core configurations, the liveness property and the predicted counterexamples, and first found the re-acknowledgement gap.

TLC evaluates every branch of a disjunction inside an action, with no short-circuit. Every use of `LockRec(m)` in an action is therefore guarded by `IF Locked(m) ...` or comes after a `Locked(m)` conjunct. Keep this in mind when editing the actions.
