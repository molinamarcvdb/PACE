---------------------------- MODULE PaceTwoPhase ----------------------------
(***************************************************************************)
(* The liveness extension's two-phase vote (paper Section 4.8), following *)
(* native/pace/src/protocol/member.rs: prepare_with, commit_with,         *)
(* catch_up, finalize/open (make_final), rollback and the Undo lock, and  *)
(* the handoff votes prepare_handoff_in and commit_handoff.               *)
(*                                                                         *)
(* Votes and certificates name a view. In each view a member signs a     *)
(* prepare vote for at most one record of its state, saving nothing. On a *)
(* prepare certificate from its current or a later view it saves the      *)
(* successor and signs a commit vote with that view. It is then locked:  *)
(* it votes prepare only for that record, takes no part in the next      *)
(* state, and returns to its previous state only on a prepare            *)
(* certificate for another record of the state from a view after its     *)
(* lock. A commit certificate makes the record final. Handoff records    *)
(* are records of the same state and use the same votes and locks.       *)
(***************************************************************************)
EXTENDS PaceCommon

CONSTANTS
    MaxView,         \* views 0 .. MaxView of every state
    HandoffCatchUp   \* TRUE: a handoff can be made final and caught up from, as
                     \*   in the paper; FALSE: as in member.rs, where neither
                     \*   finalize nor catch_up accepts a handoff, so a member
                     \*   that committed a handoff stays locked on it
    , ReAck          \* TRUE: a final member signs a new commit vote in the view of
                     \*   any prepare certificate for its record, as commit_with does
                     \*   today; FALSE: it resends its stored vote (the proposed fix),
                     \*   so a re-acknowledgement adds no new signature

ASSUME MaxView \in Nat /\ HandoffCatchUp \in BOOLEAN /\ ReAck \in BOOLEAN

Views == 0..MaxView
NoView == -1

VARIABLES
    hist,        \* hist[m]: the state m has saved, including a locked record
    lockView,    \* lockView[m]: view of m's lock (Undo.view), or NoView
    view,        \* view[m]: m's voting view in its current state
    prepVotes,   \* honest prepare votes: [mem, rec, view]
    commitVotes, \* honest commit votes: [mem, rec, view, saved, fresh]; fresh is
                 \*   FALSE for a re-acknowledgement of a final record
    opened       \* release records for which an honest member sent an opening response

vars == <<hist, lockView, view, prepVotes, commitVotes, opened>>

Locked(m) == lockView[m] # NoView

(* The record m is locked on (only when Locked(m)): the last one it saved. *)
LockRec(m) == [pred |-> Front(hist[m]), val |-> Last(hist[m])]

(* The last state m knows to be final: the one it votes in.               *)
Base(m) == IF Locked(m) THEN Front(hist[m]) ELSE hist[m]

FinalRecs(m) == ChainOf(Base(m))

PrepSigners(r, v) == {x.mem : x \in {y \in prepVotes : y.rec = r /\ y.view = v}}
CommitSigners(r, v) == {x.mem : x \in {y \in commitVotes : y.rec = r /\ y.view = v}}
SavedSigners(r, v) ==
    {x.mem : x \in {y \in commitVotes : y.rec = r /\ y.view = v /\ y.saved}}
FreshSigners(r, v) ==
    {x.mem : x \in {y \in commitVotes : y.rec = r /\ y.view = v /\ y.fresh}}

PC(r, v) == Cardinality(PrepSigners(r, v)) + ByzSigners >= Q    \* prepare certificate
CC(r, v) == Cardinality(CommitSigners(r, v)) + ByzSigners >= Q  \* commit certificate
HasCC(r) == \E v \in Views : CC(r, v)

(* A commit certificate whose honest votes were all cast by Commit, with *)
(* the view check, and none by CommitAgain.                              *)
FreshCC(r, v) == Cardinality(FreshSigners(r, v)) + ByzSigners >= Q

(* member.rs never finalizes or catches up from a handoff (see above).    *)
MayFinalize(r) == IF HandoffCatchUp THEN TRUE ELSE r.val \notin Handoffs

-----------------------------------------------------------------------------
Init ==
    /\ hist = [m \in Honest |-> <<>>]
    /\ lockView = [m \in Honest |-> NoView]
    /\ view = [m \in Honest |-> 0]
    /\ prepVotes = {}
    /\ commitVotes = {}
    /\ opened = {}

(* prepare_with / prepare_handoff_in. Never in a view below the member's  *)
(* current one, and at most one record per view of the state. A locked    *)
(* member votes again for its lock, or, given a prepare certificate for r *)
(* from a view j with lock view < j <= v, first rolls back to Base(m).    *)
Prepare(m, r, v) ==
    /\ r \in RecordsAt(Base(m))
    /\ v >= view[m]
    /\ \A x \in prepVotes :
         (x.mem = m /\ x.view = v /\ x.rec.pred = r.pred) => x.rec = r
    /\ IF Locked(m) /\ LockRec(m) # r
         THEN /\ \E j \in Views : lockView[m] < j /\ j <= v /\ PC(r, j)
              /\ hist' = [hist EXCEPT ![m] = Base(m)]      \* rollback()
              /\ lockView' = [lockView EXCEPT ![m] = NoView]
         ELSE UNCHANGED <<hist, lockView>>
    /\ prepVotes' = prepVotes \cup {[mem |-> m, rec |-> r, view |-> v]}
    /\ view' = [view EXCEPT ![m] = v]
    /\ UNCHANGED <<commitVotes, opened>>

(* commit_with / commit_handoff, on a prepare certificate for r in view v *)
(* with v >= view[m]. Unlocked: save Succ(r) and lock (apply_commit).     *)
(* Locked on r: raise the lock view to v. Locked on another record of the *)
(* state from a view before v: roll back, then save Succ(r) and lock.     *)
(* The vote records whether m holds Succ(r) when it signs.                *)
Commit(m, r, v) ==
    /\ PC(r, v)
    /\ r \in RecordsAt(Base(m))
    /\ v >= view[m]
    /\ IF Locked(m) /\ LockRec(m) # r THEN v > lockView[m] ELSE TRUE
    /\ hist' = [hist EXCEPT ![m] = Succ(r)]
    /\ lockView' = [lockView EXCEPT ![m] = v]
    /\ view' = [view EXCEPT ![m] = v]
    /\ commitVotes' = commitVotes \cup
         {[mem |-> m, rec |-> r, view |-> v,
           saved |-> IsPrefix(Succ(r), hist'[m]), fresh |-> TRUE]}
    /\ UNCHANGED <<prepVotes, opened>>

(* commit_with, 'Already final: acknowledging again changes nothing': a   *)
(* member re-signs a commit vote for a final record on a prepare          *)
(* certificate from any view. Re-signing a message it already signed adds *)
(* nothing, so the step is taken only for a new (record, view).           *)
CommitAgain(m, r, v) ==
    /\ r \in FinalRecs(m)
    /\ PC(r, v)
    /\ ~\E x \in commitVotes : x.mem = m /\ x.rec = r /\ x.view = v
    /\ commitVotes' = commitVotes \cup
         {[mem |-> m, rec |-> r, view |-> v,
           saved |-> IsPrefix(Succ(r), hist[m]), fresh |-> FALSE]}
    /\ UNCHANGED <<hist, lockView, view, prepVotes, opened>>

(* finalize / make_final: a commit certificate for the locked record      *)
(* clears the lock; the member starts the next state in view 0.           *)
Finalize(m) ==
    /\ Locked(m)
    /\ HasCC(LockRec(m))
    /\ MayFinalize(LockRec(m))
    /\ lockView' = [lockView EXCEPT ![m] = NoView]
    /\ view' = [view EXCEPT ![m] = 0]
    /\ UNCHANGED <<hist, prepVotes, commitVotes, opened>>

(* open: an opening response only for a saved release record with a      *)
(* verified commit certificate; it also makes that record final.          *)
Open(m, r) ==
    /\ r \in ChainOf(hist[m])
    /\ r.val \in Values
    /\ HasCC(r)
    /\ opened' = opened \cup {r}
    /\ IF Locked(m) /\ LockRec(m) = r
         THEN /\ lockView' = [lockView EXCEPT ![m] = NoView]
              /\ view' = [view EXCEPT ![m] = 0]
         ELSE UNCHANGED <<lockView, view>>
    /\ UNCHANGED <<hist, prepVotes, commitVotes>>

(* catch_up: on a commit certificate for a record r of its state that it  *)
(* has not committed, a member rolls back from any lock on another record *)
(* of the state, whatever its view, saves Succ(r), and r is final at once.*)
(* It signs nothing.                                                      *)
CatchUp(m, r) ==
    /\ r \in RecordsAt(Base(m))
    /\ IF Locked(m) THEN LockRec(m) # r ELSE TRUE
    /\ HasCC(r)
    /\ MayFinalize(r)
    /\ hist' = [hist EXCEPT ![m] = Succ(r)]
    /\ lockView' = [lockView EXCEPT ![m] = NoView]
    /\ view' = [view EXCEPT ![m] = 0]
    /\ UNCHANGED <<prepVotes, commitVotes, opened>>

(* enter_view, driven by the server. It only disables later steps, so     *)
(* Spec leaves it out (see the README); SpecWithViewChange keeps it.      *)
EnterView(m, v) ==
    /\ v > view[m]
    /\ view' = [view EXCEPT ![m] = v]
    /\ UNCHANGED <<hist, lockView, prepVotes, commitVotes, opened>>

Next ==
    \E m \in Honest :
        \/ \E r \in RecordsAt(Base(m)), v \in Views : Prepare(m, r, v) \/ Commit(m, r, v)
        \/ ReAck /\ \E r \in FinalRecs(m), v \in Views : CommitAgain(m, r, v)
        \/ \E r \in RecordsAt(Base(m)) : CatchUp(m, r)
        \/ \E r \in ChainOf(hist[m]) : Open(m, r)
        \/ Finalize(m)

Spec == Init /\ [][Next]_vars

NextWithViewChange == Next \/ \E m \in Honest, v \in Views : EnterView(m, v)

SpecWithViewChange == Init /\ [][NextWithViewChange]_vars

-----------------------------------------------------------------------------
(* Invariants. The numbers refer to the properties in the README.         *)

TypeOK ==
    /\ \A m \in Honest :
         /\ IsState(hist[m])
         /\ lockView[m] \in Views \cup {NoView}
         /\ view[m] \in Views
         /\ Locked(m) => Len(hist[m]) > 0
    /\ \A x \in prepVotes : x.mem \in Honest /\ IsRecord(x.rec) /\ x.view \in Views
    /\ \A x \in commitVotes :
         /\ x.mem \in Honest /\ IsRecord(x.rec) /\ x.view \in Views
         /\ x.saved \in BOOLEAN /\ x.fresh \in BOOLEAN
    /\ \A r \in opened : IsRecord(r)

(* The (record, view) pairs that have a prepare or a commit certificate.  *)
(* Every certificate has an honest signer (ByzSigners < Q), so collecting *)
(* them from stored votes finds every certificate.                        *)
PCPairs == {[rec |-> x.rec, view |-> x.view] : x \in {y \in prepVotes : PC(y.rec, y.view)}}
CCPairs == {[rec |-> x.rec, view |-> x.view] : x \in {y \in commitVotes : CC(y.rec, y.view)}}
FreshCCPairs ==
    {[rec |-> x.rec, view |-> x.view] : x \in {y \in commitVotes : FreshCC(y.rec, y.view)}}

(* 1. At most one record per state ever gets a commit certificate, in any *)
(* views.                                                                 *)
OneRecordPerState ==
    \A a, b \in CCPairs : a.rec.pred = b.rec.pred => a.rec = b.rec

(* 2a. No honest opening response without a commit certificate.           *)
OpenedHaveCert == \A r \in opened : HasCC(r)

(* 2b. Every commit certificate has at least q_cert - f_p honest signers  *)
(* that had saved the record's successor before signing.                  *)
CertsHaveSavedSigners ==
    \A a \in CCPairs : Cardinality(SavedSigners(a.rec, a.view)) >= Q - F

(* 2c. Stronger: every honest signer of a commit certificate still holds  *)
(* the record's successor (Appendix D: 'no member of S returns to dg_t'). *)
CertSignersKeepUpdate ==
    \A x \in commitVotes :
        [rec |-> x.rec, view |-> x.view] \in CCPairs => IsPrefix(Succ(x.rec), hist[x.mem])

(* 3. One chain over final states, and over certified records.            *)
OneChain == \A m, n \in Honest : Compatible(Base(m), Base(n))

CertifiedChain == \A a, b \in CCPairs : Compatible(Succ(a.rec), Succ(b.rec))

FinalRecordsCertified == \A m \in Honest : \A r \in FinalRecs(m) : HasCC(r)

(* Lemma steps of Appendix D, 'One record per state'.                     *)

(* Within one view, at most one record of a state is certified.           *)
OnePreparePerView ==
    \A a, b \in PCPairs :
        (a.rec.pred = b.rec.pred /\ a.view = b.view) => a.rec = b.rec

(* Once r has a fresh commit certificate in view v, no view after v       *)
(* certifies another record of the state.                                 *)
NoConflictingPrepareAfterCommit ==
    \A a \in FreshCCPairs, b \in PCPairs :
        (b.rec.pred = a.rec.pred /\ b.view > a.view) => b.rec = a.rec

(* The same for every commit certificate. EXPECTED TO FAIL: CommitAgain   *)
(* lets the server assemble a commit certificate for an already final     *)
(* record from a prepare certificate of an early view, below a conflicting *)
(* prepare certificate. See the README.                                   *)
NoConflictingPrepareAfterAnyCommit ==
    \A a \in CCPairs, b \in PCPairs :
        (b.rec.pred = a.rec.pred /\ b.view > a.view) => b.rec = a.rec

(* A lock is always backed by a prepare certificate from its view.        *)
LocksArePrepared == \A m \in Honest : Locked(m) => PC(LockRec(m), lockView[m])

-----------------------------------------------------------------------------
(* Action properties (checked by TLC on every step).                      *)

(* m gives up the record it is locked on in this step (rollback(), or     *)
(* catch_up from another record's commit certificate).                    *)
Dropped(m) == Locked(m) /\ ~IsPrefix(hist[m], hist'[m])

(* 4 (literal). A member never rolls back from a record that has a commit *)
(* certificate. EXPECTED TO FAIL with three views: see the README.        *)
NoRollbackFromCertified ==
    [][\A m \in Honest : Dropped(m) => ~HasCC(LockRec(m))]_vars

(* 4 (as proved). A member never rolls back from a record that has a      *)
(* fresh commit certificate from a view at or before its lock view.       *)
NoRollbackFromLockCertified ==
    [][\A m \in Honest :
         Dropped(m) => \A v \in 0..lockView[m] : ~FreshCC(LockRec(m), v)]_vars

(* A final state is never undone, so no member undoes a record it opened. *)
FinalNeverUndone == [][\A m \in Honest : IsPrefix(Base(m), hist'[m])]_vars

(* Views of a state never decrease, except on moving to the next state.   *)
ViewsMonotone ==
    [][\A m \in Honest : Base(m) = Base(m)' => view[m] <= view'[m]]_vars

=============================================================================
