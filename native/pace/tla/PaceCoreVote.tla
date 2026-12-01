---------------------------- MODULE PaceCoreVote ----------------------------
(***************************************************************************)
(* The core's single saved vote (paper Section 4.6, 'Charge before        *)
(* opening (R4)' and 'Opening'), with catch-up (Section 4.8) so that a    *)
(* member that voted for another record can follow the committed one.    *)
(*                                                                         *)
(* A member votes for at most one record per state. Before voting it      *)
(* atomically saves the successor state. q_cert votes on one record form  *)
(* its commit certificate. A member sends an opening response only after  *)
(* verifying a commit certificate, and moves to the next state only once  *)
(* it has verified one (Appendix D, 'One history').                       *)
(***************************************************************************)
EXTENDS PaceCommon

VARIABLES
    hist,     \* hist[m]: the state m has saved (values of its records, in order)
    pending,  \* pending[m]: m saved and voted for Last(hist[m]) and has not yet
              \*   verified a commit certificate for it
    votes,    \* every vote an honest member signed: [mem, rec, saved]; saved
              \*   records whether the member held the successor when signing
    opened    \* release records for which an honest member sent an opening response

vars == <<hist, pending, votes, opened>>

(* The last state m knows to be final: the one it votes in.               *)
Base(m) == IF pending[m] THEN Front(hist[m]) ELSE hist[m]

(* The record m voted for and is waiting on (only when pending[m]).       *)
PendingRec(m) == [pred |-> Front(hist[m]), val |-> Last(hist[m])]

FinalRecs(m) == ChainOf(Base(m))

Signers(r) == {x.mem : x \in {y \in votes : y.rec = r}}
SavedSigners(r) == {x.mem : x \in {y \in votes : y.rec = r /\ y.saved}}

(* A commit certificate for r can be assembled.                           *)
CC(r) == Cardinality(Signers(r)) + ByzSigners >= Q

-----------------------------------------------------------------------------
Init ==
    /\ hist = [m \in Honest |-> <<>>]
    /\ pending = [m \in Honest |-> FALSE]
    /\ votes = {}
    /\ opened = {}

(* Eq. (commit-vote): save the successor state, then sign. At most one   *)
(* vote per state: a member votes only while nothing is pending, and it   *)
(* leaves the state only by verifying a commit certificate.               *)
Vote(m, r) ==
    /\ ~pending[m]
    /\ r \in RecordsAt(hist[m])
    /\ hist' = [hist EXCEPT ![m] = Succ(r)]
    /\ pending' = [pending EXCEPT ![m] = TRUE]
    /\ votes' = votes \cup
         {[mem |-> m, rec |-> r, saved |-> IsPrefix(Succ(r), hist'[m])]}
    /\ UNCHANGED opened

(* m verifies a commit certificate for the record it voted for.           *)
Finalize(m) ==
    /\ pending[m]
    /\ CC(PendingRec(m))
    /\ pending' = [pending EXCEPT ![m] = FALSE]
    /\ UNCHANGED <<hist, votes, opened>>

(* 'Opening': only after verifying a commit certificate for a record it   *)
(* has saved. Opening the pending record also makes it final.             *)
Open(m, r) ==
    /\ r \in ChainOf(hist[m])
    /\ r.val \in Values
    /\ CC(r)
    /\ opened' = opened \cup {r}
    /\ pending' = IF pending[m] /\ PendingRec(m) = r
                    THEN [pending EXCEPT ![m] = FALSE] ELSE pending
    /\ UNCHANGED <<hist, votes>>

(* Catch-up (Section 4.8) and Appendix D, 'One record per state': a       *)
(* member that was silent, or voted for another record of its state,      *)
(* adopts a record with a commit certificate and leaves its own vote.     *)
CatchUp(m, r) ==
    /\ r \in RecordsAt(Base(m))
    /\ ~(pending[m] /\ PendingRec(m) = r)
    /\ CC(r)
    /\ hist' = [hist EXCEPT ![m] = Succ(r)]
    /\ pending' = [pending EXCEPT ![m] = FALSE]
    /\ UNCHANGED <<votes, opened>>

Next ==
    \E m \in Honest :
        \/ \E r \in RecordsAt(hist[m]) : Vote(m, r)
        \/ Finalize(m)
        \/ \E r \in ChainOf(hist[m]) : Open(m, r)
        \/ \E r \in RecordsAt(Base(m)) : CatchUp(m, r)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants. The numbers refer to the properties in the README.         *)

TypeOK ==
    /\ \A m \in Honest : IsState(hist[m]) /\ pending[m] \in BOOLEAN
    /\ \A m \in Honest : pending[m] => Len(hist[m]) > 0
    /\ \A x \in votes : x.mem \in Honest /\ IsRecord(x.rec) /\ x.saved \in BOOLEAN
    /\ \A r \in opened : IsRecord(r)

(* The records with a commit certificate. Every certificate has an honest *)
(* signer (ByzSigners < Q), so collecting them from stored votes finds    *)
(* every certificate.                                                     *)
Certified == {x.rec : x \in {y \in votes : CC(y.rec)}}

(* 1. At most one record per state ever gets a commit certificate.       *)
OneRecordPerState == \A a, b \in Certified : a.pred = b.pred => a = b

(* 2a. No honest opening response without a commit certificate.           *)
OpenedHaveCert == \A r \in opened : CC(r)

(* 2b. Every commit certificate has at least q_cert - f_p honest signers  *)
(* that had saved the record's successor before signing.                  *)
CertsHaveSavedSigners == \A r \in Certified : Cardinality(SavedSigners(r)) >= Q - F

(* 2c. Stronger: every honest signer of a certified record still holds    *)
(* its successor, now and forever (none returns to the old state).        *)
CertSignersKeepUpdate ==
    \A x \in votes : x.rec \in Certified => IsPrefix(Succ(x.rec), hist[x.mem])

(* 3. One chain: the final states of all honest members are prefixes of   *)
(* one sequence, so no two members are final on different records of one *)
(* state. Also, the certified records themselves form one chain.          *)
OneChain == \A m, n \in Honest : Compatible(Base(m), Base(n))

CertifiedChain == \A a, b \in Certified : Compatible(Succ(a), Succ(b))

(* A member is final only on certified records (so it may open them).     *)
FinalRecordsCertified == \A m \in Honest : \A r \in FinalRecs(m) : CC(r)

-----------------------------------------------------------------------------
(* Action properties (checked by TLC on every step).                      *)

(* m discards the successor it saved for its pending vote in this step.   *)
Dropped(m) == pending[m] /\ ~IsPrefix(hist[m], hist'[m])

(* 4. A member never rolls back from a record that has a commit           *)
(* certificate.                                                           *)
NoRollbackFromCertified ==
    [][\A m \in Honest : Dropped(m) => ~CC(PendingRec(m))]_vars

(* A final state is never undone, so no member undoes a record it opened. *)
FinalNeverUndone == [][\A m \in Honest : IsPrefix(Base(m), hist'[m])]_vars

=============================================================================
