-------------------------- MODULE PaceTwoPhaseLive --------------------------
(***************************************************************************)
(* Optional liveness check for the two-phase vote: after a period in      *)
(* which the server is fully malicious (any step of PaceTwoPhase!Next),   *)
(* the server becomes honest and fair, and every honest member then       *)
(* reaches a terminal state with no lock (Appendix B: 'Once delivery is   *)
(* honest, the next view certifies the record of the most recent lock, or *)
(* a new one if no member is locked, and members left behind catch up     *)
(* from the commit certificate').                                         *)
(*                                                                         *)
(* The honest server works on each state s in one fresh view: one more    *)
(* than any view used in s. It proposes the record of the honest lock     *)
(* with the highest lock view in s, or any candidate if no member of s is *)
(* locked, relays prepare and commit votes of that view only, and         *)
(* forwards every commit certificate. GST is allowed only while every     *)
(* known state still has a fresh view (behaviours that exhaust MaxView    *)
(* before GST satisfy the property vacuously).                            *)
(*                                                                         *)
(* Do not use SYMMETRY with this module: TLC's liveness checking is not   *)
(* sound under symmetry reduction.                                        *)
(***************************************************************************)
EXTENDS PaceTwoPhase

VARIABLES
    gst,    \* the server is honest from now on
    plan    \* the honest server's choice per state: [state, view, rec]

lvars == <<vars, gst, plan>>

Max(S) == CHOOSE x \in S : \A y \in S : y <= x

KnownStates ==
    {Base(m) : m \in Honest} \cup {x.rec.pred : x \in prepVotes}
        \cup {x.rec.pred : x \in commitVotes}

ViewsUsedAt(s) ==
    {x.view : x \in {y \in prepVotes : y.rec.pred = s}}
        \cup {x.view : x \in {y \in commitVotes : y.rec.pred = s}}
        \cup {view[m] : m \in {n \in Honest : Base(n) = s}}

(* Nothing has happened in s yet: no votes, and every member there is in  *)
(* view 0.                                                                *)
Untouched(s) ==
    /\ \A x \in prepVotes : x.rec.pred # s
    /\ \A y \in commitVotes : y.rec.pred # s
    /\ ViewsUsedAt(s) \subseteq {0}

FreshView(s) == IF Untouched(s) THEN 0 ELSE Max(ViewsUsedAt(s)) + 1

LockedAt(s) == {m \in Honest : Locked(m) /\ Base(m) = s}

Proposals(s) ==
    IF LockedAt(s) = {} THEN RecordsAt(s)
    ELSE {LockRec(m) : m \in {n \in LockedAt(s) :
                                \A k \in LockedAt(s) : lockView[k] <= lockView[n]}}

PlanFor(s) == {p \in plan : p.state = s}

-----------------------------------------------------------------------------
LInit == Init /\ gst = FALSE /\ plan = {}

Malicious == ~gst /\ Next /\ UNCHANGED <<gst, plan>>

GST ==
    /\ ~gst
    /\ \A s \in KnownStates : FreshView(s) <= MaxView
    /\ gst' = TRUE
    /\ UNCHANGED <<vars, plan>>

MakePlan(s) ==
    /\ gst
    /\ RecordsAt(s) # {}
    /\ PlanFor(s) = {}
    /\ FreshView(s) <= MaxView
    /\ \E r \in Proposals(s) :
         plan' = plan \cup {[state |-> s, view |-> FreshView(s), rec |-> r]}
    /\ UNCHANGED <<vars, gst>>

PlanSome == \E m \in Honest : MakePlan(Base(m))

HPrepare(m) ==
    /\ gst
    /\ \E p \in PlanFor(Base(m)) : Prepare(m, p.rec, p.view)
    /\ UNCHANGED <<gst, plan>>

HCommit(m) ==
    /\ gst
    /\ \E p \in PlanFor(Base(m)) : Commit(m, p.rec, p.view)
    /\ UNCHANGED <<gst, plan>>

HFinalize(m) == gst /\ Finalize(m) /\ UNCHANGED <<gst, plan>>

HCatchUp(m) ==
    /\ gst
    /\ \E r \in RecordsAt(Base(m)) : CatchUp(m, r)
    /\ UNCHANGED <<gst, plan>>

LNext ==
    \/ Malicious
    \/ GST
    \/ PlanSome
    \/ \E m \in Honest : HPrepare(m) \/ HCommit(m) \/ HFinalize(m) \/ HCatchUp(m)

Fairness ==
    /\ WF_lvars(PlanSome)
    /\ \A m \in Honest :
         /\ WF_lvars(HPrepare(m))
         /\ WF_lvars(HCommit(m))
         /\ WF_lvars(HFinalize(m))
         /\ WF_lvars(HCatchUp(m))

LiveSpec == LInit /\ [][LNext]_lvars /\ Fairness

-----------------------------------------------------------------------------
Done(m) == ~Locked(m) /\ RecordsAt(hist[m]) = {}

(* Once the server is honest, every honest member eventually finishes.    *)
Liveness == gst ~> (\A m \in Honest : Done(m))

=============================================================================
