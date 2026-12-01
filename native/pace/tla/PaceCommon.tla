----------------------------- MODULE PaceCommon -----------------------------
(***************************************************************************)
(* Constants and operators shared by the two models of the PACE release   *)
(* vote: PaceCoreVote (Section 4.6, the single saved vote) and            *)
(* PaceTwoPhase (Section 4.8, prepare and commit with views and locks).   *)
(*                                                                         *)
(* Abstractions common to both models.                                    *)
(*                                                                         *)
(*  - Cryptography is abstract. A vote is a tuple in a global set, and a  *)
(*    certificate exists as soon as at least Q distinct members have      *)
(*    signed the same message. Only honest members' votes are stored.     *)
(*    The F Byzantine members are not named: they sign every message, so  *)
(*    ByzSigners of their signatures (F in every safety model) join any   *)
(*    certificate. This is the strongest such adversary, since signing    *)
(*    more never removes a behaviour.                                     *)
(*                                                                         *)
(*  - The server is fully malicious. It decides which honest member takes *)
(*    which step and when, so withholding, reordering, delivering to a    *)
(*    subset and replaying an old certificate are all interleavings: a    *)
(*    step that needs a certificate is enabled whenever enough votes      *)
(*    exist, forever after. Proposals are unsigned, so the server may     *)
(*    propose any candidate record of any state in any view.              *)
(*                                                                         *)
(*  - A state dg_t is the sequence of record values released so far.      *)
(*    A record F_t is [pred |-> dg_t, val |-> x]: it binds its            *)
(*    predecessor state (through bd_t in the paper) and its successor is  *)
(*    Succ(r) = Append(pred, val), which every honest member recomputes   *)
(*    identically from its own state.                                     *)
(*                                                                         *)
(*  - The checks a member runs on a record (Section 4.6, 'Before approving *)
(*    it') are abstracted to 'every candidate of the member's state       *)
(*    passes'. This adds honest votes, so it can only add behaviours.     *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, TLC

CONSTANTS
    Honest,      \* the honest members (model values); m = |Honest| + F
    F,           \* f_p, the number of Byzantine members
    Values,      \* candidate release-record values of every state
    Handoffs,    \* candidate handoff-record values of every state (may be {})
    NumStates,   \* states 0 .. NumStates-1 may be released from (T_c)
    ByzSigners   \* Byzantine signatures that join any certificate (F for safety)

M == Cardinality(Honest) + F        \* committee size m
Q == (2 * M) \div 3 + 1             \* q_cert = floor(2m/3) + 1

ASSUME
    /\ F \in Nat
    /\ ByzSigners \in 0..F
    /\ ByzSigners < Q               \* every certificate has an honest signer
    /\ NumStates \in Nat \ {0}
    /\ Values \cap Handoffs = {}
    /\ Values # {}

(* The quorum facts of Appendix B, for f_p + d_p < m/3 with d_p = 0.      *)
(* They are not assumed, so that a configuration may break them on        *)
(* purpose; the README lists which configurations satisfy them.           *)
FactA == 2 * Q - M >= F + 1          \* (a) two certificates share an honest signer
FactB == M - F >= Q                  \* (b) the honest members alone can certify

AllValues == Values \cup Handoffs

-----------------------------------------------------------------------------
(* Sequences and records.                                                 *)

Front(s) == SubSeq(s, 1, Len(s) - 1)
Last(s) == s[Len(s)]
IsPrefix(s, t) == Len(s) <= Len(t) /\ SubSeq(t, 1, Len(s)) = s
Compatible(s, t) == IsPrefix(s, t) \/ IsPrefix(t, s)

Succ(r) == Append(r.pred, r.val)

(* A state releases nothing more once T_c records are committed or once  *)
(* the committee has handed off.                                          *)
Terminal(s) == Len(s) >= NumStates \/ (Len(s) > 0 /\ Last(s) \in Handoffs)

RecordsAt(s) ==
    IF Terminal(s) THEN {} ELSE {[pred |-> s, val |-> x] : x \in AllValues}

(* The records whose successors make up the chain s.                      *)
ChainOf(s) == {[pred |-> SubSeq(s, 1, i - 1), val |-> s[i]] : i \in 1..Len(s)}

IsRecord(r) ==
    /\ DOMAIN r = {"pred", "val"}
    /\ r.val \in AllValues
    /\ Len(r.pred) < NumStates
    /\ \A i \in 1..Len(r.pred) : r.pred[i] \in Values

IsState(s) ==
    /\ Len(s) <= NumStates
    /\ \A i \in 1..Len(s) : s[i] \in (IF i = Len(s) THEN AllValues ELSE Values)

-----------------------------------------------------------------------------
(* Members are interchangeable, and so are release values; handoff values *)
(* are left fixed. No operator uses CHOOSE on these sets, so the symmetry *)
(* is sound for every invariant and action property in the models. It    *)
(* must not be used when checking the liveness property.                  *)
Symmetry == Permutations(Honest) \cup Permutations(Values)

=============================================================================
