"""Response-time replay for the signed local-process committee prototype.

The measured baseline is the time from a phase request dispatch to each
worker's response arriving at the local coordinator. A scenario adds a
round-trip relay delay, member-persistent slowness, per-response jitter,
rare long-tail events, and round-persistent unavailability. The model runs
in virtual time; it does not delay or modify cryptographic protocol messages.

Only operational completion is estimated. A malicious server can always
withhold a release, so this module makes no denial-of-service guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np


PHASES = ("noise", "prepare", "commit", "open")


@dataclass(frozen=True)
class LatencyScenario:
    """Explicit sensitivity assumptions, not measured deployment parameters."""

    median_round_trip_ms: float = 20.0
    round_trip_log_sigma: float = 0.40
    member_log_sigma: float = 0.25
    shared_log_sigma: float = 0.15
    long_tail_probability: float = 0.02
    long_tail_factor: float = 8.0
    offline_probability: float = 0.03
    shared_outage_probability: float = 0.0

    def __post_init__(self) -> None:
        for name in ("median_round_trip_ms", "round_trip_log_sigma",
                     "member_log_sigma", "shared_log_sigma"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.long_tail_factor) or self.long_tail_factor < 1:
            raise ValueError("long_tail_factor must be finite and at least one")
        for name in ("long_tail_probability", "offline_probability",
                     "shared_outage_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")


@dataclass(frozen=True)
class BaselineRound:
    """One measured successful run of the signed prototype."""

    arrivals_ms: Mapping[str, Mapping[int, float]]
    post_upload_ms: float

    def __post_init__(self) -> None:
        ids = None
        for phase in PHASES:
            arrivals = self.arrivals_ms.get(phase)
            if not arrivals:
                raise ValueError(f"missing measured arrivals for {phase}")
            if any(not math.isfinite(value) or value < 0 for value in arrivals.values()):
                raise ValueError("baseline response times must be finite and nonnegative")
            ids_here = set(arrivals)
            if ids is not None and ids_here != ids:
                raise ValueError("all phases must measure the same responder set")
            ids = ids_here
        if not math.isfinite(self.post_upload_ms) or self.post_upload_ms < 0:
            raise ValueError("post-upload time must be finite and nonnegative")

    @property
    def member_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.arrivals_ms[PHASES[0]]))

    @property
    def local_residual_ms(self) -> float:
        # Serial local work outside the four measured response waits.
        return max(0.0, self.post_upload_ms - sum(
            max(self.arrivals_ms[phase].values()) for phase in PHASES
        ))


@dataclass(frozen=True)
class AttemptTrace:
    """All response times fixed before trying different stage deadlines."""

    offline_members: frozenset[int]
    response_ms: Mapping[str, Mapping[int, float]]
    local_residual_ms: float


@dataclass(frozen=True)
class DeadlineOutcome:
    completed: bool
    reason: str
    completion_ms: float | None
    responding_members: int


def sample_attempt(
    baseline: BaselineRound,
    scenario: LatencyScenario,
    rng: np.random.Generator,
) -> AttemptTrace:
    """Add one persistent availability draw and correlated response delays."""
    ids = baseline.member_ids
    if rng.random() < scenario.shared_outage_probability:
        offline = frozenset(ids)
    else:
        offline = frozenset(
            member_id for member_id in ids
            if rng.random() < scenario.offline_probability
        )
    common = float(rng.lognormal(0.0, scenario.shared_log_sigma))
    member_factor = {
        member_id: float(rng.lognormal(0.0, scenario.member_log_sigma))
        for member_id in ids
    }
    response_ms: dict[str, dict[int, float]] = {}
    for phase in PHASES:
        response_ms[phase] = {}
        for member_id in ids:
            if member_id in offline:
                continue
            jitter = float(rng.lognormal(0.0, scenario.round_trip_log_sigma))
            tail = (scenario.long_tail_factor
                    if rng.random() < scenario.long_tail_probability else 1.0)
            added_ms = (scenario.median_round_trip_ms * common
                        * member_factor[member_id] * jitter * tail)
            response_ms[phase][member_id] = (
                baseline.arrivals_ms[phase][member_id] + added_ms
            )
    return AttemptTrace(offline, response_ms, baseline.local_residual_ms)


def evaluate_deadline(
    trace: AttemptTrace,
    *,
    committee_size: int,
    corrupt_bound: int,
    dropout_allowance: int,
    stage_timeout_ms: float,
) -> DeadlineOutcome:
    """Replay the prototype's fixed responder set and per-stage timeout.

    Members known offline before the round are excluded. Everyone else is
    fixed in the certified responder set; a late response in any subsequent
    phase aborts rather than silently switching that set. This matches the
    present local prototype, not a proposed dynamic-membership protocol.
    """
    m, f, d = committee_size, corrupt_bound, dropout_allowance
    if m < 3 or f < 0 or d < 0 or 3 * (f + d) >= m:
        raise ValueError("require m>=3, f,d>=0, and 3(f+d)<m")
    if not math.isfinite(stage_timeout_ms) or stage_timeout_ms <= 0:
        raise ValueError("stage timeout must be finite and positive")
    all_ids = set(range(m))
    if not trace.offline_members <= all_ids:
        raise ValueError("trace has unknown member IDs")
    online = all_ids - trace.offline_members
    required = max(m - d, (2 * m) // 3 + 1)
    if len(online) < required:
        return DeadlineOutcome(False, "insufficient responding members", None, len(online))
    elapsed = trace.local_residual_ms
    for phase in PHASES:
        phase_times = trace.response_ms.get(phase, {})
        if not online <= phase_times.keys():
            raise ValueError(f"trace lacks {phase} responses from online members")
        longest = max(phase_times[member_id] for member_id in online)
        if longest > stage_timeout_ms:
            return DeadlineOutcome(False, f"{phase} timeout", None, len(online))
        elapsed += longest
    return DeadlineOutcome(True, "completed", elapsed, len(online))
