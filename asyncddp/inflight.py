"""Event-driven, distinct-client buffers for functional FL experiments.

One job per client may be outstanding. A job keeps its fetched model and
completion time across other clients' releases. Completed jobs wait for their
buffer to be processed before those clients fetch again. This models local
computation, not encryption, collection labels, or network coordination.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class ClientJob:
    client_id: int
    sequence: int
    model_version: int
    model_params: torch.Tensor
    started_at: float
    completed_at: float
    inclusion_uniform: float  # private analysis only, never public metadata

    @property
    def upload_id(self) -> tuple[int, int]:
        """Unique functional-simulation ID, not a cryptographic upload ID."""
        return self.client_id, self.sequence


@dataclass(frozen=True)
class BufferAdmission:
    """Observed completions and public admission decisions, before any opening."""

    candidates: tuple[ClientJob, ...]
    allowed: tuple[bool, ...]
    started_at: float
    first_full_time: float
    wait_limit: float
    fallback_count: int
    stop_reason: str


@dataclass(frozen=True)
class CompletedBuffer:
    jobs: tuple[ClientJob, ...]
    elapsed: float
    completed_at: float
    deadline_reached: bool = False
    admission: BufferAdmission | None = None


class InFlightScheduler:
    """Keep unfinished jobs while the first K distinct completions are used.

    Trace rows index a client's job sequence, not aggregation rounds. Coins
    belong to jobs too, so waiting cannot redraw a job's inclusion coin.
    ``finish_buffer`` must follow each ``next_buffer`` (also for discarded
    buffers). It restarts only clients still eligible, from the latest model.
    """

    def __init__(
        self,
        initial_params: torch.Tensor,
        buffer_size: int,
        durations: np.ndarray,
        inclusion_uniforms: np.ndarray,
        eligible: Callable[[int], bool] = lambda _cid: True,
        *,
        completion_time: Callable[[int, float, float], float] | None = None,
    ) -> None:
        durations = np.asarray(durations, dtype=float)
        uniforms = np.asarray(inclusion_uniforms, dtype=float)
        if (durations.ndim != 2 or not durations.size
                or durations.shape != uniforms.shape
                or not np.isfinite(durations).all() or np.any(durations <= 0)
                or not np.isfinite(uniforms).all()
                or np.any((uniforms < 0) | (uniforms >= 1))):
            raise ValueError("job traces require positive finite durations and coins in [0,1)")
        if (type(buffer_size) is not int
                or not 1 <= buffer_size <= durations.shape[1]):
            raise ValueError("buffer_size must be between one and the client population")
        self.buffer_size = buffer_size
        self.now = 0.0
        self.jobs_started = 0
        self.jobs_completed = 0
        self.jobs_cancelled = 0
        self._durations = durations.copy()
        self._uniforms = uniforms.copy()
        self._completion_time = completion_time
        self._sequence = [0] * durations.shape[1]
        self._queue: list[tuple[float, int, ClientJob]] = []
        self._pending: tuple[ClientJob, ...] | None = None
        self._discarded_pending: tuple[ClientJob, ...] = ()
        self._version = 0
        # One immutable-by-convention snapshot per fetched model version,
        # shared by jobs, rather than one p-dimensional clone per client.
        self._params = initial_params.detach().clone()
        for cid in range(durations.shape[1]):
            if eligible(cid):
                self._start(cid)

    def _start(self, cid: int) -> None:
        sequence = self._sequence[cid]
        if sequence >= self._durations.shape[0]:
            raise ValueError("job trace exhausted; include one row per possible client job")
        duration = float(self._durations[sequence, cid])
        completion = (self.now + duration if self._completion_time is None
                      else self._completion_time(cid, self.now, duration))
        if not math.isfinite(completion) or completion <= self.now:
            raise ValueError("job duration cannot advance the simulated clock")
        job = ClientJob(
            cid, sequence, self._version, self._params, self.now, completion,
            float(self._uniforms[sequence, cid]),
        )
        heapq.heappush(self._queue, (completion, cid, job))
        self._sequence[cid] += 1
        self.jobs_started += 1

    @property
    def outstanding_jobs(self) -> tuple[ClientJob, ...]:
        """Read-only snapshot for accounting unfinished work at experiment end."""
        return tuple(item[2] for item in sorted(self._queue))

    def next_buffer(
        self,
        eligible: Callable[[int], bool] = lambda _cid: True,
        *,
        deadline: float | None = None,
    ) -> CompletedBuffer:
        if self._pending is not None:
            raise RuntimeError("finish_buffer must process the preceding buffer first")
        if deadline is not None and (not math.isfinite(deadline) or deadline < self.now):
            raise ValueError("deadline must be finite and no earlier than the current time")
        previous = self.now
        jobs: list[ClientJob] = []
        deadline_reached = False
        while self._queue and len(jobs) < self.buffer_size:
            completion, cid, job = self._queue[0]
            if not eligible(cid):
                heapq.heappop(self._queue)
                self.jobs_cancelled += 1
                continue
            if deadline is not None and completion > deadline:
                self.now = deadline
                deadline_reached = True
                break
            heapq.heappop(self._queue)
            self.now = completion
            jobs.append(job)
            self.jobs_completed += 1
        self._pending = tuple(jobs)
        return CompletedBuffer(self._pending, self.now - previous, self.now, deadline_reached)

    def next_buffer_with_deferral(
        self,
        admit: Callable[[int], bool],
        eligible: Callable[[int], bool] = lambda _cid: True,
        *,
        extra_wait_fraction: float = 1.0,
    ) -> CompletedBuffer:
        """Replace target-expensive uploads using a bounded completion window.

        Admission receives only a client ID, never an update or inclusion coin.
        After the first K eligible completions, inspect at most K additional
        completions and wait at most ``extra_wait_fraction`` times the initial
        fill duration. If fewer than K pass, fill from the earliest rejected
        candidates. Actual privacy-cap checks still precede opening.

        Unused candidates are completed, discarded work. They restart with
        fresh upload IDs only when ``finish_buffer`` processes this round.
        No completed upload is carried to a new collection.
        """
        if self._pending is not None:
            raise RuntimeError("finish_buffer must process the preceding buffer first")
        if (isinstance(extra_wait_fraction, bool)
                or not isinstance(extra_wait_fraction, (int, float))
                or not math.isfinite(extra_wait_fraction) or extra_wait_fraction < 0):
            raise ValueError("extra wait fraction must be finite and nonnegative")
        previous = self.now
        candidates, flags = [], []
        first_full_time = wait_limit = None
        reason = "queue_empty"
        good_count = 0
        while self._queue:
            if good_count >= self.buffer_size:
                reason = "target_met"
                break
            if len(candidates) >= 2 * self.buffer_size:
                reason = "candidate_limit"
                break
            completion, cid, job = self._queue[0]
            if not eligible(cid):
                heapq.heappop(self._queue)
                self.jobs_cancelled += 1
                continue
            if wait_limit is not None and completion > wait_limit:
                self.now = wait_limit
                reason = "wait_limit"
                break
            allowed = admit(cid)
            if type(allowed) is not bool:
                raise ValueError("admission predicate must return a boolean")
            heapq.heappop(self._queue)
            self.now = completion
            self.jobs_completed += 1
            candidates.append(job)
            flags.append(allowed)
            good_count += allowed
            if len(candidates) == self.buffer_size:
                first_full_time = self.now
                wait_limit = self.now + extra_wait_fraction * (self.now - previous)
                if not math.isfinite(wait_limit):
                    raise ValueError("admission wait limit overflow")
        if good_count >= self.buffer_size:
            reason = "target_met"
        elif len(candidates) >= 2 * self.buffer_size:
            reason = "candidate_limit"
        if len(candidates) < self.buffer_size:
            raise ValueError("deferral needs at least K eligible completions")
        good = [job for job, flag in zip(candidates, flags) if flag]
        bad = [job for job, flag in zip(candidates, flags) if not flag]
        fallback = max(0, self.buffer_size - len(good))
        self._pending = tuple(good + bad[:fallback])
        selected = {job.upload_id for job in self._pending}
        self._discarded_pending = tuple(job for job in candidates if job.upload_id not in selected)
        admission = BufferAdmission(tuple(candidates), tuple(flags), previous,
                                    first_full_time, wait_limit, fallback, reason)
        return CompletedBuffer(self._pending, self.now - previous, self.now, admission=admission)

    def start_idle(self, eligible: Callable[[int], bool]) -> None:
        """Start a job for every eligible client with none in flight."""
        if self._pending is not None:
            raise RuntimeError("finish_buffer must process the preceding buffer first")
        busy = {item[2].client_id for item in self._queue}
        for cid in range(self._durations.shape[1]):
            if cid not in busy and eligible(cid):
                self._start(cid)

    def finish_buffer(
        self,
        model_params: torch.Tensor,
        model_version: int,
        eligible: Callable[[int], bool] = lambda _cid: True,
        *,
        restart: bool = True,
    ) -> None:
        if self._pending is None:
            raise RuntimeError("there is no completed buffer to process")
        if type(model_version) is not int or model_version not in (self._version, self._version + 1):
            raise ValueError("model version must stay fixed or advance by one release")
        if model_version != self._version:
            self._version = model_version
            self._params = model_params.detach().clone()
        pending = self._pending + self._discarded_pending
        self._pending, self._discarded_pending = None, ()
        if restart:
            for job in pending:
                if eligible(job.client_id):
                    self._start(job.client_id)
