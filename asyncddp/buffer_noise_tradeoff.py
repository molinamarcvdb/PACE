"""Bounded buffer-wide noise planning with an enforced fixed-order RDP cap.

Experiment-only policy: shares fixed at upload time are compared with a
committee that can reserve budget for future appearances. The public planning
forecast is a heuristic; every actual charge is separately checked. A single
Renyi order is chosen from the initial public calibration and never changes.
"""
from __future__ import annotations

import math

import numpy as np

from .privacy import DistributedGDPBudget


class BoundedBufferBudget(DistributedGDPBudget):
    def __init__(self, *, max_noise_ratio: float, **kwargs):
        if not math.isfinite(max_noise_ratio) or max_noise_ratio < 1:
            raise ValueError("maximum noise ratio must be finite and at least one")
        super().__init__(**kwargs)
        if (self.policy != "fixed" or not self.use_rdp_safety
                or self.enforce_privacy_cap is not True or self.subsample_mode != "poisson"
                or self.buffer_size is None or self.retirement_threshold_frac != 0):
            raise ValueError("bounded buffer planning requires fixed capped Poisson RDP calibration")
        self.max_noise_ratio = max_noise_ratio
        self.baseline_mu_sq = self._fixed_mu_sq
        baseline_curve = self._rdp_round(math.sqrt(self.baseline_mu_sq), self.subsampling_rate)
        planned = self.n_rounds * self.buffer_size / self.n_clients
        conversion = lambda a: math.log(1 / self.target_delta) / (a - 1)
        self.reference_alpha = min(baseline_curve,
                                   key=lambda a: planned * baseline_curve[a] + conversion(a))
        self._conversion = conversion(self.reference_alpha)
        self._rho_limit = self.target_epsilon - self._conversion
        if self._rho_limit <= 0:
            raise ValueError("chosen fixed order cannot certify a positive RDP budget")
        ratios = np.linspace(1., max_noise_ratio, 129) if max_noise_ratio > 1 else np.ones(1)
        self._mu_sq_grid = self.baseline_mu_sq / ratios**2
        self._cost_grid = np.asarray([
            self._rdp_round(math.sqrt(float(mu)), self.subsampling_rate)[self.reference_alpha]
            for mu in self._mu_sq_grid])
        if np.any(np.diff(self._cost_grid) > 1e-12):
            raise AssertionError("more noise must not increase per-round RDP")

    def _remaining(self, client_id: int) -> float:
        return self._rho_limit - self.rdp_spent[client_id][self.reference_alpha]

    def is_retired(self, client_id: int) -> bool:
        # Check the next admissible charge, not only whether epsilon is already
        # at its cap. No client starts another job if even maximum noise fails.
        return self._remaining(client_id) < self._cost_grid[-1]

    def get_round_params(self, buffer, current_round, q_override=None):
        q = self.subsampling_rate if q_override is None else q_override
        if q != self.subsampling_rate:
            raise ValueError("this controlled experiment keeps q fixed")
        if len(set(buffer)) != len(buffer):
            raise ValueError("buffer must contain distinct clients")
        active = [c for c in buffer if not self.is_retired(c)]
        retired = [c for c in buffer if self.is_retired(c)]
        if not active:
            return 0., math.inf, [], retired
        index = 0
        if self.max_noise_ratio > 1:
            # Only previous public charges enter the forecast. No true latency
            # rates, future arrivals, inclusion coins or model updates are used.
            prior_weight = 5.
            rates = (np.asarray([self.times_selected[c] for c in active])
                     + prior_weight * self.buffer_size / self.n_clients) / (current_round + prior_weight)
            repeats = np.maximum(1., np.ceil(rates * max(self.n_rounds - current_round, 1)))
            allowance = min(self._remaining(c) / count for c, count in zip(active, repeats))
            feasible = np.flatnonzero(self._cost_grid <= allowance)
            # A bad forecast never forces a retirement: use the noise ceiling
            # and still apply the actual one-step cap below.
            index = int(feasible[0]) if len(feasible) else len(self._cost_grid) - 1
        mu_sq = float(self._mu_sq_grid[index])
        cost = float(self._cost_grid[index])
        if any(cost > self._remaining(c) for c in active):
            raise AssertionError("proposed charge exceeds a client's fixed-order budget")
        total_scale_sq = (self.num_levels * q)**2 / mu_sq
        return mu_sq, total_scale_sq / len(active), active, retired

    def record_round(self, active_buffer, mu_sq_round, current_round, q_override=None):
        if len(set(active_buffer)) != len(active_buffer):
            raise ValueError("a release cannot charge one client twice")
        if not math.isfinite(mu_sq_round) or mu_sq_round <= 0:
            raise ValueError("a release requires finite positive noise calibration")
        ratio = math.sqrt(self.baseline_mu_sq / mu_sq_round) if mu_sq_round > 0 else math.inf
        if not 1 - 1e-12 <= ratio <= self.max_noise_ratio + 1e-12:
            raise ValueError("noise is outside the predeclared experiment limits")
        q = self.subsampling_rate if q_override is None else q_override
        if q != self.subsampling_rate:
            raise ValueError("this controlled experiment keeps q fixed")
        cost = self._rdp_round(math.sqrt(mu_sq_round), q)[self.reference_alpha]
        if any(cost > self._remaining(c) for c in active_buffer):
            raise ValueError("refusing an over-budget charge before modifying any ledger")
        super().record_round(active_buffer, mu_sq_round, current_round, q_override=q)

    def get_client_epsilon_rdp(self, client_id):
        if self.times_selected[client_id] == 0:
            return 0.
        return self.rdp_spent[client_id][self.reference_alpha] + self._conversion

    def experiment_profile(self):
        return {"policy": "fixed" if self.max_noise_ratio == 1 else "bounded_buffer_reserve",
                "max_noise_ratio": self.max_noise_ratio, "fixed_alpha": self.reference_alpha,
                "rho_limit": self._rho_limit, "planning_prior_weight": 5,
                "noise_grid_points": len(self._cost_grid),
                "baseline_mu_sq": self.baseline_mu_sq,
                "retired_at_stop": [c for c in range(self.n_clients) if self.is_retired(c)],
                "forecast_inputs": "public previous charge counts and remaining release horizon",
                "retirement": "before another job if maximum permitted noise cannot fit its charge"}
