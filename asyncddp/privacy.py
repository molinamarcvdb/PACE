"""Privacy accountants: zCDP (system-level & per-client) and adaptive GDP.

Implements the accounting from Bun & Dwork (2016) for concentrated DP,
with the conversion to (ε,δ)-DP from Balle et al. (2020).

Also re-exports DP-FTRL tree accounting functions for the dpftrl_async mode.

The adaptive GDP accountant (AdaptiveGDPBudget) gives each client a personal
μ²-budget and calibrates per-round noise based on observed participation rate.
GDP composition is tight for Gaussian mechanisms (Dong, Roth & Su, 2019).

The key insight this module exposes: standard accounting assumes uniform
client selection (each client participates with prob k/n). In async FL
the selection is biased toward fast clients, so per-client guarantees diverge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy.optimize import brentq
from scipy.stats import norm as _norm

# Re-export tree accounting for DP-FTRL mode
from .tree_accounting import (  # noqa: F401
    calibrate_noise_multiplier,
    compute_tree_epsilon,
    compute_tree_zcdp,
    max_tree_sensitivity_square_sum,
)
from .rdp_accounting import (
    DEFAULT_ALPHA_ORDERS,
    committee_lattice_rdp_for_round,
    compose_rdp,
    find_constant_committee_lattice_mu_t,
    find_constant_schedule_mu_t,
    rdp_for_round,
    rdp_to_eps,
    subsampled_gaussian_rdp,
    zero_rdp,
)
from . import pld_accounting as _pld


# ---------------------------------------------------------------------------
# zCDP ↔ (ε,δ)-DP conversions
# ---------------------------------------------------------------------------


def zcdp_to_approx_dp(rho: float, delta: float) -> float:
    """Convert ρ-zCDP to (ε,δ)-DP.

    ε = ρ + 2√(ρ · ln(1/δ))   (Proposition 3, Bun & Dwork 2016)
    """
    if rho <= 0:
        return 0.0
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def approx_dp_to_zcdp(epsilon: float, delta: float) -> float:
    """Invert zcdp_to_approx_dp: find ρ such that ε = ρ + 2√(ρ·ln(1/δ)).

    Solve: ρ + 2√(ρ·c) = ε  where c = ln(1/δ).
    Let u = √ρ: u² + 2u√c - ε = 0  ⟹  u = -√c + √(c + ε).
    Then ρ = u².
    """
    c = math.log(1.0 / delta)
    u = -math.sqrt(c) + math.sqrt(c + epsilon)
    return u * u


def calibrate_sigma_local(
    sensitivity: float,
    target_rho_per_round: float,
    n_expected: int,
) -> float:
    """Compute per-client local σ² for the discrete Gaussian.

    The σ² returned is in *integer units*: it is consumed by add_noise,
    which samples DGauss(σ²) integer noise that is then added to the
    quantized (integer-valued) update. Callers must therefore pass the
    integer-space sensitivity, i.e. `num_levels` (the L2 bound on the
    scaled+clipped update), NOT `clip_norm`. Passing clip_norm under-noises
    the mechanism by (num_levels/clip_norm)² and breaks the privacy claim.

    For the mechanism to satisfy ρ-zCDP per round:
        ρ = sensitivity² / (2 · k · σ_local²)
    ⟹  σ_local² = sensitivity² / (2 · ρ · k)

    Args:
        sensitivity: Integer-space L2 sensitivity (= num_levels).
        target_rho_per_round: Desired ρ-zCDP budget per round.
        n_expected: Number of participating clients k per round.

    Returns:
        σ_local² (variance, not std dev) in integer units.
    """
    return sensitivity**2 / (2.0 * target_rho_per_round * n_expected)


# ---------------------------------------------------------------------------
# System-level budget tracker
# ---------------------------------------------------------------------------


@dataclass
class PrivacyBudget:
    """Tracks cumulative ρ-zCDP across rounds (system-level)."""

    rho_per_round: float = 0.0
    cumulative_rho: float = 0.0
    rounds_consumed: int = 0

    def consume_round(self) -> None:
        """Record one round of composition."""
        self.cumulative_rho += self.rho_per_round
        self.rounds_consumed += 1

    def current_epsilon(self, delta: float) -> float:
        """Current (ε,δ)-DP guarantee."""
        return zcdp_to_approx_dp(self.cumulative_rho, delta)

    @classmethod
    def from_target(
        cls,
        target_epsilon: float,
        target_delta: float,
        n_rounds: int,
    ) -> "PrivacyBudget":
        """Create a budget that spends ε evenly over n_rounds.

        Total ρ = approx_dp_to_zcdp(ε, δ), split equally per round.
        """
        total_rho = approx_dp_to_zcdp(target_epsilon, target_delta)
        rho_per_round = total_rho / n_rounds
        return cls(rho_per_round=rho_per_round)


# ---------------------------------------------------------------------------
# Per-client privacy ledger  (this is what breaks in async)
# ---------------------------------------------------------------------------


@dataclass
class ClientPrivacyLedger:
    """Tracks per-client participation and true privacy cost.

    Standard accounting assumes each client participates in T·(k/n) rounds.
    This ledger records *actual* participation to reveal the gap.
    """

    n_clients: int
    rho_per_round: float
    # rounds_participated[i] = number of rounds client i was selected
    rounds_participated: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.rounds_participated:
            self.rounds_participated = [0] * self.n_clients

    def record_round(self, selected_clients: list[int]) -> None:
        """Record which clients participated this round."""
        for cid in selected_clients:
            self.rounds_participated[cid] += 1

    def get_client_rho(self, client_id: int) -> float:
        """True cumulative ρ for a specific client."""
        return self.rounds_participated[client_id] * self.rho_per_round

    def get_per_client_epsilon(self, delta: float) -> dict[int, float]:
        """Compute true per-client ε for every client.

        Returns:
            Dict mapping client_id → true (ε,δ)-DP guarantee.
        """
        return {
            cid: zcdp_to_approx_dp(
                self.rounds_participated[cid] * self.rho_per_round, delta
            )
            for cid in range(self.n_clients)
        }

    def get_assumed_epsilon(
        self,
        total_rounds: int,
        k: int,
        n: int,
        delta: float,
    ) -> float:
        """ε that standard (uniform) accounting would claim for ALL clients.

        Assumes each client participates in T·(k/n) rounds on expectation.
        """
        expected_rounds = total_rounds * k / n
        assumed_rho = expected_rounds * self.rho_per_round
        return zcdp_to_approx_dp(assumed_rho, delta)


# ---------------------------------------------------------------------------
# GDP (Gaussian DP) conversions — Dong, Roth & Su (2019)
# ---------------------------------------------------------------------------


def gdp_eps_to_mu(epsilon: float, delta: float) -> float:
    """Find μ such that μ-GDP implies (ε, δ)-DP.

    The GDP trade-off gives:
        δ = Φ(-ε/μ + μ/2) - e^ε · Φ(-ε/μ - μ/2)

    We solve for μ via root-finding.
    """
    if epsilon <= 0 or delta <= 0:
        return 0.0

    def _residual(mu: float) -> float:
        if mu < 1e-12:
            return -delta
        return (
            _norm.cdf(-epsilon / mu + mu / 2)
            - math.exp(epsilon) * _norm.cdf(-epsilon / mu - mu / 2)
            - delta
        )

    # At mu→0 residual→-δ<0; at large mu residual→1-δ>0.
    return brentq(_residual, 1e-12, 500.0)


def gdp_mu_to_eps(mu: float, delta: float) -> float:
    """Convert μ-GDP to (ε, δ)-DP.

    Find ε such that Φ(-ε/μ + μ/2) - e^ε · Φ(-ε/μ - μ/2) = δ.
    """
    if mu < 1e-12:
        return 0.0

    def _residual(eps: float) -> float:
        return (
            _norm.cdf(-eps / mu + mu / 2)
            - math.exp(eps) * _norm.cdf(-eps / mu - mu / 2)
            - delta
        )

    # Upper bound via the loose zCDP-like formula
    eps_upper = mu**2 / 2 + mu * math.sqrt(2.0 * math.log(1.0 / delta)) + 1.0
    # At eps=0 residual>0 (unless mu tiny); at eps_upper residual<0.
    if _residual(0) <= 0:
        return 0.0
    return brentq(_residual, 0.0, eps_upper)


def clt_gdp_mu(sigma: float, q: float, charges: int) -> float:
    """CLT-GDP parameter for ``charges`` identical Poisson-subsampled
    Gaussian rounds (Bu et al.).

    This is an approximation to the composed subsampled mechanism, not a
    finite-round DP certificate. It is therefore available only for a fixed
    public schedule; adaptive buffer-aware ledgers use RDP instead.
    """
    if charges <= 0 or q <= 0.0 or math.isinf(sigma):
        return 0.0
    if sigma <= 0.0:
        return float("inf")
    try:
        return q * math.sqrt(charges * math.expm1(1.0 / sigma**2))
    except OverflowError:
        return float("inf")


def clt_gdp_epsilon(sigma: float, q: float, charges: int, delta: float) -> float:
    """Approximate ``(epsilon, delta)`` cost under the CLT-GDP formula."""
    return gdp_mu_to_eps(clt_gdp_mu(sigma, q, charges), delta)


def find_clt_gdp_sigma(
    charges: int, q: float, target_epsilon: float, delta: float,
    lo: float = 0.5, hi: float = 20.0,
) -> float:
    """Constant base noise multiplier whose CLT-GDP cost reaches target.

    The CLT expression is analytically invertible, which also avoids a
    brittle experiment-specific bisection interval for short, small-q
    schedules. ``lo`` and ``hi`` remain in the signature for compatibility.
    """
    del lo, hi
    if charges <= 0 or q <= 0.0:
        return float("inf")
    target_mu = gdp_eps_to_mu(target_epsilon, delta)
    return 1.0 / math.sqrt(
        math.log1p(target_mu**2 / (q**2 * float(charges)))
    )


# ---------------------------------------------------------------------------
# Adaptive GDP budget — fully adaptive, consume-as-you-go (Policy B)
# ---------------------------------------------------------------------------


@dataclass
class AdaptiveGDPBudget:
    """Fully adaptive per-client GDP budget with rate-adaptive spending.

    Each client receives a personal μ²-budget derived from (ε_target, δ).
    Every time a client participates, it spends μ² proportional to its
    remaining budget divided by expected future participations (Policy B).

    The expected future participations are estimated from the client's
    observed participation rate so far, making this fully adaptive with
    no tiers, no warmup, and no assumptions about the latency distribution.

    GDP composition: μ²_total = Σ μ²_per_round  (linear in μ², sublinear
    in μ since μ = √(μ²_total)), giving tighter accounting than zCDP
    for Gaussian mechanisms.
    """

    n_clients: int
    n_rounds: int
    n_selected: int
    clip_norm: float
    target_epsilon: float
    target_delta: float
    # Integer-space sensitivity for the discrete Gaussian sampler.
    # Clients add DGauss(σ²) noise to the *quantized* update (integers in
    # [-num_levels, num_levels]); the dequantize step multiplies by
    # clip_norm/num_levels, so the noise variance must be calibrated in
    # integer units (sensitivity = num_levels), not float units.
    num_levels: int = 1
    # Subsampling-amplification factor (see DistributedGDPBudget.subsampling_rate).
    subsampling_rate: float = 1.0

    # Per-client state (initialised in __post_init__)
    mu_sq_budget: float = 0.0
    mu_sq_spent: list[float] = field(default_factory=list)
    times_selected: list[int] = field(default_factory=list)
    # Track the σ² actually used each participation for reporting
    sigma_sq_history: list[list[float]] = field(default_factory=list)
    # Per-client trajectory: list of (round, cumulative_epsilon) tuples
    epsilon_trajectory: list[list[tuple[int, float]]] = field(default_factory=list)
    # Per-client prior selection probability from latency rates (set via
    # set_prior_rates after construction). When set, these are used as the
    # rate estimate until enough observations accumulate.
    _prior_rates: list[float] | None = None

    def __post_init__(self) -> None:
        mu = gdp_eps_to_mu(self.target_epsilon, self.target_delta)
        self.mu_sq_budget = mu * mu
        if not self.mu_sq_spent:
            self.mu_sq_spent = [0.0] * self.n_clients
        if not self.times_selected:
            self.times_selected = [0] * self.n_clients
        if not self.sigma_sq_history:
            self.sigma_sq_history = [[] for _ in range(self.n_clients)]
        if not self.epsilon_trajectory:
            self.epsilon_trajectory = [[] for _ in range(self.n_clients)]

    def set_prior_rates(self, latency_rates: list[float] | Any) -> None:
        """Inform the budget of per-client latency rates.

        From these we compute each client's approximate selection probability
        under the "pick k fastest" rule. This replaces the blind k/n fallback
        and lets stragglers spend their budget aggressively from round 1.

        Selection probability for client i ≈ rate_i / Σ rates × k, because
        in each round we sample Exp(1/rate_i) latencies and pick the k smallest.
        Clients with higher rates have stochastically smaller latencies.
        """
        import numpy as _np

        rates = _np.asarray(latency_rates, dtype=float)
        # Approximate selection prob ∝ rate (exact for Exponential latencies)
        probs = rates / rates.sum() * self.n_selected
        # Clip to [0, 1] — a client can't be selected more than once per round
        probs = _np.clip(probs, 0.0, 1.0)
        self._prior_rates = probs.tolist()

    # -- Core API used in the simulation loop --

    def _estimate_rate(self, client_id: int, current_round: int) -> float:
        """Estimate per-round selection probability for this client.

        Blends the prior (from latency rates) with observed history using
        a simple Bayesian-ish update: after enough observations the empirical
        rate dominates, but early on the prior prevents the k/n fallback
        from over-estimating straggler rates.
        """
        rounds_elapsed = max(current_round, 1)
        n_obs = self.times_selected[client_id]

        if n_obs == 0:
            # No observations — use prior if available, else k/n
            if self._prior_rates is not None:
                return self._prior_rates[client_id]
            return self.n_selected / self.n_clients

        empirical_rate = n_obs / rounds_elapsed

        if self._prior_rates is not None:
            # Blend: weight prior with pseudo-count of 5 rounds,
            # empirical with actual observations
            prior = self._prior_rates[client_id]
            pseudo_count = 5.0
            blended = (prior * pseudo_count + n_obs) / (pseudo_count + rounds_elapsed)
            return blended

        return empirical_rate

    def get_sigma_sq(self, client_id: int, current_round: int) -> float:
        """Compute per-client noise variance for this round.

        Policy B: spread remaining μ²-budget over expected future
        participations, estimated from the client's rate (prior + observed).
        """
        mu_sq_left = self.mu_sq_budget - self.mu_sq_spent[client_id]
        if mu_sq_left <= 1e-12:
            return float("inf")  # budget exhausted

        rounds_remaining = max(self.n_rounds - current_round, 1)

        my_rate = self._estimate_rate(client_id, current_round)
        expected_future = max(my_rate * rounds_remaining, 1.0)

        # Spend this fraction of remaining budget
        mu_sq_this_round = mu_sq_left / expected_future

        # μ² = Δ² / (σ² · k)  with Δ = num_levels (integer-space sensitivity:
        # the scaled+clipped update has L2 ≤ num_levels, and the noise sampler
        # operates on integers; see also calibrate_sigma_local).
        # Optional Poisson-amplification factor q shrinks σ by q.
        sigma_sq = (self.num_levels * self.subsampling_rate) ** 2 / (
            mu_sq_this_round * self.n_selected)
        return sigma_sq

    def record_participation(self, client_id: int, current_round: int) -> None:
        """Record that client_id participated in current_round.

        Must be called AFTER get_sigma_sq for the same round so that the
        spent amount matches what was actually used.
        """
        mu_sq_left = self.mu_sq_budget - self.mu_sq_spent[client_id]
        rounds_remaining = max(self.n_rounds - current_round, 1)

        my_rate = self._estimate_rate(client_id, current_round)
        expected_future = max(my_rate * rounds_remaining, 1.0)
        mu_sq_spent_now = mu_sq_left / expected_future

        self.mu_sq_spent[client_id] += mu_sq_spent_now
        sigma_sq = (self.num_levels * self.subsampling_rate) ** 2 / (
            mu_sq_spent_now * self.n_selected)
        self.sigma_sq_history[client_id].append(sigma_sq)
        self.times_selected[client_id] += 1
        # Record trajectory point: (round, cumulative ε so far)
        cum_eps = self.get_client_epsilon(client_id)
        self.epsilon_trajectory[client_id].append((current_round, cum_eps))

    def is_retired(self, client_id: int) -> bool:
        """True if this client has exhausted its μ²-budget."""
        return self.mu_sq_spent[client_id] >= self.mu_sq_budget * 0.999

    # -- Reporting API --

    def get_client_mu(self, client_id: int) -> float:
        """Composed μ for this client (sqrt of total μ² spent)."""
        return math.sqrt(self.mu_sq_spent[client_id])

    def get_client_epsilon(self, client_id: int) -> float:
        """Tight (ε, δ)-DP for this client via GDP conversion."""
        mu = self.get_client_mu(client_id)
        return gdp_mu_to_eps(mu, self.target_delta)

    def get_per_client_epsilon(self) -> dict[int, float]:
        """Per-client ε for all clients."""
        return {cid: self.get_client_epsilon(cid) for cid in range(self.n_clients)}

    def get_budget_fraction_spent(self, client_id: int) -> float:
        """Fraction of μ²-budget consumed so far."""
        if self.mu_sq_budget <= 0:
            return 0.0
        return self.mu_sq_spent[client_id] / self.mu_sq_budget


# ---------------------------------------------------------------------------
# Distributed GDP budget — buffer-uniform spending policies
# ---------------------------------------------------------------------------

SPENDING_POLICIES = (
    "unsafe_fixed",
    "fixed",
    "min",
    "harmonic",
    "capped_median",
    "retire_min",
    "retire_harmonic",
    "retire_median",
    "retire_p75",
    "group_harmonic",
    "two_phase",
    "retire_aggressive",
)


@dataclass
class DistributedGDPBudget:
    """Buffer-uniform GDP budget for distributed DP.

    In distributed DP with secure aggregation, per-round privacy cost is
    the SAME for all clients in the buffer. This class computes one
    μ²_round per round using a configurable spending policy, and charges
    it equally to every participating client.

    Seven policies are supported (4 capped + 3 retire variants):
      - "fixed":           constant μ²/round, calibrated for average participation
      - "min":             min of ideal spends in the buffer (most conservative)
      - "harmonic":        harmonic mean of ideal spends (balanced)
      - "capped_median":   median of ideals, capped at min remaining budget
      - "retire_min":      retire near-exhausted, then min of the rest
      - "retire_harmonic": retire near-exhausted, then harmonic mean of the rest
      - "retire_median":   retire near-exhausted, then median of the rest
    """

    n_clients: int
    n_rounds: int
    n_selected: int
    clip_norm: float
    target_epsilon: float
    target_delta: float
    policy: str = "retire_median"
    retirement_threshold_frac: float = 0.05  # θ as fraction of μ²_budget
    # Integer-space sensitivity (see AdaptiveGDPBudget.num_levels).
    num_levels: int = 1
    # Subsampling-amplification factor for σ calibration: 1.0 disables (no
    # amplification); q = n_selected/n_clients enables Poisson-style σ shrink
    # by factor q. Approximate under latency-based selection.
    subsampling_rate: float = 1.0
    # For two_phase policy: switch from "fixed" behaviour to "retire_median"
    # behaviour at this fraction of total rounds.
    two_phase_switch: float = 0.5
    # When True, the safety cap and retirement check below are driven by the
    # exact composed RDP curve (rdp_to_eps against target_epsilon) instead of
    # the GDP mu-squared scalar. This removes the asymptotic GDP conversion
    # from the actual enforced guarantee, not only from reporting. Spending
    # policies still use the GDP mu-squared "ideal spend" heuristic to decide
    # how much to ask for each round, only the enforcement of the cap changes.
    use_rdp_safety: bool = False
    # Which subsampling regime the RDP-safety path (use_rdp_safety=True)
    # accounts for: "poisson" (Mironov/Talwar/Zhang, add/remove adjacency) or
    # "fixed_size" (Wang/Balle/Kasiviswanathan Theorem 27, substitution
    # adjacency, strictly more noise for the same q). Only affects the exact
    # RDP path; the GDP scalar path is unaffected by this field.
    subsample_mode: str = "poisson"
    # When set, the RDP ledger accounts for quantisation and the guaranteed
    # committee-share convolution rather than the legacy continuous proxy.
    # ``dimension`` is the number of integer update coordinates.
    discrete_honest_floor: int | None = None
    dimension: int | None = None
    # When True, the safety cap, retirement and reported epsilon are driven
    # by privacy-loss-distribution accounting (see pld_accounting.py): valid
    # like RDP but tight, unlike RDP's loose (epsilon, delta) conversion.
    # Mutually exclusive with use_rdp_safety. Poisson subsampling only.
    use_pld_safety: bool = False
    # Fixed-schedule CLT-GDP approximation (Bu et al.). This is retained as
    # a lightweight comparison condition, not as the paper's certified
    # accountant: it is not a finite-round bound and cannot support adaptive
    # buffer-aware spending policies.
    use_clt_gdp: bool = False
    # Whether the committee enforces the per-client privacy cap.  This is
    # deliberately independent of accountant selection: for example, the
    # controlled evaluation compares two PLD-calibrated fixed schedules that
    # differ only in whether this flag is enabled.  None preserves the legacy
    # convention in which only ``unsafe_fixed`` disables enforcement.
    enforce_privacy_cap: bool | None = None
    # Enforce the cap with the paper's fixed-order Renyi filter instead of the
    # calibrating accountant. With PLD calibration and one fixed (q, sigma),
    # that filter admits a charge iff charges*rho_1 <= rho_max, i.e. a count
    # cap. "rdp_v2": alpha = 3, the tighter RDP-to-DP conversion, filter delta
    # 7.9e-6 (policy_suitability.ACCOUNTANTS["v2"]). PLD still reports epsilon.
    filter_cap: str | None = None
    # Numerical PLD histories are expensive. Keep them only when PLD is the
    # active fixed-schedule accountant or an explicit diagnostic requests it;
    # normal RDP/CLT online ledgers use their native compact state.
    track_pld: bool = False
    # Buffer size K when the protocol charges on *eligibility* rather than on
    # realized selection, i.e. under client-side self-sampling where the coin
    # is secret and cannot be conditioned on. A client is then charged on
    # every round it is buffered, so it accrues charges at rate K/n rather
    # than k'/n, and the flat per-round spend must be calibrated against that
    # larger count. Leave None to keep the legacy per-selection calibration.
    buffer_size: int | None = None

    # Per-client state
    mu_sq_budget: float = 0.0
    mu_sq_spent: list[float] = field(default_factory=list)
    times_selected: list[int] = field(default_factory=list)
    epsilon_trajectory: list[list[tuple[int, float]]] = field(default_factory=list)
    _prior_rates: list[float] | None = None

    # Parallel RDP accounting (see rdp_accounting.py). Tracked alongside the
    # GDP scalar above as a cross-check: composition here is exact addition
    # at each fixed Renyi order, with no asymptotic step, unlike the GDP
    # shortcut used for the live retirement/spending-policy decisions above.
    # This does not change any existing behaviour, it only adds a second,
    # independently computed epsilon per client.
    rdp_spent: list[dict[int, float]] = field(default_factory=list)
    # Parallel PLD accounting (see pld_accounting.py): per-client multiset
    # of charged round descriptors (mu_t, q) -> count, composed on demand.
    pld_spent: list = field(default_factory=list)

    # Per-round tracking
    mu_sq_per_round: list[float] = field(default_factory=list)
    retired_per_round: list[list[int]] = field(default_factory=list)
    active_buffer_per_round: list[list[int]] = field(default_factory=list)

    # Precomputed for fixed policy
    _fixed_mu_sq: float = 0.0
    _fixed_rdp_eps: list[float] = field(default_factory=list)
    _clt_sigma: float = float("inf")
    _fixed_pld_eps: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:

        self._group_labels = None
        self._group_schedules = None

        if self.policy not in SPENDING_POLICIES:
            raise ValueError(
                f"Unknown policy {self.policy!r}. Choose from {SPENDING_POLICIES}"
            )
        if self.enforce_privacy_cap is None:
            self.enforce_privacy_cap = self.policy != "unsafe_fixed"
        mu = gdp_eps_to_mu(self.target_epsilon, self.target_delta)
        self.mu_sq_budget = mu * mu
        if not self.mu_sq_spent:
            self.mu_sq_spent = [0.0] * self.n_clients
        if not self.times_selected:
            self.times_selected = [0] * self.n_clients
        if not self.epsilon_trajectory:
            self.epsilon_trajectory = [[] for _ in range(self.n_clients)]
        if not self.rdp_spent:
            self.rdp_spent = [zero_rdp() for _ in range(self.n_clients)]
        if not self.pld_spent:
            self.pld_spent = [_pld.zero_pld() for _ in range(self.n_clients)]
        if sum((self.use_rdp_safety, self.use_pld_safety, self.use_clt_gdp)) > 1:
            raise ValueError(
                "use_rdp_safety, use_pld_safety, and use_clt_gdp are mutually exclusive"
            )
        if self.discrete_honest_floor is not None:
            if not self.use_rdp_safety or self.subsample_mode != "poisson":
                raise ValueError("committee lattice accounting requires Poisson RDP safety")
            if self.discrete_honest_floor < 1 or self.dimension is None or self.dimension < 1:
                raise ValueError("committee lattice accounting requires a positive floor and dimension")
        if self.use_pld_safety and self.subsample_mode != "poisson":
            raise ValueError("PLD accounting is implemented for Poisson subsampling only")
        if self.use_pld_safety and self.policy != "fixed":
            raise ValueError("PLD lookup accounting is supported only for the fixed public schedule")
        if self.use_clt_gdp:
            if self.policy != "fixed":
                raise ValueError("CLT-GDP is supported only for the fixed public schedule")
            if self.subsample_mode != "poisson":
                raise ValueError("CLT-GDP is implemented for Poisson subsampling only")
        # Fixed policy: constant μ² per round. The expected number of charges
        # per client assumes even latencies, so it is the population-average
        # rate and does not account for readiness being heterogeneous.
        # Charges accrue per *buffered* round when buffer_size is set (the
        # secret coin cannot be conditioned on), and per selected round
        # otherwise.
        expected_participations = (
            self.n_rounds * self._charged_per_round / self.n_clients
        )
        if expected_participations > 0:
            if self.use_rdp_safety:
                # Calibrate the flat per-round spend against exact RDP
                # composition over the expected number of participations,
                # not the GDP scalar division. Using the GDP-calibrated
                # value here while the safety cap enforces RDP would have
                # the policy propose spends the cap systematically rejects,
                # since the true RDP cost per round is higher than the GDP
                # estimate assumes, especially early in a run.
                if self.discrete_honest_floor is not None:
                    fixed_mu_t = find_constant_committee_lattice_mu_t(
                        expected_participations, self.subsampling_rate,
                        self.target_epsilon, self.target_delta,
                        num_levels=self.num_levels, dimension=self.dimension,
                        honest_floor=self.discrete_honest_floor,
                    )
                else:
                    fixed_mu_t = find_constant_schedule_mu_t(
                        expected_participations,
                        self.subsampling_rate,
                        self.target_epsilon,
                        self.target_delta,
                        subsample_mode=self.subsample_mode,
                    )
                self._fixed_mu_sq = fixed_mu_t ** 2
                if self.policy == "fixed" and self.subsample_mode == "poisson":
                    per_round_rdp = self._rdp_round(
                        fixed_mu_t, self.subsampling_rate)
                    self._fixed_rdp_eps = [
                        rdp_to_eps(
                            {alpha: charges * value
                             for alpha, value in per_round_rdp.items()},
                            self.target_delta,
                        )
                        for charges in range(self.n_rounds + 2)
                    ]
            elif self.use_pld_safety:
                # Same calibration under PLD: flat per-round spend whose
                # composition over the expected charge count lands on target.
                fixed_mu_t = _pld.find_constant_schedule_mu_t(
                    expected_participations,
                    self.subsampling_rate,
                    self.target_epsilon,
                    self.target_delta,
                )
                self._fixed_mu_sq = fixed_mu_t ** 2
                # Fixed $(q,\sigma)$ lets the committee precompute one
                # scalar per possible charge count. Online retirement is then
                # a lookup, not a per-client numerical PLD convolution.
                table_end = math.ceil(expected_participations) + 1
                if self.filter_cap is not None:
                    if self.filter_cap != "rdp_v2":
                        raise ValueError("unknown filter cap")
                    from .policy_suitability import ACCOUNTANTS, rdp_to_dp_offset
                    acc = ACCOUNTANTS["v2"]
                    rho_1 = subsampled_gaussian_rdp(
                        self.subsampling_rate, self.subsampling_rate / fixed_mu_t, 3)
                    rho_max = self.target_epsilon - rdp_to_dp_offset(
                        acc["delta"], 3, acc["rdp_conversion"])
                    self._charge_cap = int(rho_max // rho_1)
                self._fixed_pld_eps = [
                    _pld.constant_schedule_eps(
                        charges, fixed_mu_t, self.subsampling_rate,
                        self.target_delta,
                    )
                    for charges in range(table_end + 1)
                ]
            elif self.use_clt_gdp:
                self._clt_sigma = find_clt_gdp_sigma(
                    math.ceil(expected_participations),
                    self.subsampling_rate,
                    self.target_epsilon,
                    self.target_delta,
                )
                self._fixed_mu_sq = (self.subsampling_rate / self._clt_sigma) ** 2
            else:
                self._fixed_mu_sq = self.mu_sq_budget / expected_participations
        self._retirement_threshold = self.retirement_threshold_frac * self.mu_sq_budget

    def set_prior_rates(self, latency_rates: list[float] | Any) -> None:
        """Set per-client selection probability prior from latency rates."""
        import numpy as _np

        rates = _np.asarray(latency_rates, dtype=float)
        probs = rates / rates.sum() * self._charged_per_round
        probs = _np.clip(probs, 0.0, 1.0)
        self._prior_rates = probs.tolist()

    @property
    def _charged_per_round(self) -> int:
        """Clients charged per round: the buffer under eligibility charging,
        the aggregated set otherwise. The spending policy projects future
        spend from this, so it has to match what record_round actually
        charges or the projection drifts by a factor of q."""
        return self.n_selected if self.buffer_size is None else self.buffer_size

    # -- Rate estimation (reused from AdaptiveGDPBudget) --

    def _estimate_rate(self, client_id: int, current_round: int) -> float:
        """Estimate this client's per-round probability of being charged."""
        rounds_elapsed = max(current_round, 1)
        n_obs = self.times_selected[client_id]

        if n_obs == 0:
            if self._prior_rates is not None:
                return self._prior_rates[client_id]
            return self._charged_per_round / self.n_clients

        empirical_rate = n_obs / rounds_elapsed

        if self._prior_rates is not None:
            prior = self._prior_rates[client_id]
            pseudo_count = 5.0
            return (prior * pseudo_count + n_obs) / (pseudo_count + rounds_elapsed)

        return empirical_rate

    # -- Classify clients into groups --
    #   def init_groups(self, latency_rates: list[float], n_groups: int = 3) -> None:
    # """Cluster clients into participation rate groups and pre-computed schedules"""
    # import numpy as np

    # rates = np.array(latency_rates, dtype=float)

    # sort into groups by rates
    # thresholds = np.quantilie(rates, [100/n_groups * i for i in range(1, n_groups)])
    # self._group_labels = np.digitize(rates, thresholds)

    ## Estimate per-group selecttion probabilities
    # total_rate = rates.sum()
    # group_probs = {}
    # for g in range(n_groups):
    #    mask = self._group_labels == 0
    #   group_probs[g] = rates[mask].sum() / total_rate * self.n_selected

    ## Precompute scheudels for each group
    # self._group_schedules = {}
    # for g in range(n_groups):
    #    n_in_group =
    # -- Ideal spend per client --

    def _compute_ideal_spends(
        self, buffer: list[int], current_round: int
    ) -> dict[int, float]:
        """Compute each client's ideal μ² spend for this round."""
        rounds_remaining = max(self.n_rounds - current_round, 1)
        ideals = {}
        for cid in buffer:
            mu_sq_left = self.mu_sq_budget - self.mu_sq_spent[cid]
            if mu_sq_left <= 1e-12:
                ideals[cid] = 0.0
                continue
            rate = self._estimate_rate(cid, current_round)
            expected_future = max(rate * rounds_remaining, 1.0)
            ideals[cid] = mu_sq_left / expected_future
        return ideals

    # -- Policy dispatch --

    def _rdp_round(self, mu_t: float, q: float) -> dict[int, float]:
        """One cost function shared by calibration, filtering, and charging."""
        if self.discrete_honest_floor is not None:
            return committee_lattice_rdp_for_round(
                mu_t, q, num_levels=self.num_levels,
                dimension=self.dimension,
                honest_floor=self.discrete_honest_floor,
            )
        return rdp_for_round(mu_t, q, subsample_mode=self.subsample_mode)

    def get_round_params(
        self, buffer: list[int], current_round: int,
        q_override: float | None = None,
    ) -> tuple[float, float, list[int], list[int]]:
        """Compute per-round noise for the buffer.

        Args:
            buffer: the set charged this round. Under client-side
                self-sampling this is the eligible set E_t, not the realized
                sample, since the sample is secret and charging on it would
                both reveal it and invalidate the amplified bound.
            current_round: round index.
            q_override: inclusion rate actually applied this round, when it
                differs from the configured `subsampling_rate` (e.g. a
                fixed-size draw on an underfilled buffer runs at q = 1).

        Returns:
            (mu_sq_round, sigma_sq_local, active_buffer, retired_from_round)

            sigma_sq_local is the legacy client-share squared lattice scale.
            Committee-share simulations recover the guaranteed aggregate scale
            by multiplying it by len(active_buffer), then divide over h_min.
            All clients in active_buffer are charged mu_sq_round.
        """
        q = self.subsampling_rate if q_override is None else q_override
        mu_sq_round, active, retired = self._compute_mu_sq_round(buffer, current_round)
        if not active or mu_sq_round <= 1e-12:
            return 0.0, float("inf"), [], list(buffer)

        # Handling of the per-client budget constraint:
        # any client whose remaining budget can't cover mu_sq_round is
        # retired pre-emptively this round (rather than clipping the spend
        # for everyone, which would slow everything down).  The enforcement
        # switch is independent of the accountant and spending policy so a
        # controlled experiment can hold calibration fixed.
        if self.enforce_privacy_cap:
            survivors, pre_retired = [], []
            mu_t_candidate = math.sqrt(mu_sq_round)
            for c in active:
                if self.use_rdp_safety:
                    # Exact check: would composing this round's RDP into
                    # client c's own composed curve exceed target_epsilon?
                    # Replaces the mu-squared subtraction with the same
                    # non-asymptotic conversion used for reporting.
                    round_rdp = self._rdp_round(mu_t_candidate, q)
                    projected = compose_rdp(self.rdp_spent[c], round_rdp)
                    ok = rdp_to_eps(projected, self.target_delta) <= self.target_epsilon
                elif self.use_pld_safety:
                    if abs(q - self.subsampling_rate) > 1e-12:
                        raise ValueError(
                            "PLD fixed schedule cannot account for a per-round q override"
                        )
                    if self.filter_cap is not None:
                        ok = self.times_selected[c] + 1 <= self._charge_cap
                    else:
                        projected = self._get_fixed_pld_epsilon(self.times_selected[c] + 1)
                        ok = projected <= self.target_epsilon
                elif self.use_clt_gdp:
                    if abs(q - self.subsampling_rate) > 1e-12:
                        raise ValueError(
                            "CLT-GDP fixed schedule cannot account for a per-round q override"
                        )
                    projected = clt_gdp_epsilon(
                        self._clt_sigma, q, self.times_selected[c] + 1,
                        self.target_delta,
                    )
                    ok = projected <= self.target_epsilon
                else:
                    ok = (self.mu_sq_budget - self.mu_sq_spent[c]) >= mu_sq_round - 1e-12
                (survivors if ok else pre_retired).append(c)
            if not survivors:
                return 0.0, float("inf"), [], list(buffer)
            active, retired = survivors, retired + pre_retired

        sigma_sq_total = (self.num_levels * q) ** 2 / mu_sq_round
        # Preserve the legacy client-share interface. Under self-sampling,
        # every eligible client submits an input, including hidden zeroes, so
        # this divisor depends on public |E_t| rather than the secret sample.
        # Committee-share simulations reconstruct sigma_sq_total above.
        sigma_sq_local = sigma_sq_total / len(active)
        return mu_sq_round, sigma_sq_local, active, retired

    def _compute_mu_sq_round(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Dispatch to the configured policy.

        Returns (mu_sq_round, active_buffer, retired_from_round).
        """
        if self.policy == "unsafe_fixed":
            return self._policy_unsafe_fixed(buffer)
        elif self.policy == "fixed":
            return self._policy_fixed(buffer)
        elif self.policy == "min":
            return self._policy_min(buffer, current_round)
        elif self.policy == "harmonic":
            return self._policy_harmonic(buffer, current_round)
        elif self.policy == "capped_median":
            return self._policy_capped_median(buffer, current_round)
        elif self.policy == "retire_min":
            return self._policy_retire_min(buffer, current_round)
        elif self.policy == "retire_harmonic":
            return self._policy_retire_harmonic(buffer, current_round)
        elif self.policy == "retire_median":
            return self._policy_retire_median(buffer, current_round)
        elif self.policy == "retire_p75":
            return self._policy_retire_p75(buffer, current_round)
        elif self.policy == "two_phase":
            return self._policy_two_phase(buffer, current_round)
        elif self.policy == "retire_aggressive":
            return self._policy_retire_aggressive(buffer, current_round)
        raise ValueError(f"Unknown policy: {self.policy!r}")

    def _policy_retire_aggressive(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """retire_median with an exponential 'dump-the-budget' multiplier
        that scales with fraction-of-clients-already-retired.

        Intuition: when many fast clients have already retired, the active
        buffer is dominated by slow clients → each round is wall-clock
        expensive. Amortize remaining budget into fewer expensive rounds by
        scaling μ²/round up exponentially with retirement progress.

        Aggression factor: exp(κ · n_retired / n_clients),  κ = 3.0
        At 0% retired: 1.0 (same as retire_median).
        At 50% retired: ~4.5×.
        At 100% retired: ~20×.
        """
        active, retired = self._retire_buffer(buffer)
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        vals = sorted(ideals.values())
        nonzero = [v for v in vals if v > 1e-12]
        if not nonzero:
            return 0.0, [], list(buffer)
        median_val = nonzero[len(nonzero) // 2]
        n_retired_total = sum(
            1 for c in range(self.n_clients) if self.is_retired(c))
        frac_retired = n_retired_total / max(self.n_clients, 1)
        aggression = math.exp(3.0 * frac_retired)
        return median_val * aggression, active, retired

    def _policy_two_phase(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Phase 1 (round < two_phase_switch · T): behave like 'fixed'
        (constant μ², no retirement except hard exhaustion). Phase 2:
        switch to retire_median (graceful retirement + adaptive μ²)."""
        switch_round = int(self.two_phase_switch * self.n_rounds)
        if current_round < switch_round:
            return self._policy_fixed(buffer)
        return self._policy_retire_median(buffer, current_round)

    def _policy_unsafe_fixed(
        self, buffer: list[int]
    ) -> tuple[float, list[int], list[int]]:
        """Unsafe baseline: constant μ² every round, no retirement, no cap.

        Represents the naive DDGauss system that does not track per-client
        budgets.  Fast clients WILL exceed their budget — this is the
        privacy violation we aim to fix.
        """
        return self._fixed_mu_sq, list(buffer), []

    def _policy_fixed(self, buffer: list[int]) -> tuple[float, list[int], list[int]]:
        """Safe fixed: constant μ² every round, with retirement."""
        active = [c for c in buffer if not self.is_retired(c)]
        retired = [c for c in buffer if self.is_retired(c)]
        return self._fixed_mu_sq, active, retired

    def _policy_min(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Policy 2: min of ideal spends (most conservative)."""
        active = [c for c in buffer if not self.is_retired(c)]
        retired = [c for c in buffer if self.is_retired(c)]
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        # Filter out zero ideals (exhausted but not yet formally retired)
        nonzero = {c: v for c, v in ideals.items() if v > 1e-12}
        if not nonzero:
            return 0.0, [], list(buffer)
        mu_sq = min(nonzero.values())
        return mu_sq, active, retired

    def _policy_harmonic(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Policy 4: harmonic mean of ideal spends."""
        active = [c for c in buffer if not self.is_retired(c)]
        retired = [c for c in buffer if self.is_retired(c)]
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        # Filter near-zero to avoid 1/0 in harmonic mean
        nonzero = {c: v for c, v in ideals.items() if v > 1e-12}
        if not nonzero:
            return 0.0, [], list(buffer)
        inv_sum = sum(1.0 / v for v in nonzero.values())
        mu_sq = len(nonzero) / inv_sum
        return mu_sq, active, retired

    def _policy_capped_median(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Policy 5: median of ideals, capped at min remaining budget."""
        active = [c for c in buffer if not self.is_retired(c)]
        retired = [c for c in buffer if self.is_retired(c)]
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        vals = sorted(ideals.values())
        median_val = vals[len(vals) // 2]
        # Cap: no client spends more than their remaining budget
        min_left = min(self.mu_sq_budget - self.mu_sq_spent[c] for c in active)
        mu_sq = min(median_val, max(min_left, 1e-12))
        return mu_sq, active, retired

    def _retire_buffer(self, buffer: list[int]) -> tuple[list[int], list[int]]:
        """Shared retirement step: remove near-exhausted clients from buffer.

        Returns (active, retired).
        """
        retired = [c for c in buffer if self.is_retired(c)]
        remaining = [c for c in buffer if not self.is_retired(c)]
        near_exhausted = [
            c
            for c in remaining
            if (self.mu_sq_budget - self.mu_sq_spent[c]) < self._retirement_threshold
        ]
        active = [c for c in remaining if c not in near_exhausted]
        retired = retired + near_exhausted
        return active, retired

    def _policy_retire_min(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Retire near-exhausted, then min of ideal spends."""
        active, retired = self._retire_buffer(buffer)
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        nonzero = {c: v for c, v in ideals.items() if v > 1e-12}
        if not nonzero:
            return 0.0, [], list(buffer)
        mu_sq = min(nonzero.values())
        return mu_sq, active, retired

    def _policy_retire_harmonic(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Retire near-exhausted, then harmonic mean of ideal spends."""
        active, retired = self._retire_buffer(buffer)
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        nonzero = {c: v for c, v in ideals.items() if v > 1e-12}
        if not nonzero:
            return 0.0, [], list(buffer)
        inv_sum = sum(1.0 / v for v in nonzero.values())
        mu_sq = len(nonzero) / inv_sum
        return mu_sq, active, retired

    def _policy_retire_median(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Retire near-exhausted, then median of ideal spends."""
        active, retired = self._retire_buffer(buffer)
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        vals = sorted(ideals.values())
        nonzero = [v for v in vals if v > 1e-12]
        if not nonzero:
            return 0.0, [], list(buffer)
        median_val = nonzero[len(nonzero) // 2]
        return median_val, active, retired

    def _policy_retire_p75(
        self, buffer: list[int], current_round: int
    ) -> tuple[float, list[int], list[int]]:
        """Retire near-exhausted, then 75th percentile of ideal spends.

        More aggressive than retire_median: spends μ² closer to the upper
        end of the buffer's ideal-spend distribution. Motivated by amplified
        regimes (small q): with smaller σ per round, allocating more μ² per
        round (fewer-but-better rounds) wins over conservative allocations.
        """
        active, retired = self._retire_buffer(buffer)
        if not active:
            return 0.0, [], retired
        ideals = self._compute_ideal_spends(active, current_round)
        vals = sorted(ideals.values())
        nonzero = [v for v in vals if v > 1e-12]
        if not nonzero:
            return 0.0, [], list(buffer)
        p75_idx = min(int(0.75 * len(nonzero)), len(nonzero) - 1)
        p75_val = nonzero[p75_idx]
        return p75_val, active, retired

    # -- Recording --

    def record_round(
        self,
        active_buffer: list[int],
        mu_sq_round: float,
        current_round: int,
        q_override: float | None = None,
    ) -> None:
        """Charge mu_sq_round to every client in active_buffer.

        Under client-side self-sampling active_buffer is the eligible set:
        every client exposed to the round's mechanism is charged the amplified
        cost, whether or not its secret coin selected it, exactly as DP-SGD
        charges every example the subsampled cost at every step.
        """
        self.mu_sq_per_round.append(mu_sq_round)
        self.active_buffer_per_round.append(list(active_buffer))
        self.retired_per_round.append(
            [c for c in range(self.n_clients) if self.is_retired(c)]
        )
        mu_t = math.sqrt(mu_sq_round) if mu_sq_round > 0 else 0.0
        q = self.subsampling_rate if q_override is None else q_override
        round_rdp = self._rdp_round(mu_t, q)
        for cid in active_buffer:
            self.mu_sq_spent[cid] += mu_sq_round
            self.times_selected[cid] += 1
            self.rdp_spent[cid] = compose_rdp(self.rdp_spent[cid], round_rdp)
            if self.track_pld:
                self.pld_spent[cid] = _pld.compose_pld(self.pld_spent[cid], mu_t, q)
            cum_eps = self.get_client_epsilon(cid)
            self.epsilon_trajectory[cid].append((current_round, cum_eps))

    # -- Retirement --

    def is_retired(self, client_id: int) -> bool:
        """True if this client should no longer participate.

        Enforced policies (fixed, retire_*, two_phase, etc.) use the same
        retirement threshold (`retirement_threshold_frac`, default 5%) so
        retirement behaviour is uniform across the policy family. When cap
        enforcement is disabled, the client always remains eligible even
        though its privacy cost continues to be recorded by the accountant.
        """
        if not self.enforce_privacy_cap:
            return False
        if self.use_rdp_safety:
            # Retire at the configured margin or when the next fixed Poisson
            # charge cannot fit. The latter matters at zero margin: bisection
            # may leave the current spend just below the cap, so checking only
            # the current epsilon would let exhausted clients fill buffers
            # forever, even though the release check rejects their next charge.
            current_eps = self.get_client_epsilon_rdp(client_id)
            if current_eps >= (1.0 - self.retirement_threshold_frac) * self.target_epsilon:
                return True
            if self.policy == "fixed" and self.subsample_mode == "poisson":
                next_count = self.times_selected[client_id] + 1
                if next_count < len(self._fixed_rdp_eps):
                    return self._fixed_rdp_eps[next_count] > self.target_epsilon
            return False
        if self.use_pld_safety:
            if self.filter_cap is not None:
                return self.times_selected[client_id] >= self._charge_cap
            current_eps = self.get_client_epsilon_pld(client_id)
            return current_eps >= (1.0 - self.retirement_threshold_frac) * self.target_epsilon
        if self.use_clt_gdp:
            current_eps = self.get_client_epsilon_clt_gdp(client_id)
            return current_eps >= (1.0 - self.retirement_threshold_frac) * self.target_epsilon
        remaining = self.mu_sq_budget - self.mu_sq_spent[client_id]
        return remaining < self._retirement_threshold

    # -- Reporting (same API as AdaptiveGDPBudget) --

    def get_client_mu(self, client_id: int) -> float:
        return math.sqrt(self.mu_sq_spent[client_id])

    def get_client_epsilon(self, client_id: int) -> float:
        """The officially reported epsilon for this client.

        GDP-based by default (asymptotic conversion, see module docstring).
        When ``use_rdp_safety`` is set, this returns the exact RDP-based
        value instead, the same number the safety cap and retirement check
        are actually enforcing in that mode, so reporting and enforcement
        never disagree. ``get_client_epsilon_rdp`` is always available
        separately regardless of mode, for the side-by-side cross-check.
        """
        if self.use_rdp_safety:
            return self.get_client_epsilon_rdp(client_id)
        if self.use_pld_safety:
            return self.get_client_epsilon_pld(client_id)
        if self.use_clt_gdp:
            return self.get_client_epsilon_clt_gdp(client_id)
        mu = self.get_client_mu(client_id)
        return gdp_mu_to_eps(mu, self.target_delta)

    def get_client_epsilon_clt_gdp(self, client_id: int) -> float:
        """CLT-GDP approximation for a client's fixed-schedule history.

        This is deliberately exposed separately from ``get_client_epsilon``
        so evaluation can compare it to the certified RDP and PLD re-scores.
        """
        if not self.use_clt_gdp:
            raise RuntimeError("CLT-GDP epsilon is defined only for a CLT-GDP fixed ledger")
        return clt_gdp_epsilon(
            self._clt_sigma,
            self.subsampling_rate,
            self.times_selected[client_id],
            self.target_delta,
        )

    def get_client_epsilon_pld(self, client_id: int) -> float:
        """Tight, valid (epsilon, delta)-DP for this client from the composed
        privacy-loss distribution (see pld_accounting.py). Requires
        ``use_pld_safety`` or explicit ``track_pld`` diagnostics."""
        if self.use_pld_safety:
            return self._get_fixed_pld_epsilon(self.times_selected[client_id])
        if not self.track_pld:
            raise RuntimeError("PLD histories were not enabled for this ledger")
        return _pld.pld_to_eps(self.pld_spent[client_id], self.target_delta)

    def _get_fixed_pld_epsilon(self, charges: int) -> float:
        if charges < len(self._fixed_pld_eps):
            return self._fixed_pld_eps[charges]
        mu_t = math.sqrt(self._fixed_mu_sq)
        return _pld.constant_schedule_eps(
            charges, mu_t, self.subsampling_rate, self.target_delta,
        )

    def get_per_client_epsilon_pld(self) -> dict[int, float]:
        return {cid: self.get_client_epsilon_pld(cid) for cid in range(self.n_clients)}

    def get_per_client_epsilon(self) -> dict[int, float]:
        return {cid: self.get_client_epsilon(cid) for cid in range(self.n_clients)}

    def get_budget_fraction_spent(self, client_id: int) -> float:
        if self.mu_sq_budget <= 0:
            return 0.0
        return self.mu_sq_spent[client_id] / self.mu_sq_budget

    # -- Rigorous cross-check (see rdp_accounting.py) --

    def get_client_epsilon_rdp(self, client_id: int) -> float:
        """Non-asymptotic (epsilon, delta)-DP for this client, from the
        composed Renyi curve rather than the GDP shortcut. No regime
        assumption: valid at every round count and every per-round cost."""
        return rdp_to_eps(self.rdp_spent[client_id], self.target_delta)

    def get_per_client_epsilon_rdp(self) -> dict[int, float]:
        return {cid: self.get_client_epsilon_rdp(cid) for cid in range(self.n_clients)}

    def get_gdp_rdp_gap(self, client_id: int) -> float:
        """How much larger the rigorous RDP-based epsilon is than the GDP
        shortcut currently reported, for this client. Positive means the GDP
        number is optimistic; this is the check the paper currently omits."""
        return self.get_client_epsilon_rdp(client_id) - self.get_client_epsilon(client_id)
