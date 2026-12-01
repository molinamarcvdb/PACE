"""Public-history spending policies for a Gaussian-reference utility study.

This module reuses the real local trainer and persistent-job scheduler. It
does not simulate encryption, prove a private data-assignment procedure, or
claim that a heuristic spending policy optimises learning accuracy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import math

import numpy as np
import torch

from .client import run_client
from .inflight import InFlightScheduler
from .model import MnistCNN, get_model_params, set_model_params
from .rdp_accounting import subsampled_gaussian_rdp
from .server import apply_update, dequantize_and_average
from .simulator import SimulationTrace, _evaluate


ARMS = ("client_fixed_mean", "client_fixed_horizon", "client_forecast", "committee_forecast")
# Outside the frozen policy-suitability grid; used by run_capacity_policy.py.
EXTRA_ARMS = ("committee_capacity", "committee_weighted")
ASSIGNMENTS = ("independent", "digits_fast", "digits_slow")


def rdp_to_dp_offset(delta: float, alpha: float, conversion: str = "mironov") -> float:
    """Offset c with epsilon = rho + c for an (alpha, rho)-RDP guarantee.

    "mironov": log(1/delta)/(alpha-1) (Mironov 2017, Prop. 3).
    "improved": log(1/delta)/(alpha-1) - log(alpha)/(alpha-1) + log(1-1/alpha)
    (Canonne, Kamath, Steinke 2020, Prop. 12; Balle et al. 2020, Thm. 21),
    valid for any pair of distributions at divergence order alpha > 1, so
    also for the output of a fixed-order Renyi filter.
    """
    base = math.log(1 / delta) / (alpha - 1)
    if conversion == "mironov":
        return base
    if conversion == "improved":
        return base - math.log(alpha) / (alpha - 1) + math.log(1 - 1 / alpha)
    raise ValueError("unknown RDP-to-DP conversion")


# Accountant profiles: v1 is the frozen study; v2 uses the tighter conversion and
# runs the filter at delta 7.9e-6, so delta_comp <= 1e-5 end to end (paper, Sec. 6.3).
ACCOUNTANTS = {"v1": {"delta": 1e-5, "rdp_conversion": "mironov"},
               "v2": {"delta": 7.9e-6, "rdp_conversion": "improved"}}


@dataclass(frozen=True)
class PolicyStudyConfig:
    n_clients: int = 1000
    buffer_size: int = 200
    horizon: int = 100
    seed: int = 1
    epsilon: float = 10.
    delta: float = 1e-5
    alpha: int = 3
    q: float = .5
    prior_releases: float = 5.
    clip_norm: float = .1
    num_levels: int = 32768
    local_lr: float = .2
    local_epochs: int = 1
    server_lr: float = 1.
    server_momentum: float = .9
    num_classes: int = 62
    rdp_conversion: str = "mironov"

    def __post_init__(self):
        if (type(self.n_clients) is not int or type(self.buffer_size) is not int
                or not 1 <= self.buffer_size <= self.n_clients
                or type(self.horizon) is not int or self.horizon < 1
                or type(self.alpha) is not int or self.alpha < 2
                or not 0 < self.q <= 1 or not 0 < self.delta < 1
                or not math.isfinite(self.epsilon) or self.epsilon <= 0
                or not math.isfinite(self.prior_releases) or self.prior_releases <= 0
                or self.clip_norm <= 0 or self.num_levels < 1
                or self.rdp_conversion not in ("mironov", "improved")
                or self.epsilon <= rdp_to_dp_offset(self.delta, self.alpha, self.rdp_conversion)):
            raise ValueError("invalid fixed-order Gaussian policy study configuration")


class PublicHistoryBudget:
    """One additive RDP ledger, with the same planner for both noise locations."""

    def __init__(self, config: PolicyStudyConfig, dimension: int):
        if type(dimension) is not int or dimension < 1:
            raise ValueError("dimension must be positive")
        self.config = config
        self.dimension = dimension
        self.conversion = rdp_to_dp_offset(config.delta, config.alpha, config.rdp_conversion)
        self.limit = config.epsilon - self.conversion
        self.spent = np.zeros(config.n_clients)
        self.counts = np.zeros(config.n_clients, dtype=int)
        # Deterministic L2 bound for stochastic coordinate rounding after
        # clipping. All arms use the same bound and actual quantized updates.
        self.sensitivity_over_C = 1 + math.sqrt(dimension) / config.num_levels
        # Numerical exhaustion tolerance, not a fractional retirement reserve.
        self.exhaustion_tolerance = self.limit * 1e-9

    @lru_cache(maxsize=8192)
    def cost(self, sigma_over_C: float) -> float:
        if not math.isfinite(sigma_over_C) or sigma_over_C <= 0:
            raise ValueError("noise must be finite and positive")
        return subsampled_gaussian_rdp(
            self.config.q, sigma_over_C / self.sensitivity_over_C, self.config.alpha)

    @lru_cache(maxsize=8192)
    def min_noise(self, allowance: float) -> float:
        if not math.isfinite(allowance) or allowance <= 0:
            raise ValueError("allowance must be finite and positive")
        # Outward calibration leaves only numerical slack, never a 5% reserve.
        target = allowance * (1 - 1e-10)
        lower, upper = 0., 1.
        while self.cost(upper) > target:
            upper *= 2
            if not math.isfinite(upper):
                raise ValueError("noise calibration overflow")
        for _ in range(64):
            middle = (lower + upper) / 2
            if self.cost(middle) > target:
                lower = middle
            else:
                upper = middle
        return upper

    def remaining(self):
        return np.maximum(0., self.limit - self.spent)

    def alive(self, client_id: int, fixed_sigma: float | None = None) -> bool:
        minimum = self.exhaustion_tolerance if fixed_sigma is None else self.cost(fixed_sigma)
        return self.limit - self.spent[client_id] >= minimum

    def allowances(self, clients, releases: int):
        if (not clients or len(set(clients)) != len(clients)
                or any(type(cid) not in (int, np.int64, np.int32)
                       or not 0 <= cid < self.config.n_clients for cid in clients)):
            raise ValueError("planning requires distinct valid client IDs")
        clients = np.asarray(clients, dtype=int)
        if not 0 <= releases < self.config.horizon:
            raise ValueError("planning requires clients and an unfinished release horizon")
        cfg = self.config
        rates = (self.counts[clients] + cfg.prior_releases * cfg.buffer_size / cfg.n_clients) / (
            releases + cfg.prior_releases)
        future = np.clip(np.ceil(rates * (cfg.horizon - releases)), 1, cfg.horizon - releases)
        return self.remaining()[clients] / future

    def plan(self, clients, releases: int) -> float:
        return self.min_noise(float(np.min(self.allowances(clients, releases))))

    def failing_clients(self, clients, sigma: float):
        cost = self.cost(sigma)
        return [int(cid) for cid in clients if cost > self.remaining()[cid]]

    def record(self, clients, sigma: float, check: bool = True):
        if (not clients or len(clients) != len(set(clients))
                or any(type(cid) not in (int, np.int64, np.int32)
                       or not 0 <= cid < self.config.n_clients for cid in clients)):
            raise ValueError("release requires distinct valid client IDs")
        # check=False records the realised charges of an unenforced baseline.
        if check and self.failing_clients(clients, sigma):
            raise ValueError("over-budget opening refused before any ledger mutation")
        self.spent[clients] += self.cost(sigma)
        self.counts[clients] += 1

    def weights(self, clients, releases: int, sigma: float, min_weight: float, max_weight: float = 1.):
        # A weight w scales a clipped update, so its charge is cost(sigma/w).
        # Each client gets the largest w <= max_weight whose charge fits its forecast
        # allowance, but never less than min_weight (eligibility keeps that affordable).
        needed = [self.min_noise(float(a)) if a > 0 else math.inf
                  for a in self.allowances(clients, releases)]
        return [float(min(max_weight, max(min_weight, sigma / s))) for s in needed]

    def record_weighted(self, clients, sigma: float, weights):
        charges = [self.cost(sigma / w) for w in weights]
        if len(weights) != len(clients) or any(c > r for c, r in zip(charges, self.remaining()[clients])):
            raise ValueError("over-budget weighted opening refused before any ledger mutation")
        self.spent[clients] += charges
        self.counts[clients] += 1
        return charges

    def epsilons(self):
        return np.where(self.counts > 0, self.spent + self.conversion, 0.)


def assignment_order(class_counts: np.ndarray, public_rates: np.ndarray,
                     assignment: str, seed: int) -> np.ndarray:
    """Offline public-benchmark assignment, NEVER an input to the noise policy.

    Device profiles already exist when writer datasets are assigned. Rank
    coupling is continuous across writers, not two synthetic client groups.
    A deployed protocol does not publish or compute these private histograms.
    """
    counts, rates = np.asarray(class_counts), np.asarray(public_rates)
    if (assignment not in ASSIGNMENTS or counts.ndim != 2 or counts.shape[0] != len(rates)
            or counts.shape[1] < 10 or np.any(counts < 0)
            or np.any(counts.sum(1) <= 0) or not np.isfinite(rates).all()
            or np.any(rates <= 0)):
        raise ValueError("invalid data-speed assignment")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xDA7A]))
    shuffled = rng.permutation(len(rates))
    if assignment == "independent":
        return shuffled
    fractions = counts[:, :10].sum(1) / counts.sum(1)
    writers = shuffled[np.argsort(fractions[shuffled], kind="stable")]
    devices = np.argsort(rates, kind="stable")
    order = np.empty(len(rates), dtype=int)
    order[devices] = writers if assignment == "digits_fast" else writers[::-1]
    return order


def run_policy_study(config: PolicyStudyConfig, arm: str, loaders, validation,
                     trace: SimulationTrace, *, model=None, progress=None,
                     ema_decay: float | None = None,
                     fixed_planned_charges: int | None = None,
                     fixed_noise_location: str | None = None,
                     schedule_only: bool = False,
                     deferral_planned_charges: int | None = None,
                     deferral_wait_fraction: float = 1.0,
                     noise_variance_inflation: float = 1.0,
                     pld_fixed_count: bool = False,
                     enforce_caps: bool = True, noise_free: bool = False,
                     capacity_policy: dict | None = None, departures: dict | None = None,
                     weight_policy: dict | None = None, arrivals: dict | None = None,
                     client_runner=None, evaluator=None, secure_aggregator=None) -> dict:
    """Train once; preserve job-start noise even after other buffers open.

    The stronger client forecast announces a common worst-pool scale at each
    job start. Its mixed-age shares are accounted by their ACTUAL variance.
    A rejected full buffer is resubmitted with fresh upload IDs, not opened or
    charged. This baseline uses whole-buffer retry, not optimal regrouping.
    Optional model EMA is evaluated separately and never feeds client jobs,
    the optimiser, the spending policy, or the privacy ledger.

    Reference baselines: enforce_caps=False never retires or rejects a
    client and records the realised (possibly over-cap) charges;
    noise_free=True adds no aggregate noise. Neither is a DP mechanism.

    secure_aggregator (a ``rust_committee.RustCommittee``) replaces the
    simulated Gaussian by a real PACE release of the buffered values; its
    members keep their own ledgers, which must retire the same clients.
    """
    if arm not in ARMS + EXTRA_ARMS or len(loaders) != config.n_clients:
        raise ValueError("arm or client-loader count does not match protocol")
    fixed_arm = arm.startswith("client_fixed")
    if fixed_planned_charges is not None and (
            not fixed_arm or type(fixed_planned_charges) is not int
            or not 1 <= fixed_planned_charges <= config.horizon):
        raise ValueError("fixed planned charges must be an integer in [1,horizon] for a fixed policy")
    if fixed_noise_location is not None and (
            not fixed_arm or fixed_noise_location not in ("client", "committee", "trusted_curator")):
        raise ValueError("fixed noise location applies only to fixed policies")
    if (isinstance(noise_variance_inflation, bool)
            or not isinstance(noise_variance_inflation, (int, float))
            or not math.isfinite(noise_variance_inflation)
            or noise_variance_inflation <= 0
            or (noise_variance_inflation < 1 and pld_fixed_count is not True)):
        raise ValueError("honest-floor variance inflation must be finite and at least one")
    # A count fixed before training may be accounted with PLD, which needs less noise than the
    # fixed-order filter for the same count. The caller supplies the variance ratio.
    if type(pld_fixed_count) is not bool or (pld_fixed_count and not fixed_arm):
        raise ValueError("PLD-accounted noise applies only to fixed counts")
    if type(enforce_caps) is not bool or type(noise_free) is not bool or (
            (not enforce_caps or noise_free) and (not arm.startswith("client_fixed")
                                                  or deferral_planned_charges is not None)):
        raise ValueError("unenforced and noise-free baselines need a fixed policy without deferral")
    client_runner = run_client if client_runner is None else client_runner
    evaluator = _evaluate if evaluator is None else evaluator
    if type(schedule_only) is not bool or (schedule_only and ema_decay is not None):
        raise ValueError("schedule-only mode requires a boolean flag and no EMA evaluation")
    if deferral_planned_charges is not None and (
            type(deferral_planned_charges) is not int
            or not 1 <= deferral_planned_charges <= config.horizon
            or arm == "client_forecast"):
        raise ValueError("deferral needs a valid planned count and fixed or post-buffer noise")
    if (isinstance(deferral_wait_fraction, bool)
            or not isinstance(deferral_wait_fraction, (int, float))
            or not math.isfinite(deferral_wait_fraction) or deferral_wait_fraction < 0):
        raise ValueError("deferral wait fraction must be finite and nonnegative")
    if (arm == "committee_capacity") != (capacity_policy is not None) or (
            capacity_policy is not None and (
                set(capacity_policy) - {"inactivity_factor", "replan_every", "plateau"}
                != {"start_planned_charges", "warmup_releases", "margin"}
                or not capacity_policy.get("inactivity_factor", 1) >= 1
                or ("replan_every" in capacity_policy and (
                    type(capacity_policy["replan_every"]) is not int or capacity_policy["replan_every"] < 1))
                or ("plateau" in capacity_policy and (
                    "replan_every" not in capacity_policy or schedule_only
                    or set(capacity_policy["plateau"]) != {"window", "gain", "shrink", "min_left"}
                    or type(capacity_policy["plateau"]["window"]) is not int
                    or not 2 <= capacity_policy["plateau"]["window"] <= capacity_policy["warmup_releases"] + 1
                    or not capacity_policy["plateau"]["gain"] >= 0
                    or not 0 < capacity_policy["plateau"]["shrink"] < 1
                    or type(capacity_policy["plateau"]["min_left"]) is not int
                    or not 1 <= capacity_policy["plateau"]["min_left"] <= config.horizon))
                or type(capacity_policy["start_planned_charges"]) is not int
                or not 1 <= capacity_policy["start_planned_charges"] <= config.horizon
                or type(capacity_policy["warmup_releases"]) is not int
                or not 0 <= capacity_policy["warmup_releases"] < config.horizon
                or not capacity_policy["margin"] >= 1)):
        raise ValueError("the capacity arm needs start_planned_charges, warmup_releases, margin >= 1"
                         " and optionally inactivity_factor >= 1, replan_every >= 1 and a plateau rule"
                         " (window in [2, warmup+1], gain >= 0, shrink in (0,1), min_left >= 1;"
                         " needs replan_every and training)")
    if (arm == "committee_weighted") != (weight_policy is not None) or (
            weight_policy is not None and (
                set(weight_policy) != {"planned_charges", "min_weight", "max_weight"}
                or type(weight_policy["planned_charges"]) is not int
                or not 1 <= weight_policy["planned_charges"] <= config.horizon
                or not 0 < weight_policy["min_weight"] <= 1 <= weight_policy["max_weight"])):
        raise ValueError("the weighted arm needs planned_charges and 0 < min_weight <= 1 <= max_weight")
    if departures is not None and (
            set(departures) != {"fraction", "release"} or not 0 < departures["fraction"] < 1
            or type(departures["release"]) is not int or not 0 < departures["release"] < config.horizon):
        raise ValueError("departures need a fraction in (0,1) and a release index inside the horizon")
    if arrivals is not None and (
            set(arrivals) != {"fraction", "release"} or not 0 < arrivals["fraction"] < 1
            or type(arrivals["release"]) is not int or not 0 < arrivals["release"] < config.horizon):
        raise ValueError("arrivals need a fraction in (0,1) and a release index inside the horizon")
    noise_location = fixed_noise_location or (
        "committee" if arm in ("committee_forecast", "committee_capacity", "committee_weighted") else "client")
    post_buffer_noise = noise_location in ("committee", "trusted_curator")
    if secure_aggregator is not None and (
            not fixed_arm or noise_location != "committee" or not enforce_caps or noise_free
            or noise_variance_inflation != 1 or deferral_planned_charges is not None or schedule_only):
        raise ValueError("the Rust committee runs fixed committee-noise policies with enforced caps")
    if ema_decay is not None and (
            isinstance(ema_decay, bool) or not isinstance(ema_decay, (int, float))
            or not math.isfinite(ema_decay) or not 0 <= ema_decay < 1):
        raise ValueError("EMA decay must be finite and in [0, 1)")
    maximum_attempts = 2 * config.horizon
    if (trace.latency_draws.shape != (maximum_attempts + 1, config.n_clients)
            or trace.inclusion_uniforms.shape != trace.latency_draws.shape):
        raise ValueError("job trace needs two attempts per planned release plus one start row")
    torch.manual_seed(config.seed)
    model = MnistCNN(config.num_classes) if model is None else model
    params = get_model_params(model)
    import copy
    trainer = copy.deepcopy(model)
    ema_model = copy.deepcopy(model) if ema_decay is not None else None
    ema_params = params.clone() if ema_decay is not None else None
    velocity = torch.zeros_like(params)
    budget = PublicHistoryBudget(config, params.numel())
    deferral = None
    if deferral_planned_charges is not None:
        target_sigma = budget.min_noise(budget.limit / deferral_planned_charges)
        deferral = {"planned_charges": deferral_planned_charges,
                    "target_sigma_over_C": target_sigma,
                    "target_rdp_charge": budget.cost(target_sigma),
                    "extra_wait_fraction": deferral_wait_fraction,
                    "max_candidate_factor": 2}
    initial_hash = hashlib.sha256(params.numpy().tobytes()).hexdigest()
    fixed_sigma = None
    planned = None
    if fixed_arm:
        planned = fixed_planned_charges if fixed_planned_charges is not None else (
            config.horizon * config.buffer_size / config.n_clients
            if arm == "client_fixed_mean" else config.horizon)
        fixed_sigma = budget.min_noise(budget.limit / planned)
    # Public churn: a seeded set of clients leaves for good once the given
    # release has opened; the noise policy may see only the ledgers.
    departed = frozenset()
    if departures is not None:
        churn = np.random.default_rng(np.random.SeedSequence([config.seed, 0xDE9A]))
        departed = frozenset(int(c) for c in churn.choice(
            config.n_clients, int(round(departures["fraction"] * config.n_clients)), replace=False))
    # Public late joiners: a seeded set of clients registers only once the
    # given release has opened; before that it holds no job and no ledger
    # entry the policy could count on.
    late = frozenset()
    if arrivals is not None:
        joining = np.random.default_rng(np.random.SeedSequence([config.seed, 0xA4417]))
        late = frozenset(int(c) for c in joining.choice(
            config.n_clients, int(round(arrivals["fraction"] * config.n_clients)), replace=False))
    progress_state = {"releases": 0, "joined": arrivals is None}

    def not_yet_joined(cid):
        return arrivals is not None and progress_state["releases"] < arrivals["release"] and cid in late

    def gone(cid):
        return not_yet_joined(cid) or (
            departures is not None and progress_state["releases"] >= departures["release"] and cid in departed)

    # Capacity recalibration: start at the fixed multiplier for
    # start_planned_charges; at warmup_releases set the smallest constant
    # multiplier whose pool capacity, sum_i min(floor(R_i/c(sigma)), releases left) over clients
    # still in service, covers margin*K*(releases left); afterwards raise it
    # only when capacity falls short. A client serves while it can afford
    # one charge at the current multiplier, so raising it can recall one.
    # Optional replan_every: every that many releases after warmup, re-solve
    # the smallest multiplier from scratch, so it may also fall (late joiners).
    # Optional plateau: at each re-plan, if the least-squares slope of the
    # released model's server-side validation accuracy over the last window
    # releases is below gain per release, shrink the planning horizon to
    # releases + max(min_left, shrink * (planned left)). The capacity target
    # then covers fewer releases, the multiplier falls, and clients retire
    # once the planned horizon is passed. The rule reads only released models
    # and server-held validation data, i.e. post-processing.
    capacity = None
    if capacity_policy is not None:
        capacity = {"sigma": budget.min_noise(budget.limit / capacity_policy["start_planned_charges"]),
                    "switched": False, "changes": [], "planned_horizon": config.horizon, "plateaus": []}

    # Ledger weighting: constant noise for planned_charges; each buffered
    # client's update is scaled by its weight (Budget.weights) and charged
    # cost(sigma/w), so no client forces more noise on the others.
    weighted_sigma = None
    if weight_policy is not None:
        weighted_sigma = budget.min_noise(budget.limit / weight_policy["planned_charges"])

    def in_service(cid):
        if gone(cid):
            return False
        if weighted_sigma is not None:
            return bool(budget.remaining()[cid] >= budget.cost(weighted_sigma / weight_policy["min_weight"]))
        if capacity is None:
            return budget.alive(cid, fixed_sigma) if enforce_caps else True
        return bool(budget.remaining()[cid] >= budget.cost(capacity["sigma"]))

    # Without inactivity_factor the pool omits departed clients by oracle.
    # With it, the committee presumes a client gone, from public history
    # only, once the releases since its last charge exceed
    # max(warmup_releases, inactivity_factor / its forecast inclusion rate).
    last_charged = np.zeros(config.n_clients)

    def presumed_gone(cid):
        if not_yet_joined(cid):
            return True
        if capacity_policy is None or "inactivity_factor" not in capacity_policy:
            return gone(cid)
        r = progress_state["releases"]
        rate = (budget.counts[cid] + config.prior_releases*config.buffer_size/config.n_clients) / (r + config.prior_releases)
        return r - last_charged[cid] > max(capacity_policy["warmup_releases"], capacity_policy["inactivity_factor"] / rate)

    def planned_left():
        left = config.horizon - progress_state["releases"]
        if capacity is not None and "plateau" in capacity_policy:
            left = min(left, max(capacity_policy["plateau"]["min_left"],
                                 capacity["planned_horizon"] - progress_state["releases"]))
        return left

    def validation_slope(window):
        key = "ema_accuracy" if ema_decay is not None else "accuracy"
        values = np.array([row[key] for row in rows[-window:]])
        steps = np.arange(len(values)) - (len(values) - 1) / 2
        return float(steps @ (values - values.mean()) / (steps @ steps))

    def pool_capacity(sigma):
        # A client enters at most one buffer per release, so it can absorb
        # at most the remaining number of releases.
        pool = [cid for cid in range(config.n_clients) if not presumed_gone(cid)]
        left = planned_left()
        return float(np.minimum(np.floor(budget.remaining()[pool] / budget.cost(sigma)), left).sum())

    def smallest_sigma(need, lower):
        low, high = lower, max(lower, 1.)
        while pool_capacity(high) < need:
            high *= 2
            if high > 64:
                return high  # the pool cannot cover the horizon at any useful multiplier
        if pool_capacity(low) >= need:
            return low
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (low, middle) if pool_capacity(middle) >= need else (middle, high)
        return high

    eligible = in_service
    scheduler = InFlightScheduler(params, config.buffer_size, trace.latency_draws,
                                  trace.inclusion_uniforms, eligible)
    job_sigmas = {}
    job_noise_at_start = []

    def announce_new_jobs(releases):
        if post_buffer_noise:
            return
        new = [job for job in scheduler.outstanding_jobs if job.upload_id not in job_sigmas]
        if not new:
            return
        all_alive = [cid for cid in range(config.n_clients) if eligible(cid)]
        sigma = fixed_sigma if fixed_sigma is not None else budget.plan(all_alive, releases)
        for job in new:
            job_sigmas[job.upload_id] = sigma
            job_noise_at_start.append({"upload_id": job.upload_id, "sigma_over_C": sigma,
                                       "release_version": releases})

    def record(clients, sigma, weights):
        last_charged[clients] = progress_state["releases"] + 1
        if weights is None:
            budget.record(clients, sigma, check=enforce_caps)
            return {"rdp_charge": budget.cost(sigma)}
        return {"rdp_charge": max(charges := budget.record_weighted(clients, sigma, weights)),
                "rdp_charges": charges, "weights": weights}

    announce_new_jobs(0)
    rng = torch.Generator().manual_seed(int(np.random.SeedSequence(
        [config.seed, 0x6A055]).generate_state(1, dtype=np.uint64)[0]))
    rows, attempts = [], []
    for attempt in range(maximum_attempts):
        releases = len(rows)
        progress_state["releases"] = releases
        if not progress_state["joined"] and releases >= arrivals["release"]:
            # Joiners start their first job now; their inactivity clock starts at registration.
            progress_state["joined"] = True
            last_charged[sorted(late)] = releases
            scheduler.start_idle(eligible)
        # Past a plateau-shortened plan the multiplier is frozen: clients
        # retire as they run out instead of being recalled at more noise.
        frozen = capacity is not None and capacity["planned_horizon"] < config.horizon and (
            releases >= capacity["planned_horizon"])
        if (capacity is not None and releases >= capacity_policy["warmup_releases"]
                and releases < config.horizon and not frozen):
            every = capacity_policy.get("replan_every")
            replan = (every is not None and capacity["switched"]
                      and (releases - capacity_policy["warmup_releases"]) % every == 0)
            if replan and "plateau" in capacity_policy:
                rule = capacity_policy["plateau"]
                slope = validation_slope(rule["window"])
                if slope < rule["gain"]:
                    left = max(rule["min_left"], int(math.ceil(rule["shrink"] * planned_left())))
                    horizon = min(capacity["planned_horizon"], releases + left)
                    if horizon < capacity["planned_horizon"]:
                        capacity["plateaus"].append({"release": releases, "slope": slope,
                                                     "from": capacity["planned_horizon"], "to": horizon})
                        capacity["planned_horizon"] = horizon
            need = capacity_policy["margin"] * config.buffer_size * planned_left()
            if not capacity["switched"] or replan:
                new_sigma = smallest_sigma(need, .3)
                capacity["switched"] = True
            elif pool_capacity(capacity["sigma"]) < need:
                new_sigma = smallest_sigma(need, capacity["sigma"])
            else:
                new_sigma = capacity["sigma"]
            if new_sigma != capacity["sigma"]:
                capacity["changes"].append({"release": releases, "from": capacity["sigma"], "to": new_sigma})
                raised = new_sigma > capacity["sigma"]
                capacity["sigma"] = new_sigma
                if raised:
                    scheduler.start_idle(eligible)
        if releases >= config.horizon or sum(eligible(cid) for cid in range(config.n_clients)) < config.buffer_size:
            break
        allowances = None
        if deferral is None:
            completed = scheduler.next_buffer(eligible)
        else:
            allowances = budget.allowances(list(range(config.n_clients)), releases)
            completed = scheduler.next_buffer_with_deferral(
                lambda cid: bool(allowances[cid] >= deferral["target_rdp_charge"]),
                eligible, extra_wait_fraction=deferral_wait_fraction)
        jobs = completed.jobs
        clients = [job.client_id for job in jobs]
        if len(clients) != config.buffer_size:
            raise AssertionError("eligible full-buffer precheck and scheduler disagree")
        scales = [job_sigmas[job.upload_id] for job in jobs] if not post_buffer_noise else []
        weights = None
        if weighted_sigma is not None:
            sigma = weighted_sigma
            weights = budget.weights(clients, releases, sigma, weight_policy["min_weight"], weight_policy["max_weight"])
        elif capacity is not None:
            # Feasibility: a buffered client admitted before a change may
            # hold less than one charge at the new multiplier.
            sigma = max(capacity["sigma"], budget.min_noise(float(np.min(budget.remaining()[clients]))))
        elif post_buffer_noise and fixed_sigma is None:
            sigma = budget.plan(clients, releases)
        else:
            # Identical arithmetic makes the fixed-placement control an exact
            # coupled Gaussian-law check, not a rounding-induced difference.
            variance_scales = scales if scales else [fixed_sigma] * len(clients)
            sigma = math.sqrt(math.fsum(value**2 for value in variance_scales) / config.buffer_size)
        if weights is not None:
            failing = [cid for cid, w in zip(clients, weights)
                       if budget.cost(sigma / w) > budget.remaining()[cid]]
        else:
            failing = budget.failing_clients(clients, sigma) if enforce_caps else []
        attempt_row = {"attempt": attempt + 1, "time": scheduler.now,
                       "upload_ids": [job.upload_id for job in jobs], "opened": not failing,
                       "job_start_times": [job.started_at for job in jobs],
                       "job_completion_times": [job.completed_at for job in jobs],
                       "failing_clients": failing, "actual_sigma_over_C": sigma,
                       "job_start_sigmas_over_C": scales,
                       **({"weights": weights} if weights is not None else {})}
        if completed.admission is not None:
            event = completed.admission
            attempt_row["admission"] = {
                "started_at": event.started_at, "first_full_time": event.first_full_time,
                "wait_limit": event.wait_limit, "fallback_count": event.fallback_count,
                "stop_reason": event.stop_reason,
                "candidates": [{"upload_id": job.upload_id, "started_at": job.started_at,
                    "completed_at": job.completed_at, "source_version": job.model_version,
                    "forecast_allowance": float(allowances[job.client_id]), "allowed": allowed}
                    for job, allowed in zip(event.candidates, event.allowed)]}
        attempts.append(attempt_row)
        if not failing:
            if schedule_only:
                charge_fields = record(clients, sigma, weights)
                rows.append({"release": releases + 1, "attempt": attempt + 1, "time": scheduler.now,
                             "sigma_over_C": sigma, **charge_fields,
                             "clients": clients,
                             "contributors": [j.client_id for j in jobs if j.inclusion_uniform < config.q],
                             "upload_ids": [job.upload_id for job in jobs],
                             "source_versions": [job.model_version for job in jobs],
                             "staleness": [releases - job.model_version for job in jobs],
                             "retired_count": sum(not eligible(cid) for cid in range(config.n_clients)),
                             "mean_rdp_budget_fraction": float(np.mean(budget.spent) / budget.limit),
                             "max_reference_epsilon": float(np.max(budget.epsilons()))})
                restart = (len(rows) < config.horizon and attempt + 1 < maximum_attempts
                           and sum(eligible(cid) for cid in range(config.n_clients)) >= config.buffer_size)
                scheduler.finish_buffer(params, len(rows), eligible, restart=restart)
                if restart:
                    announce_new_jobs(len(rows))
                continue
            total = torch.zeros_like(params, dtype=torch.int64 if weights is None else torch.float64)
            contributors = []
            values = (np.zeros((len(jobs), params.numel()), dtype=np.int64)
                      if secure_aggregator is not None else None)
            for position, job in enumerate(jobs):
                if job.inclusion_uniform >= config.q:
                    continue
                contributors.append(job.client_id)
                update = client_runner(
                    client_id=job.client_id, model=trainer, global_params=job.model_params,
                    dataloader=loaders[job.client_id], epochs=config.local_epochs,
                    lr=config.local_lr, clip_norm=config.clip_norm, num_levels=config.num_levels,
                    sigma_local_sq=0., job_seed=int(np.random.SeedSequence(
                        [config.seed, 0x10CA1, job.client_id, job.sequence]
                    ).generate_state(1, dtype=np.uint64)[0]))
                total += update.noisy_quantized if weights is None else weights[position] * update.noisy_quantized
                if values is not None:
                    values[position] = update.noisy_quantized.numpy()
            # Sum of independent Gaussian client shares has exactly this law.
            # Draw it once for speed and paired randomness, not once per client.
            effective_sigma = 0. if noise_free else sigma * math.sqrt(noise_variance_inflation)
            # The draw is kept for noise-free runs so the random stream matches.
            noise = torch.randn(params.shape, dtype=torch.float64, generator=rng) * (effective_sigma * config.num_levels)
            secure = None
            if secure_aggregator is not None:
                opened, secure = secure_aggregator.release(clients, values, [job.model_version for job in jobs])
                noise = torch.from_numpy(opened).to(torch.float64) - total.to(torch.float64)
                effective_sigma = secure["effective_sigma_over_C"]
            delta = dequantize_and_average(total.to(torch.float64) + noise,
                                           config.clip_norm / config.num_levels,
                                           config.q * (len(clients) if weights is None else math.fsum(weights)))
            charge_fields = record(clients, sigma, weights)
            if secure_aggregator is not None:
                secure_aggregator.check_ledgers({cid for cid in range(config.n_clients) if not eligible(cid)})
            params, velocity, next_ema = apply_update(params, delta, velocity,
                server_lr=config.server_lr, server_momentum=config.server_momentum,
                ema_params=ema_params, alpha=ema_decay if ema_decay is not None else .9)
            set_model_params(model, params)
            accuracy, loss, per_class = evaluator(model, validation)
            ema_metrics = {}
            if ema_model is not None:
                ema_params = next_ema
                set_model_params(ema_model, ema_params)
                # DataLoader iteration draws a base seed even without shuffle.
                # Evaluation must not change the training random stream.
                with torch.random.fork_rng(devices=[]):
                    ema_accuracy, ema_loss, ema_per_class = evaluator(ema_model, validation)
                ema_metrics = {"ema_accuracy": ema_accuracy, "ema_loss": ema_loss,
                               "ema_per_class_accuracy": ema_per_class.tolist()}
            rows.append({"release": releases + 1, "attempt": attempt + 1, "time": scheduler.now,
                         "accuracy": accuracy, "loss": loss, "per_class_accuracy": per_class.tolist(),
                         **ema_metrics,
                         "sigma_over_C": sigma, **charge_fields,
                         "effective_sigma_over_C": effective_sigma,
                         "aggregate_noise_sha256": hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
                         **({"secure_aggregation": secure} if secure is not None else {}),
                         "clients": clients, "contributors": contributors,
                         "upload_ids": [job.upload_id for job in jobs],
                         "source_versions": [job.model_version for job in jobs],
                         "staleness": [releases - job.model_version for job in jobs],
                         "retired_count": sum(not eligible(cid) for cid in range(config.n_clients)),
                         "mean_rdp_budget_fraction": float(np.mean(budget.spent) / budget.limit),
                         "max_reference_epsilon": float(np.max(budget.epsilons()))})
            if progress and (len(rows) == 1 or len(rows) % 10 == 0):
                progress(rows[-1])
        # Rejected uploads are genuinely completed jobs in this baseline,
        # but their CPU work is deferred and not timed by the simulation.
        restart = (len(rows) < config.horizon and attempt + 1 < maximum_attempts
                   and sum(eligible(cid) for cid in range(config.n_clients)) >= config.buffer_size)
        scheduler.finish_buffer(params, len(rows), eligible, restart=restart)
        if restart:
            announce_new_jobs(len(rows))
    outstanding = scheduler.outstanding_jobs
    fractions = [max(0., min(1., (scheduler.now - job.started_at) /
                                    (job.completed_at - job.started_at))) for job in outstanding]
    return {"config": asdict(config), "arm": arm, "initial_model_sha256": initial_hash,
            "noise_location": noise_location, "fixed_planned_charges": planned,
            "noise_variance_inflation": noise_variance_inflation,
            **({"pld_fixed_count": True} if pld_fixed_count else {}),
            "enforce_caps": enforce_caps, "noise_free": noise_free,
            "schedule_only": schedule_only, "deferral": deferral,
            "final_model_sha256": hashlib.sha256(params.numpy().tobytes()).hexdigest(),
            "ema": ({"decay": ema_decay, "initialization": "initial global model",
                     "updates": "once per successful release", "feeds_training": False,
                     "final_model_sha256": hashlib.sha256(ema_params.numpy().tobytes()).hexdigest()}
                    if ema_decay is not None else None),
            "model_dimension": params.numel(), "reference_alpha": config.alpha,
            "rdp_limit": budget.limit, "rounding_sensitivity_over_C": budget.sensitivity_over_C,
            "fixed_sigma_over_C": fixed_sigma, "per_client_charges": budget.counts.tolist(),
            "capacity_policy": capacity_policy, "departures": departures,
            "departed_clients": sorted(departed),
            "arrivals": arrivals, "late_clients": sorted(late),
            "capacity_changes": capacity["changes"] if capacity is not None else None,
            "capacity_plateaus": capacity["plateaus"] if capacity is not None else None,
            "weight_policy": weight_policy, "weighted_sigma_over_C": weighted_sigma,
            "per_client_rdp_spent": budget.spent.tolist(), "per_client_reference_epsilon": budget.epsilons().tolist(),
            "retired_at_stop": [cid for cid in range(config.n_clients) if not eligible(cid)],
            "successful_releases": len(rows), "releases": rows, "attempts": attempts,
            "job_noise_at_start": job_noise_at_start,
            "jobs_started": scheduler.jobs_started, "jobs_completed": scheduler.jobs_completed,
            "jobs_cancelled": scheduler.jobs_cancelled,
            "unfinished_upload_ids": [job.upload_id for job in outstanding],
            "unfinished_work_equivalents": math.fsum(fractions),
            "stop_reason": ("release_horizon" if len(rows) == config.horizon else
                            "attempt_limit" if len(attempts) == maximum_attempts else "fewer_than_K_eligible"),
            "dp_claim": False,
            "scope": ("scheduler/noise/budget characterization only; no training or accuracy measurement"
                      if schedule_only else
                      "Gaussian-reference utility study; actual training, quantization and in-flight jobs; no crypto timings")}


def audit_policy_study(payload: dict) -> dict:
    """Recompute charges, share variance, one-use IDs and work conservation."""
    cfg = PolicyStudyConfig(**payload["config"])
    inflation = payload.get("noise_variance_inflation", 1.)
    if (isinstance(inflation, bool) or not isinstance(inflation, (int, float))
            or not math.isfinite(inflation) or inflation <= 0
            or (inflation < 1 and payload.get("pld_fixed_count") is not True)):
        raise AssertionError("invalid honest-floor inflation")
    enforce, noise_free = payload.get("enforce_caps", True), payload.get("noise_free", False)
    conversion = rdp_to_dp_offset(cfg.delta, cfg.alpha, cfg.rdp_conversion)
    sensitivity = 1 + math.sqrt(payload["model_dimension"]) / cfg.num_levels
    spent, counts = np.zeros(cfg.n_clients), np.zeros(cfg.n_clients, dtype=int)
    weight_policy = payload.get("weight_policy")
    replay = None
    if weight_policy is not None:
        # The weights must follow from the replayed public ledgers alone.
        replay = PublicHistoryBudget(cfg, payload["model_dimension"])
        replay.spent, replay.counts = spent, counts
        if not math.isclose(payload["weighted_sigma_over_C"],
                            replay.min_noise(replay.limit / weight_policy["planned_charges"]), rel_tol=1e-12):
            raise AssertionError("weighted noise is not the planned constant")
    used, completed = set(), set()
    opened = {row["attempt"]: row for row in payload["releases"]}
    starts = {tuple(row["upload_id"]): row for row in payload["job_noise_at_start"]}
    deferral = payload.get("deferral")
    if deferral is not None:
        target = subsampled_gaussian_rdp(cfg.q, deferral["target_sigma_over_C"] / sensitivity, cfg.alpha)
        planned = deferral["planned_charges"]
        if (type(planned) is not int or not 1 <= planned <= cfg.horizon
                or deferral["max_candidate_factor"] != 2
                or not math.isclose(target, deferral["target_rdp_charge"], rel_tol=1e-12)
                or not (1-1e-8)*(cfg.epsilon-conversion)/planned <= target <= (cfg.epsilon-conversion)/planned):
            raise AssertionError("invalid public admission target")
    for attempt in payload["attempts"]:
        ids = list(map(tuple, attempt["upload_ids"]))
        clients = [uid[0] for uid in ids]
        if (len(ids) != cfg.buffer_size or len(set(clients)) != len(clients)
                or completed & set(ids) or len(set(ids)) != len(ids)):
            raise AssertionError("completed upload identity or full-buffer invariant failed")
        observed_ids = ids
        event = attempt.get("admission")
        if (event is None) != (deferral is None):
            raise AssertionError("missing or unexpected admission record")
        if event is not None:
            candidates = event["candidates"]
            observed_ids = [tuple(c["upload_id"]) for c in candidates]
            observed_clients = [uid[0] for uid in observed_ids]
            if (not cfg.buffer_size <= len(candidates) <= 2*cfg.buffer_size
                    or len(set(observed_clients)) != len(observed_clients)
                    or completed & set(observed_ids)
                    or not set(ids) <= set(observed_ids)):
                raise AssertionError("candidate upload conservation failed")
            order = [(c["completed_at"], uid[0]) for c, uid in zip(candidates, observed_ids)]
            if order != sorted(order):
                raise AssertionError("candidate completion order changed")
            good, bad = [], []
            releases_so_far = len(used) // cfg.buffer_size
            for candidate, uid in zip(candidates, observed_ids):
                cid = uid[0]
                if not 0 <= cid < cfg.n_clients:
                    raise AssertionError("invalid candidate client")
                rate = (counts[cid] + cfg.prior_releases*cfg.buffer_size/cfg.n_clients) / (releases_so_far + cfg.prior_releases)
                future = min(cfg.horizon-releases_so_far, max(1, math.ceil(rate*(cfg.horizon-releases_so_far))))
                allowance = max(0., cfg.epsilon-conversion-spent[cid]) / future
                allowed = allowance >= target
                if (type(candidate["allowed"]) is not bool or candidate["allowed"] != allowed
                        or not math.isclose(allowance, candidate["forecast_allowance"], rel_tol=1e-12, abs_tol=1e-14)
                        or not candidate["started_at"] < candidate["completed_at"] <= attempt["time"]
                        or not 0 <= candidate["source_version"] <= releases_so_far):
                    raise AssertionError("admission depends on an incorrect public allowance")
                (good if allowed else bad).append(uid)
            fallback = max(0, cfg.buffer_size-len(good))
            first_full = candidates[cfg.buffer_size-1]["completed_at"]
            wait_limit = first_full + deferral["extra_wait_fraction"]*(first_full-event["started_at"])
            if (ids != good+bad[:fallback] or len(good)>cfg.buffer_size
                    or event["fallback_count"] != fallback
                    or not math.isclose(event["first_full_time"], first_full, rel_tol=1e-12)
                    or not math.isclose(event["wait_limit"], wait_limit, rel_tol=1e-12)
                    or not event["started_at"] <= first_full <= attempt["time"] <= wait_limit+1e-12):
                raise AssertionError("bounded deferral selection or clock failed")
        completed.update(observed_ids)
        sigma = attempt["actual_sigma_over_C"]
        if payload.get("noise_location", "committee" if payload["arm"] == "committee_forecast" else "client") == "client":
            values = [starts[uid]["sigma_over_C"] for uid in ids]
            actual = math.sqrt(math.fsum(x*x for x in values) / cfg.buffer_size)
            if values != attempt["job_start_sigmas_over_C"] or not math.isclose(sigma, actual, rel_tol=1e-12):
                raise AssertionError("changed upload-time noise or incorrect aggregate variance")
        cost = subsampled_gaussian_rdp(cfg.q, sigma / sensitivity, cfg.alpha)
        costs = [cost] * len(clients)
        if replay is not None:
            weights = replay.weights(clients, len(used) // cfg.buffer_size, sigma,
                                     weight_policy["min_weight"], weight_policy["max_weight"])
            costs = [subsampled_gaussian_rdp(cfg.q, sigma / w / sensitivity, cfg.alpha) for w in weights]
            if (sigma != payload["weighted_sigma_over_C"] or attempt.get("weights") is None
                    or not np.allclose(weights, attempt["weights"], rtol=1e-12, atol=0)):
                raise AssertionError("release weights do not follow from the public ledgers")
            cost = max(costs)
        failing = [cid for cid, c in zip(clients, costs) if c > cfg.epsilon - conversion - spent[cid]] if enforce else []
        if failing != attempt["failing_clients"] or attempt["opened"] != (not failing):
            raise AssertionError("incorrect release-admission decision")
        if not failing:
            row = opened.get(attempt["attempt"])
            if row is None or list(map(tuple, row["upload_ids"])) != ids or used & set(ids):
                raise AssertionError("missing or repeated release")
            if row["clients"] != clients or not math.isclose(cost, row["rdp_charge"], rel_tol=1e-12):
                raise AssertionError("wrong charged clients or charge")
            if "secure_aggregation" in row:
                # A real committee release may only add noise: m/h_min variance and rounding up.
                if row["effective_sigma_over_C"] < sigma * (1 - 1e-12):
                    raise AssertionError("committee released less noise than the policy charged")
            elif "effective_sigma_over_C" in row and not math.isclose(
                    row["effective_sigma_over_C"], 0. if noise_free else sigma*math.sqrt(inflation),
                    rel_tol=1e-12):
                raise AssertionError("incorrect all-honest aggregate-noise scale")
            if replay is not None and not np.allclose(costs, row["rdp_charges"], rtol=1e-12, atol=0):
                raise AssertionError("wrong weighted charges")
            spent[clients] += costs
            counts[clients] += 1
            used.update(ids)
            if enforce and np.max(spent + conversion) > cfg.epsilon + 1e-9:
                raise AssertionError("prefix cap violated")
    outstanding = set(map(tuple, payload["unfinished_upload_ids"]))
    if (outstanding & completed or len(outstanding) != len(payload["unfinished_upload_ids"])
            or payload["jobs_completed"] != len(completed)
            or payload["jobs_started"] != len(completed) + payload["jobs_cancelled"] + len(outstanding)
            or payload["successful_releases"] != len(opened)
            or not np.array_equal(counts, payload["per_client_charges"])
            or not np.allclose(spent, payload["per_client_rdp_spent"], rtol=1e-12, atol=1e-12)):
        raise AssertionError("ledger or job conservation failed")
    return {"passed": True, "successful_releases": len(opened),
            "max_reference_epsilon": float(np.max(np.where(counts > 0, spent + conversion, 0.))),
            "completed_unused_uploads": len(completed - used), "used_uploads": len(used),
            "unfinished_jobs": len(outstanding), "retired_clients": len(payload["retired_at_stop"])}
