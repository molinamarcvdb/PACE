"""FL orchestration: sync vs async vs DP-FTRL with latency-based selection."""

from __future__ import annotations

import copy
import hashlib
import os
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .client import run_client
from .inflight import InFlightScheduler
from .model import CelebaCNN, CifarCNN, DistilBertLinear, FemnistCNN, MnistCNN, PretrainedLinear, PretrainedMLP, PurchaseMLP, count_params, get_model_params, set_model_params
from .noise import sample_committee_share_sum, sample_discrete_gaussian, sample_gaussian_reference_sum
from .privacy import (
    AdaptiveGDPBudget,
    ClientPrivacyLedger,
    DistributedGDPBudget,
    PrivacyBudget,
    calibrate_noise_multiplier,
    calibrate_sigma_local,
    compute_tree_epsilon,
)
from .server import aggregate, apply_update, dequantize_and_average
from .tree_aggregation import EfficientTreeAggregator


@dataclass
class FLConfig:
    n_clients: int = 20
    n_selected: int = 10          # k clients per round (ALWAYS matched)
    n_rounds: int = 50
    local_epochs: int = 1
    local_lr: float = 0.01
    clip_norm: float = 1.0
    target_epsilon: float = 8.0
    target_delta: float = 1e-5
    mode: str = "sync"            # "sync" | "async" | "async_capped" | "async_adaptive" | "distributed_adaptive" | "dpftrl_async"
    # "round_selection" preserves old arrival-ranked, fresh-update studies.
    # "in_flight" keeps unfinished jobs and their fetched models across
    # releases. Supports committee/curator and preannounced fixed-K client
    # shares, not the legacy post-buffer-resized client-share implementation.
    buffering_mode: str = "round_selection"
    # Async latency model: client i has base rate from LogNormal
    latency_log_std: float = 1.5  # higher = more heterogeneous speeds
    # Latency distribution. "lognormal" (default, heavy-tailed; bulk slow,
    # long fast tail) or "truncnormal" (symmetric bell around 1, bulk in
    # the medium range, both tails finite). The latency_log_std parameter
    # is reused as the std for truncnormal too.
    latency_dist: str = "lognormal"
    num_levels: int = 2**15       # quantization levels
    exact_noise: bool = False
    seed: int = 42
    # DP-FTRL specific
    participation_cap: int | None = None  # T_max; defaults to n_rounds*n_selected//n_clients
    min_separation: int = 0               # min rounds between same client participations
    # Distributed adaptive GDP specific
    spending_policy: str = "retire_median"  # "fixed"|"min"|"harmonic"|"capped_median"|"retire_median"
    retirement_threshold: float = 0.05      # θ as fraction of μ²_budget
    # Dataset and heterogeneity
    dataset: str = "mnist"                  # "mnist" | "cifar10" | "femnist" | "celeba"
    partition: str = "iid"                  # "iid" | "dirichlet" | "pathological" | "natural"
    dirichlet_alpha: float = 0.5            # Dir concentration (<1 = more pathological)
    classes_per_client: int = 2             # For pathological: k classes each client holds
    correlated_partition: bool = False      # Correlate Dirichlet partition with latency
    use_ema: bool = False                   # Maintain EMA shadow model
    ema_alpha: float = 0.9                  # EMA decay rate
    # LiRA support: excluded clients submit zero updates
    excluded_clients: set[int] = field(default_factory=set)
    # Wall-clock time budget: if set, stop after cumulative round_time
    # exceeds this value (in the same units as latency samples). n_rounds
    # becomes an upper bound; set it large enough so the run terminates
    # by time_budget under every policy being compared.
    time_budget: float | None = None
    # Privacy-budget stop: if set, stop when sum_i μ²_spent[i] reaches this
    # fraction of n_clients × μ²_budget. Useful for "time-to-full-spend"
    # comparisons: set n_rounds generously and let each policy run until it
    # has consumed the same privacy. E.g. 0.99 = stop when 99% of the total
    # system privacy budget is spent.
    budget_stop_fraction: float | None = None
    # Apply Poisson-subsampling amplification to noise calibration: σ shrinks
    # by factor q = n_selected/n_clients. This is an *approximate* benefit
    # (true amplification holds for Poisson sampling, not our latency-based
    # selection). Off by default; turn on as a utility benchmark.
    amplify_by_sampling: bool = False
    # Committee buffer-then-subsample. When set to K > n_selected, the first
    # K clients to arrive form a buffer; the committee subsamples from it to
    # actually aggregate. None disables (K = n_selected, current behavior).
    buffer_size: int | None = None
    # How the committee subsamples the buffer once it fills:
    #   "poisson" (default): each buffered client independently included
    #     with probability n_selected/buffer_size (random round size,
    #     expected size n_selected). RDP accounted with the exact
    #     Poisson-subsampled Gaussian bound (Mironov, Talwar & Zhang 2019),
    #     no substitution needed. For the same target (epsilon, delta), this
    #     requires exactly half the noise multiplier of "fixed_size" at a
    #     matched sampling rate, for the Gaussian mechanism under add/remove
    #     (Lebeda, Regehr, Kamath & Steinke 2024).
    #   "fixed_size": exactly n_selected clients drawn uniformly without
    #     replacement (deterministic round size, no round-to-round size
    #     variance). Kept for the appendix comparison against "poisson";
    #     accounted with the same Poisson-subsampled Gaussian bound as a
    #     conservative stand-in unless a WOR-specific accountant is wired in
    #     (see rdp_accounting.subsampled_gaussian_rdp_wor).
    subsample_mode: str = "poisson"
    # When True, the distributed_adaptive budget's safety cap and retirement
    # are driven by exact composed Renyi accounting rather than the GDP
    # scalar (see DistributedGDPBudget.use_rdp_safety); reported epsilon
    # becomes the rigorous RDP number too. False reproduces prior behaviour
    # exactly. Lets an experiment compare "claimed epsilon under the GDP
    # shortcut" against "claimed epsilon under exact accounting" at matched
    # configuration, e.g. for the canary audit.
    use_rdp_safety: bool = False
    # PLD-driven cap/retirement/reporting (see DistributedGDPBudget.use_pld_safety).
    use_pld_safety: bool = False
    # Fixed-schedule CLT-GDP comparison mode. Adaptive buffer-aware ledgers
    # use the RDP path instead (see DistributedGDPBudget.use_clt_gdp).
    use_clt_gdp: bool = False
    # Enforce the per-client privacy cap independently of accountant choice.
    # None keeps the legacy mapping (unsafe_fixed is uncapped; other policies
    # are capped).  New controlled comparisons should pass this explicitly.
    enforce_privacy_cap: bool | None = None
    # Enforce with the paper's fixed-order Renyi filter (DistributedGDPBudget.filter_cap).
    filter_cap: str | None = None
    # FedAvgM server-side update: new_global = global + server_lr * velocity,
    # velocity = server_momentum * velocity + delta_avg. Defaults reproduce
    # plain FedAvg (lr=1, momentum=0). Setting momentum=0.9, lr=1.0 matches
    # the standard DP-FL recipe used by Kairouz et al. 2021.
    server_lr: float = 1.0
    server_momentum: float = 0.0
    # Legacy client-share variance multiplier. In committee-share mode the
    # corresponding all-live multiplier is computed from live_privatisers /
    # honest_live_floor, so this field does not alter committee draws.
    noise_overhead: float = 1.0
    # Noise law used by the functional distributed-adaptive simulator.
    # "clients" preserves historical experiments in which every eligible
    # client adds a share. "committee" instead sums one independent share
    # from each live privatiser after aggregating the clients' integer updates.
    # "trusted_curator" draws a single exact lattice Gaussian after summation,
    # with the same quantised sensitivity but no share-convolution correction.
    # "client_fixed_k" fixes each honest client's lattice share before any
    # job starts. Only full K buffers open; zero-inclusion uploads add noise too.
    # None of these settings simulates encryption or committee communication.
    noise_share_source: str = "clients"
    # Experiment-only clipped/quantised utility control. The RDP ledger
    # determines the reference eligibility schedule, but NO DP is claimed.
    experimental_noiseless_control: bool = False
    # Accuracy-only surrogate: replace the independent discrete shares by
    # their continuous Gaussian-reference sum. Keep the lattice ledger for
    # calibration/scheduling, without certifying this approximate sampler.
    experimental_gaussian_reference: bool = False
    # Dedicated utility experiment: bounded post-buffer planning, with the
    # same fixed-order RDP cap in the fixed-share and committee arms.
    experimental_buffer_noise_limit: float | None = None
    committee_size: int = 8
    honest_live_floor: int = 6
    live_privatisers: int | None = None
    # Minimum number of charged clients required to release a round, the
    # cohort size of the samplable-anonymous-aggregation primitive. Rounds
    # with fewer eligible clients are skipped entirely (no update, no charge)
    # rather than releasing an essentially noise-only aggregate. None keeps
    # the legacy behaviour of releasing whatever is left, which at the end of
    # a campaign collapses the model once retirement has drained the buffer.
    min_eligible: int | None = None
    # Canary-audit instrumentation. When enabled, retain the released
    # aggregate delta and the resulting model delta for every successful
    # round. Disabled by default because ordinary experiments need only the
    # final model. The vectors are detached to CPU immediately.
    record_model_deltas: bool = False

    def __post_init__(self) -> None:
        if self.experimental_buffer_noise_limit is not None and (
            not math.isfinite(self.experimental_buffer_noise_limit)
            or self.experimental_buffer_noise_limit < 1
            or not self.experimental_gaussian_reference
            or self.spending_policy != "fixed" or self.enforce_privacy_cap is not True
            or self.retirement_threshold != 0 or self.min_eligible != self.buffer_size
            or (self.noise_share_source == "client_fixed_k"
                and self.experimental_buffer_noise_limit != 1)
        ):
            raise ValueError("bounded-noise experiment requires full-buffer capped Gaussian reference")
        if self.buffering_mode not in ("round_selection", "in_flight"):
            raise ValueError("unknown buffering_mode")
        if self.buffering_mode == "in_flight" and (
            self.mode != "distributed_adaptive" or self.buffer_size is None
            or self.subsample_mode != "poisson"
            or self.noise_share_source not in ("committee", "trusted_curator", "client_fixed_k")
        ):
            raise ValueError(
                "in_flight requires buffered Poisson aggregate or fixed-K noise; "
                "legacy upload-time client-share resizing is not supported")
        if self.experimental_noiseless_control and (
            self.noise_share_source != "trusted_curator"
            or self.spending_policy != "fixed"
            or self.enforce_privacy_cap is not True
        ):
            raise ValueError("noiseless control requires a fixed capped curator reference")
        if self.experimental_gaussian_reference and (
            self.mode != "distributed_adaptive"
            or self.noise_share_source not in ("committee", "client_fixed_k")
            or self.experimental_noiseless_control
        ):
            raise ValueError("Gaussian-reference utility mode requires committee or fixed-K client noise")
        if self.noise_share_source not in ("clients", "committee", "trusted_curator", "client_fixed_k"):
            raise ValueError("unknown noise_share_source")
        if self.noise_share_source in ("committee", "trusted_curator", "client_fixed_k"):
            if self.mode != "distributed_adaptive":
                raise ValueError("committee noise requires distributed_adaptive mode")
            if not self.use_rdp_safety or self.subsample_mode != "poisson":
                raise ValueError("committee noise requires Poisson RDP accounting")
        if self.noise_share_source == "trusted_curator" and not self.exact_noise:
            raise ValueError("trusted_curator requires exact_noise")
        if self.noise_share_source == "client_fixed_k" and (
            self.buffer_size is None or self.min_eligible != self.buffer_size
            or self.spending_policy != "fixed" or not self.exact_noise
            or self.enforce_privacy_cap is not True or self.noise_overhead != 1
        ):
            raise ValueError(
                "client_fixed_k requires exact fixed-policy noise, enforced caps, "
                "min_eligible=buffer_size, and noise_overhead=1 (all clients honest)")
        if self.noise_share_source == "committee":
            live = (self.committee_size if self.live_privatisers is None
                    else self.live_privatisers)
            if not 1 <= self.honest_live_floor <= live <= self.committee_size:
                raise ValueError(
                    "require 1 <= honest_live_floor <= live_privatisers <= committee_size"
                )
        if self.buffer_size is not None:
            if self.buffer_size < self.n_selected:
                raise ValueError(
                    f"buffer_size ({self.buffer_size}) must be >= "
                    f"n_selected ({self.n_selected})"
                )
            if self.buffer_size > self.n_clients:
                raise ValueError(
                    f"buffer_size ({self.buffer_size}) must be <= "
                    f"n_clients ({self.n_clients})"
                )
            if self.amplify_by_sampling:
                raise ValueError(
                    "amplify_by_sampling and buffer_size are mutually "
                    "exclusive: the former claims unenforced amplification, "
                    "the latter enforces it via committee subselection."
                )
            # Buffer subselection is only wired into async-style branches.
            # Reject silently-wrong combos with sync / capped / dpftrl.
            _supported = {"async", "async_adaptive", "distributed_adaptive"}
            if self.mode not in _supported:
                raise ValueError(
                    f"buffer_size is not supported for mode={self.mode!r}. "
                    f"Supported modes: {sorted(_supported)}."
                )


@dataclass(frozen=True)
class SimulationTrace:
    """Exogenous rates, per-round arrivals, and client-indexed secret coins.

    Reuse one trace across policy arms. A client keeps the same latency and
    coin in a given round even if different retirement decisions change the
    eligible buffer. The coin array is simulation-only and must not be
    exposed to a simulated server or used for privacy accounting. In
    in_flight mode, rows instead index each client's job sequence: latency
    draws are job durations and coins stay attached to those jobs. There is
    one extra row for jobs restarted after the final configured release.
    """

    latency_rates: np.ndarray
    latency_draws: np.ndarray
    inclusion_uniforms: np.ndarray


def make_simulation_trace(config: FLConfig) -> SimulationTrace:
    """Generate a paired trace independently of training/data RNG usage."""
    latency_rng = np.random.default_rng(
        np.random.SeedSequence([config.seed, 0xA771A1]))
    coin_rng = np.random.default_rng(
        np.random.SeedSequence([config.seed, 0xC01A]))
    rates = _generate_latency_rates(
        config.n_clients, config.latency_log_std, latency_rng,
        dist=config.latency_dist,
    )
    rows = config.n_rounds + int(config.buffering_mode == "in_flight")
    arrivals = latency_rng.exponential(
        scale=1.0 / rates, size=(rows, config.n_clients))
    coins = coin_rng.random((rows, config.n_clients))
    return SimulationTrace(rates, arrivals, coins)


@dataclass
class SimulationResults:
    """Collected metrics from one simulation run."""

    mode: str
    config: FLConfig
    round_accuracies: list[float] = field(default_factory=list)
    round_losses: list[float] = field(default_factory=list)
    # Successful releases only. Attempt-level curves above may also contain
    # carried-forward values for shortfalls, so they cannot define the
    # study's last-ten-successful-releases primary outcome by themselves.
    release_accuracies: list[float] = field(default_factory=list)
    release_attempt_indices: list[int] = field(default_factory=list)
    release_balanced_accuracy: list[float] = field(default_factory=list)
    release_min_class_accuracy: list[float] = field(default_factory=list)
    release_per_class_accuracy: list[list[float]] = field(default_factory=list)
    # Fairness metrics — populated round-by-round from per-class accuracy.
    # balanced_accuracy = mean over classes (NaN-class-safe);
    # min_class_accuracy = worst-served class. Useful when participation
    # heterogeneity correlates with class distribution (Dirichlet+correlated).
    round_balanced_accuracy: list[float] = field(default_factory=list)
    round_min_class_accuracy: list[float] = field(default_factory=list)
    # Optional: full per-class accuracy curve (list of lists, one per round).
    # Verbose; useful for diagnostic plots, omit if memory matters.
    round_per_class_accuracy: list[list[float]] = field(default_factory=list)
    per_client_participation: list[int] = field(default_factory=list)
    # Rounds in which the client's own inclusion coin actually placed its
    # update in the aggregate. Under client-side self-sampling this is about
    # q times per_client_participation, which counts *charged* rounds.
    per_client_contributions: list[int] = field(default_factory=list)
    per_client_epsilon: dict[int, float] = field(default_factory=dict)
    # The active accountant, not the legacy zCDP comparison ledger above.
    active_accountant_epsilon: dict[int, float] = field(default_factory=dict)
    client_class_counts: list[dict[int, int]] = field(default_factory=list)
    initial_model_sha256: str = ""
    partition_sha256: str = ""
    model_dimension: int = 0
    contributors_per_round: list[list[int]] = field(default_factory=list)
    denied_clients_per_round: list[list[int]] = field(default_factory=list)
    noise_multiplier_per_round: list[float] = field(default_factory=list)
    inclusion_rate_per_round: list[float] = field(default_factory=list)
    release_time_per_round: list[float] = field(default_factory=list)
    # In-flight diagnostics; per-release entries align with charged clients.
    source_model_versions_per_round: list[list[int]] = field(default_factory=list)
    update_staleness_per_round: list[list[int]] = field(default_factory=list)
    upload_ids_per_round: list[list[tuple[int, int]]] = field(default_factory=list)
    job_start_times_per_round: list[list[float]] = field(default_factory=list)
    job_completion_times_per_round: list[list[float]] = field(default_factory=list)
    # All completed buffers, including ones discarded before a charge.
    completed_uploads_per_attempt: list[list[tuple[int, int]]] = field(default_factory=list)
    jobs_started: int = 0
    jobs_completed: int = 0
    jobs_cancelled: int = 0
    unfinished_upload_ids: list[tuple[int, int]] = field(default_factory=list)
    unfinished_work_fraction: float = 0.
    unfinished_selected_work_fraction: float = 0.
    buffer_noise_experiment: dict = field(default_factory=dict)
    system_epsilon: float = 0.0
    assumed_epsilon: float = 0.0
    final_accuracy: float = 0.0
    final_model_params: torch.Tensor | None = None
    # Optional transcript for intermediate-release canary auditing. Entries
    # correspond to successful releases; model_delta_rounds stores their
    # one-based protocol round indices in case some rounds were skipped.
    released_aggregate_deltas: list[torch.Tensor] = field(default_factory=list)
    model_deltas: list[torch.Tensor] = field(default_factory=list)
    model_delta_rounds: list[int] = field(default_factory=list)
    latency_rates: np.ndarray | None = None
    # DP-FTRL specific
    ftrl_guaranteed_epsilon: float = 0.0
    participation_cap: int = 0
    clients_capped: list[int] = field(default_factory=list)
    # Adaptive GDP specific
    adaptive_gdp_epsilon: dict[int, float] = field(default_factory=dict)
    adaptive_budget_spent: list[float] = field(default_factory=list)
    adaptive_epsilon_trajectory: list[list[tuple[int, float]]] = field(default_factory=list)
    # Distributed adaptive specific
    spending_policy: str = ""
    per_round_mu_sq: list[float] = field(default_factory=list)
    per_round_active_size: list[int] = field(default_factory=list)
    per_round_retired_count: list[int] = field(default_factory=list)
    retired_clients_per_round: list[list[int]] = field(default_factory=list)
    # Wall-clock time tracking (in arbitrary latency units)
    per_round_time: list[float] = field(default_factory=list)
    # Per-round active buffer (clients that actually participated). Lets
    # downstream tools reconstruct per-client cumulative-ε trajectories for
    # zCDP-only modes (sync / async / async_capped / dpftrl_async) where
    # adaptive_epsilon_trajectory is not populated.
    participants_per_round: list[list[int]] = field(default_factory=list)
    # ρ per round used for zCDP composition (needed to convert participation
    # counts back into ε for non-GDP modes).
    system_rho_per_round: float = 0.0
    # Pareto-style "time/accuracy at full-spend" markers: recorded at the
    # first round where max over per-client epsilons reaches target_epsilon.
    # Default -1.0 means the budget was never fully spent.
    wall_clock_to_budget: float = -1.0
    accuracy_at_budget: float = -1.0
    round_at_budget: int = -1
    # Total-budget-consumption markers: wall-clock and round at which
    # sum_i μ²_spent[i] first reaches 95% / 100% of n_clients × μ²_budget.
    # Policy-agnostic measure of "how much privacy was actually spent".
    wall_clock_to_95pct_spent: float = -1.0
    round_at_95pct_spent: int = -1
    accuracy_at_95pct_spent: float = -1.0
    wall_clock_to_100pct_spent: float = -1.0
    round_at_100pct_spent: int = -1
    accuracy_at_100pct_spent: float = -1.0
    final_frac_spent: float = 0.0


def _partition_data(
    dataset: torch.utils.data.Dataset,
    n_clients: int,
    rng: np.random.Generator,
) -> list[Subset]:
    """IID partition of dataset among n_clients."""
    indices = rng.permutation(len(dataset)).tolist()
    shard_size = len(dataset) // n_clients
    return [
        Subset(dataset, indices[i * shard_size : (i + 1) * shard_size])
        for i in range(n_clients)
    ]


def _partition_data_dirichlet(
    dataset: torch.utils.data.Dataset,
    n_clients: int,
    rng: np.random.Generator,
    alpha: float = 0.5,
) -> list[Subset]:
    """Non-IID partition using Dirichlet distribution (Yurochkin et al., 2019).

    For each class, samples n_clients proportions from Dir(alpha) and assigns
    samples proportionally. Low alpha → pathological; high alpha → near-IID.

    Reference:
        Yurochkin, M., Nguyen, M., & Ho, S. (2019). Sequential Bayesian
        Personalized Federated Learning. arXiv:1907.08267.

    Args:
        dataset: Source dataset with .targets or .targets attribute.
        n_clients: Number of clients.
        rng: NumPy random generator.
        alpha: Dirichlet concentration parameter. Common values:
            - alpha=0.1: pathological (standard in FedProx, SCAFFOLD papers)
            - alpha=0.5: moderate heterogeneity
            - alpha=1.0: mild heterogeneity
            - alpha=10.0: near-IID
    """
    # Get labels - handle TensorDataset, Tensor, and array
    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    elif hasattr(dataset, 'tensors'):
        # TensorDataset: second tensor is labels
        targets = dataset.tensors[1]
    else:
        raise ValueError("Cannot extract targets from dataset")
    if hasattr(targets, 'numpy'):
        targets = targets.numpy()
    targets = np.array(targets)
    num_classes = len(np.unique(targets))

    # Build class → indices mapping
    class_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # For each class, sample Dirichlet to get client proportions
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]

    for c in range(num_classes):
        # Dirichlet over n_clients categories
        proportions = rng.dirichlet(np.full(n_clients, alpha))
        # Split this class's indices according to proportions
        idx_c = class_indices[c]
        rng.shuffle(idx_c)
        cumsum = np.cumsum(proportions) * len(idx_c)
        cumsum = cumsum.astype(int)
        cumsum[-1] = len(idx_c)  # numerical rounding must not drop a sample

        start = 0
        for client_id in range(n_clients):
            end = cumsum[client_id]
            client_indices[client_id].extend(idx_c[start:end].tolist())
            start = end

    return [Subset(dataset, indices) for indices in client_indices]


def _partition_data_dirichlet_correlated(
    dataset: torch.utils.data.Dataset,
    n_clients: int,
    rng: np.random.Generator,
    alpha: float,
    latency_rates: np.ndarray,
) -> list[Subset]:
    """Dirichlet partition correlated with latency.

    Clients are sorted by latency rate (fast first). Each class is
    assigned a "center" client index proportional to its class index.
    The Dirichlet concentration is highest at the center and decays
    away, so fast clients get the first classes and slow clients get
    the last classes. This creates a correlation between participation
    frequency and data distribution: when fast clients retire, their
    classes leave the pool.
    """
    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    elif hasattr(dataset, 'tensors'):
        targets = dataset.tensors[1]
    else:
        # Fallback: iterate dataset to extract labels (e.g., CelebASmiling)
        targets = [dataset[i][1] for i in range(len(dataset))]
    if hasattr(targets, 'numpy'):
        targets = targets.numpy()
    targets = np.array(targets)
    num_classes = len(np.unique(targets))

    class_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # Sort clients by latency rate: index 0 = fastest
    client_order = np.argsort(-latency_rates)  # descending rate = fastest first
    # inverse mapping: rank_of[client_id] = position in sorted order
    rank_of = np.empty(n_clients, dtype=int)
    for rank, cid in enumerate(client_order):
        rank_of[cid] = rank

    client_indices: list[list[int]] = [[] for _ in range(n_clients)]

    for c in range(num_classes):
        # Center this class on a client rank proportional to class index
        center_rank = int((c / num_classes) * n_clients)
        center_rank = min(center_rank, n_clients - 1)

        # Build concentration vector: high at center, decays with distance
        # Use alpha as base concentration, boost at center
        concentrations = np.full(n_clients, alpha * 0.1)  # low baseline
        for cid in range(n_clients):
            dist = abs(rank_of[cid] - center_rank)
            # Gaussian-like decay: clients near center get high concentration
            concentrations[cid] = alpha * 0.1 + alpha * 5.0 * np.exp(
                -0.5 * (dist / max(n_clients * 0.15, 1)) ** 2)

        proportions = rng.dirichlet(concentrations)

        idx_c = class_indices[c]
        rng.shuffle(idx_c)
        cumsum = np.cumsum(proportions) * len(idx_c)
        cumsum = cumsum.astype(int)
        cumsum[-1] = len(idx_c)  # numerical rounding must not drop a sample

        start = 0
        for client_id in range(n_clients):
            end = cumsum[client_id]
            client_indices[client_id].extend(idx_c[start:end].tolist())
            start = end

    # Ensure every client has at least one sample (important for
    # datasets with few classes like CelebA binary)
    all_indices = list(range(len(targets)))
    for cid in range(n_clients):
        if not client_indices[cid]:
            # Steal one random sample from the largest client
            largest = max(range(n_clients), key=lambda c: len(client_indices[c]))
            donated = client_indices[largest].pop()
            client_indices[cid].append(donated)

    return [Subset(dataset, indices) for indices in client_indices]


def _partition_data_pathological(
    dataset: torch.utils.data.Dataset,
    n_clients: int,
    rng: np.random.Generator,
    classes_per_client: int = 2,
) -> list[Subset]:
    """Pathological non-IID partition: each client gets exactly k classes.

    Reference:
        McMahan, B., Moore, E., Ramage, D., Hampson, S., & Arcas, B. A. (2017).
        Communication-efficient learning of deep networks from decentralized data.
        AISTATS 2017. (Original FedAvg paper used 2 classes per client on MNIST).

    Args:
        dataset: Source dataset.
        n_clients: Number of clients.
        rng: NumPy random generator.
        classes_per_client: Number of classes each client holds (default=2).
            With 10 classes and k=2, each client sees only 20% of the label space.
    """
    targets = dataset.targets
    if hasattr(targets, 'numpy'):
        targets = targets.numpy()
    targets = np.array(targets)
    num_classes = len(np.unique(targets))

    # Sort indices by class
    sorted_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # Assign classes to clients (cycle through if more clients than combinations)
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]

    for client_id in range(n_clients):
        # Deterministic class assignment for this client
        assigned_classes = [
            (client_id * classes_per_client + i) % num_classes
            for i in range(classes_per_client)
        ]

        for c in assigned_classes:
            # Split each class equally among clients that share it
            idx_c = sorted_indices[c]
            n_shards = n_clients // classes_per_client + 1
            shard_size = len(idx_c) // n_shards
            start = (client_id % n_shards) * shard_size
            end = start + shard_size if start + shard_size < len(idx_c) else len(idx_c)
            client_indices[client_id].extend(idx_c[start:end].tolist())

    return [Subset(dataset, indices) for indices in client_indices]


def _load_femnist(
    n_clients: int,
    rng: np.random.Generator,
    data_dir: str = "./data/femnist",
) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, list[Subset]]:
    """Load FEMNIST from LEAF preprocessed JSON files.

    Downloads and preprocesses if not present.  Returns
    (train_dataset, test_dataset, natural_partitions) where
    natural_partitions assigns each writer to one client.
    If n_clients < num_writers, writers are merged into n_clients groups.
    """
    import json
    import os
    from torchvision import transforms

    json_dir = os.path.join(data_dir, "train")

    if not os.path.isdir(json_dir):
        # Download and preprocess LEAF FEMNIST
        os.makedirs(data_dir, exist_ok=True)
        print(f"FEMNIST data not found at {data_dir}. Downloading via LEAF...")
        import subprocess
        leaf_dir = os.path.join(data_dir, "leaf")
        if not os.path.isdir(leaf_dir):
            subprocess.run(
                ["git", "clone", "--depth", "1",
                 "https://github.com/TalwalkarLab/leaf.git", leaf_dir],
                check=True,
            )
        femnist_dir = os.path.join(leaf_dir, "data", "femnist")
        subprocess.run(
            ["bash", os.path.join(femnist_dir, "preprocess.sh"),
             "-s", "niid", "--sf", "0.1", "-k", "0", "-t", "sample", "--smplseed", "42"],
            cwd=femnist_dir, check=True,
        )
        # Copy processed JSON to our data dir
        import shutil
        for split in ("train", "test"):
            src = os.path.join(femnist_dir, "data", split)
            dst = os.path.join(data_dir, split)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
        print("FEMNIST download complete.")

    # Load JSON files
    # LEAF FEMNIST: pixels in [0,1], white background (mean ~0.96).
    # We invert (1 - x) to get black background like standard MNIST,
    # then normalize to mean ~0 std ~1.
    all_x, all_y = [], []
    user_indices = {}  # user_id -> list of indices
    idx = 0

    for split in ("train",):
        split_dir = os.path.join(data_dir, split)
        for fname in sorted(os.listdir(split_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(split_dir, fname)) as f:
                data = json.load(f)
            for user_id in data["users"]:
                user_data = data["user_data"][user_id]
                xs = user_data["x"]
                ys = user_data["y"]
                start = idx
                for x_raw, y in zip(xs, ys):
                    # FEMNIST: x is a flat 784-dim list, reshape to 28x28
                    # Invert: LEAF uses white bg (1.0), we want black bg (0.0)
                    img = 1.0 - torch.tensor(x_raw, dtype=torch.float32).view(1, 28, 28)
                    all_x.append(img)
                    all_y.append(int(y))
                    idx += 1
                user_indices[user_id] = list(range(start, idx))

    # Build datasets — normalize after inversion
    # After inversion: mean ≈ 0.04, std ≈ 0.16 (mostly black background)
    all_x = torch.stack(all_x)
    # Normalize to ~zero mean, ~unit std (same convention as MNIST)
    mean = all_x.mean()
    std = all_x.std()
    all_x = (all_x - mean) / (std + 1e-6)
    all_y = torch.tensor(all_y, dtype=torch.long)

    # Remap labels to contiguous 0..num_classes-1
    # (LEAF may produce non-contiguous labels depending on subsampling)
    unique_labels = torch.unique(all_y, sorted=True)
    label_map = {int(old): new for new, old in enumerate(unique_labels)}
    all_y = torch.tensor([label_map[int(y)] for y in all_y], dtype=torch.long)
    num_classes = len(unique_labels)
    print(f"  FEMNIST: {num_classes} classes (remapped to 0..{num_classes-1}), "
          f"label range in data: {int(all_y.min())}..{int(all_y.max())}")

    train_dataset = torch.utils.data.TensorDataset(all_x, all_y)
    # Attach .targets so Dirichlet partitioner can access labels
    train_dataset.targets = all_y
    print(f"  FEMNIST loaded: {len(train_dataset)} samples, {len(user_indices)} writers, "
          f"pixel stats after norm: mean={all_x.mean():.4f}, std={all_x.std():.4f}")

    # Test set: load from test split, apply same inversion + normalization
    test_x, test_y = [], []
    test_dir = os.path.join(data_dir, "test")
    if os.path.isdir(test_dir):
        for fname in sorted(os.listdir(test_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(test_dir, fname)) as f:
                data = json.load(f)
            for user_id in data["users"]:
                for x_raw, y in zip(data["user_data"][user_id]["x"],
                                     data["user_data"][user_id]["y"]):
                    img = 1.0 - torch.tensor(x_raw, dtype=torch.float32).view(1, 28, 28)
                    test_x.append(img)
                    test_y.append(int(y))
    if test_x:
        test_x = torch.stack(test_x)
        # Use same mean/std from training set for normalization
        test_x = (test_x - mean) / (std + 1e-6)
        # Remap test labels using same mapping (skip unknown labels)
        test_y_mapped = torch.tensor(
            [label_map.get(int(y), 0) for y in test_y], dtype=torch.long)
        test_dataset = torch.utils.data.TensorDataset(test_x, test_y_mapped)
    else:
        # Fallback: use 10% of train as test
        n_test = len(train_dataset) // 10
        train_dataset, test_dataset = torch.utils.data.random_split(
            train_dataset, [len(train_dataset) - n_test, n_test])

    # Natural partition: assign writers to clients
    writers = list(user_indices.keys())
    rng.shuffle(writers)

    if n_clients <= len(writers):
        # Subsample writers
        selected = writers[:n_clients]
        natural_partitions = [
            Subset(train_dataset, user_indices[w]) for w in selected
        ]
    else:
        # Merge writers into n_clients groups
        partitions_idx = [[] for _ in range(n_clients)]
        for i, w in enumerate(writers):
            partitions_idx[i % n_clients].extend(user_indices[w])
        natural_partitions = [Subset(train_dataset, idx) for idx in partitions_idx]

    # Store num_classes on the dataset for model construction
    train_dataset.num_classes = num_classes
    return train_dataset, test_dataset, natural_partitions


def _load_celeba(
    n_clients: int,
    rng: np.random.Generator,
    data_dir: str = "./data/celeba",
) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, list[Subset]]:
    """Load CelebA for binary classification (smiling attribute).

    Uses torchvision CelebA.  Natural partition groups images by identity.
    """
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((84, 84)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = datasets.CelebA(
        root="data", split="train", target_type="attr",
        download=False, transform=transform,
    )
    test_dataset = datasets.CelebA(
        root="data", split="test", target_type="attr",
        download=False, transform=transform,
    )

    # Target: "Smiling" attribute (index 31)
    smiling_idx = 31

    class CelebASmiling(torch.utils.data.Dataset):
        def __init__(self, base_dataset):
            self.base = base_dataset

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            img, attrs = self.base[idx]
            label = int(attrs[smiling_idx])
            return img, label

    train_ds = CelebASmiling(train_dataset)
    test_ds = CelebASmiling(test_dataset)

    # Natural partition: group by identity
    # CelebA identity attr is at index 0 of identity file
    identity_attr = train_dataset.identity  # tensor of shape (n,)
    identities = {}
    for i in range(len(train_ds)):
        cid = int(identity_attr[i])
        identities.setdefault(cid, []).append(i)

    # Merge identities into n_clients groups
    id_list = list(identities.keys())
    rng.shuffle(id_list)
    partitions_idx = [[] for _ in range(n_clients)]
    for i, cid in enumerate(id_list):
        partitions_idx[i % n_clients].extend(identities[cid])
    natural_partitions = [Subset(train_ds, idx) for idx in partitions_idx]

    return train_ds, test_ds, natural_partitions


def _create_dataloaders(
    n_clients: int,
    batch_size: int,
    rng: np.random.Generator,
    dataset: str = "mnist",
    partition: str = "iid",
    dirichlet_alpha: float = 0.5,
    classes_per_client: int = 2,
    latency_rates: np.ndarray | None = None,
    correlated_partition: bool = False,
) -> tuple[list[DataLoader], DataLoader, str]:
    """Create client dataloaders + a test loader.

    Returns:
        (client_loaders, test_loader, dataset_name, num_classes_or_none)
    """
    if dataset == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )
    elif dataset.startswith("emnist"):
        # Variants: "emnist" → balanced (47 classes); also "emnist_byclass" (62),
        # "emnist_bymerge" (47), "emnist_balanced" (47), "emnist_letters" (26),
        # "emnist_digits" (10), "emnist_mnist" (10). Torchvision stores EMNIST
        # images transposed wrt MNIST conventions, so we fix orientation.
        split = dataset.split("_", 1)[1] if "_" in dataset else "balanced"
        emnist_class_counts = {
            "byclass": 62, "bymerge": 47, "balanced": 47,
            "letters": 26, "digits": 10, "mnist": 10,
        }
        if split not in emnist_class_counts:
            raise ValueError(
                f"Unknown EMNIST split: {split!r}. "
                f"Choose from {list(emnist_class_counts)}.")
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.transpose(1, 2)),  # un-rotate EMNIST
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = datasets.EMNIST(
            root="./data", split=split, train=True,
            download=False, transform=transform,
        )
        test_dataset = datasets.EMNIST(
            root="./data", split=split, train=False,
            download=False, transform=transform,
        )
        # EMNIST "letters" labels are 1-indexed; remap to 0..25.
        if split == "letters":
            train_dataset.targets = train_dataset.targets - 1
            test_dataset.targets = test_dataset.targets - 1
        train_dataset.num_classes = emnist_class_counts[split]
    elif dataset in ("cifar10", "cifar10_pretrained", "cifar10_pretrained_mlp",
                     "cifar100_pretrained"):
        if dataset in ("cifar10_pretrained", "cifar10_pretrained_mlp",
                       "cifar100_pretrained"):
            # Use cached ResNet18 features if available, else extract + cache
            is_cifar100 = dataset == "cifar100_pretrained"
            ds_cls = datasets.CIFAR100 if is_cifar100 else datasets.CIFAR10
            cache_name = "cifar100" if is_cifar100 else "cifar10"
            cache_path = f"./data/{cache_name}_resnet18_features.pt"
            if os.path.exists(cache_path):
                cached = torch.load(cache_path, weights_only=True)
                train_dataset = torch.utils.data.TensorDataset(
                    cached["train_feats"], cached["train_labels"])
                test_dataset = torch.utils.data.TensorDataset(
                    cached["test_feats"], cached["test_labels"])
            else:
                transform = transforms.Compose([
                    transforms.Resize(224),
                    transforms.ToTensor(),
                    transforms.Normalize((0.485, 0.456, 0.406),
                                         (0.229, 0.224, 0.225)),
                ])
                raw_train = ds_cls(
                    root="./data", train=True, download=True, transform=transform)
                raw_test = ds_cls(
                    root="./data", train=False, download=True, transform=transform)
                device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
                print(f"  Extracting ResNet18 features for {cache_name} (once) on {device}...")
                train_feats, train_labels = PretrainedLinear.extract_features(
                    torch.utils.data.DataLoader(raw_train, batch_size=256, shuffle=False), device)
                test_feats, test_labels = PretrainedLinear.extract_features(
                    torch.utils.data.DataLoader(raw_test, batch_size=256, shuffle=False), device)
                torch.save({"train_feats": train_feats, "train_labels": train_labels,
                            "test_feats": test_feats, "test_labels": test_labels}, cache_path)
                print(f"  Cached to {cache_path}")
                train_dataset = torch.utils.data.TensorDataset(train_feats, train_labels)
                test_dataset = torch.utils.data.TensorDataset(test_feats, test_labels)
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465),
                                     (0.2023, 0.1994, 0.2010)),
            ])
            train_dataset = datasets.CIFAR10(
                root="./data", train=True, download=True, transform=transform
            )
            test_dataset = datasets.CIFAR10(
                root="./data", train=False, download=True, transform=transform
            )
    elif dataset == "purchase":
        # Purchase-100: 197K samples, 600 binary features, 100 classes
        # Standard MIA benchmark (Shokri et al. 2017, Nasr et al. 2019)
        cache_path = "./data/purchase100.npz"
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            features, labels = cached["features"], cached["labels"]
        else:
            # Download from UCI / Kaggle
            # Try multiple possible filenames
            csv_path = None
            for candidate in ["./data/dataset_purchase",
                              "./data/purchase100.csv",
                              "./data/dataset_purchase.csv"]:
                if os.path.exists(candidate):
                    csv_path = candidate
                    break
            if csv_path is None:
                os.makedirs("./data", exist_ok=True)
                print("  Downloading Purchase-100 dataset...")
                import urllib.request
                url = "https://raw.githubusercontent.com/privacytrustlab/datasets/master/dataset_purchase.tgz"
                tgz_path = "./data/dataset_purchase.tgz"
                urllib.request.urlretrieve(url, tgz_path)
                import tarfile
                with tarfile.open(tgz_path) as tar:
                    tar.extractall("./data/")
                for candidate in ["./data/dataset_purchase",
                                  "./data/purchase100.csv"]:
                    if os.path.exists(candidate):
                        csv_path = candidate
                        break
            print(f"  Loading Purchase-100 from {csv_path}...")
            data = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
            labels = data[:, 0].astype(np.int64) - 1  # 1-indexed to 0-indexed
            features = data[:, 1:]
            np.savez_compressed(cache_path, features=features, labels=labels)
            print(f"  Cached to {cache_path}: {features.shape[0]} samples, "
                  f"{features.shape[1]} features, {len(np.unique(labels))} classes")

        # Split 80/20 train/test
        n_total = len(labels)
        n_train = int(0.8 * n_total)
        idx = rng.permutation(n_total)
        train_idx, test_idx = idx[:n_train], idx[n_train:]

        train_dataset = torch.utils.data.TensorDataset(
            torch.tensor(features[train_idx]),
            torch.tensor(labels[train_idx]))
        test_dataset = torch.utils.data.TensorDataset(
            torch.tensor(features[test_idx]),
            torch.tensor(labels[test_idx]))
    elif dataset == "sst2":
        # SST-2 (GLUE): binary sentiment, DistilBERT [CLS] embeddings
        cache_path = "./data/sst2_distilbert_features.pt"
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, weights_only=True)
            train_dataset = torch.utils.data.TensorDataset(
                cached["train_feats"], cached["train_labels"])
            test_dataset = torch.utils.data.TensorDataset(
                cached["test_feats"], cached["test_labels"])
        else:
            from datasets import load_dataset
            print("  Downloading SST-2 and extracting DistilBERT features (once)...")
            os.makedirs("./data", exist_ok=True)
            ds = load_dataset("glue", "sst2")
            train_texts = ds["train"]["sentence"]
            train_labels = ds["train"]["label"]
            val_texts = ds["validation"]["sentence"]
            val_labels = ds["validation"]["label"]
            device = ("cuda" if torch.cuda.is_available()
                      else ("mps" if torch.backends.mps.is_available()
                            else "cpu"))
            print(f"  Extracting DistilBERT [CLS] embeddings on {device}...")
            train_feats = DistilBertLinear.extract_features(
                train_texts, batch_size=64, device=device)
            test_feats = DistilBertLinear.extract_features(
                val_texts, batch_size=64, device=device)
            train_labels_t = torch.tensor(train_labels, dtype=torch.long)
            test_labels_t = torch.tensor(val_labels, dtype=torch.long)
            torch.save({
                "train_feats": train_feats, "train_labels": train_labels_t,
                "test_feats": test_feats, "test_labels": test_labels_t,
            }, cache_path)
            print(f"  Cached to {cache_path}: {len(train_feats)} train, "
                  f"{len(test_feats)} test")
            train_dataset = torch.utils.data.TensorDataset(
                train_feats, train_labels_t)
            test_dataset = torch.utils.data.TensorDataset(
                test_feats, test_labels_t)
        detected_num_classes = 2
    elif dataset == "agnews":
        # AG News: 4-class topic classification, DistilBERT [CLS] embeddings
        cache_path = "./data/agnews_distilbert_features.pt"
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, weights_only=True)
            train_dataset = torch.utils.data.TensorDataset(
                cached["train_feats"], cached["train_labels"])
            test_dataset = torch.utils.data.TensorDataset(
                cached["test_feats"], cached["test_labels"])
        else:
            from datasets import load_dataset
            print("  Downloading AG News and extracting DistilBERT features (once)...")
            os.makedirs("./data", exist_ok=True)
            ds = load_dataset("ag_news")
            train_texts = ds["train"]["text"]
            train_labels = ds["train"]["label"]
            test_texts = ds["test"]["text"]
            test_labels = ds["test"]["label"]
            device = ("cuda" if torch.cuda.is_available()
                      else ("mps" if torch.backends.mps.is_available()
                            else "cpu"))
            print(f"  Extracting DistilBERT [CLS] embeddings on {device}...")
            train_feats = DistilBertLinear.extract_features(
                train_texts, batch_size=64, device=device)
            test_feats = DistilBertLinear.extract_features(
                test_texts, batch_size=64, device=device)
            train_labels_t = torch.tensor(train_labels, dtype=torch.long)
            test_labels_t = torch.tensor(test_labels, dtype=torch.long)
            torch.save({
                "train_feats": train_feats, "train_labels": train_labels_t,
                "test_feats": test_feats, "test_labels": test_labels_t,
            }, cache_path)
            print(f"  Cached to {cache_path}: {len(train_feats)} train, "
                  f"{len(test_feats)} test")
            train_dataset = torch.utils.data.TensorDataset(
                train_feats, train_labels_t)
            test_dataset = torch.utils.data.TensorDataset(
                test_feats, test_labels_t)
        detected_num_classes = 4
    elif dataset == "dbpedia":
        # DBpedia-14: 14-class topic classification (560K train, 70K test).
        # Uses the "content" field; DistilBERT [CLS] embeddings, same pipeline
        # as AG News / SST-2.
        cache_path = "./data/dbpedia_distilbert_features.pt"
        if os.path.exists(cache_path):
            try:
                cached = torch.load(cache_path, weights_only=True)
            except (RuntimeError, EOFError, OSError) as e:
                print(f"  WARN: cache {cache_path} unreadable ({e}); "
                      "removing and re-extracting.")
                os.remove(cache_path)
                cached = None
            if cached is not None:
                train_dataset = torch.utils.data.TensorDataset(
                    cached["train_feats"], cached["train_labels"])
                test_dataset = torch.utils.data.TensorDataset(
                    cached["test_feats"], cached["test_labels"])
        if not os.path.exists(cache_path):
            from datasets import load_dataset
            print("  Downloading DBpedia-14 and extracting DistilBERT features (once)...")
            os.makedirs("./data", exist_ok=True)
            ds = load_dataset("dbpedia_14")
            train_texts = ds["train"]["content"]
            train_labels = ds["train"]["label"]
            test_texts = ds["test"]["content"]
            test_labels = ds["test"]["label"]
            device = ("cuda" if torch.cuda.is_available()
                      else ("mps" if torch.backends.mps.is_available()
                            else "cpu"))
            print(f"  Extracting DistilBERT [CLS] embeddings on {device}...")
            train_feats = DistilBertLinear.extract_features(
                train_texts, device=device)
            test_feats = DistilBertLinear.extract_features(
                test_texts, device=device)
            train_labels_t = torch.tensor(train_labels, dtype=torch.long)
            test_labels_t = torch.tensor(test_labels, dtype=torch.long)
            # Atomic save: write to .tmp then rename, so a failed write
            # never leaves a corrupted cache file.
            tmp_path = cache_path + ".tmp"
            torch.save({
                "train_feats": train_feats, "train_labels": train_labels_t,
                "test_feats": test_feats, "test_labels": test_labels_t,
            }, tmp_path)
            os.replace(tmp_path, cache_path)
            print(f"  Cached to {cache_path}: {len(train_feats)} train, "
                  f"{len(test_feats)} test")
            train_dataset = torch.utils.data.TensorDataset(
                train_feats, train_labels_t)
            test_dataset = torch.utils.data.TensorDataset(
                test_feats, test_labels_t)
        detected_num_classes = 14
    elif dataset == "femnist":
        train_dataset, test_dataset, natural_partitions = _load_femnist(n_clients, rng)
    elif dataset == "celeba":
        train_dataset, test_dataset, natural_partitions = _load_celeba(n_clients, rng)
    else:
        raise ValueError(f"Unknown dataset: {dataset}.")

    # Partition based on heterogeneity setting
    if partition == "natural" and dataset in ("femnist", "celeba"):
        partitions = natural_partitions
    elif partition == "natural":
        raise ValueError(f"'natural' partition only available for femnist/celeba, not {dataset}.")
    elif partition == "iid":
        partitions = _partition_data(train_dataset, n_clients, rng)
    elif partition == "dirichlet":
        if correlated_partition and latency_rates is not None:
            partitions = _partition_data_dirichlet_correlated(
                train_dataset, n_clients, rng, alpha=dirichlet_alpha,
                latency_rates=latency_rates,
            )
        else:
            partitions = _partition_data_dirichlet(
                train_dataset, n_clients, rng, alpha=dirichlet_alpha
            )
    elif partition == "pathological":
        partitions = _partition_data_pathological(
            train_dataset, n_clients, rng, classes_per_client=classes_per_client
        )
    else:
        raise ValueError(f"Unknown partition: {partition}. Use 'iid', 'dirichlet', 'pathological', or 'natural'.")

    client_loaders = [
        DataLoader(p, batch_size=batch_size, shuffle=True) for p in partitions
    ]
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    # Pass num_classes for datasets that determine it at load time
    nc = getattr(train_dataset, "num_classes", None)
    return client_loaders, test_loader, dataset, nc


def _client_class_counts(loader: DataLoader) -> dict[int, int]:
    """Read labels from a client's dataset without iterating or shuffling it."""
    subset = loader.dataset
    if isinstance(subset, Subset):
        base, indices = subset.dataset, subset.indices
    else:
        base, indices = subset, range(len(subset))
    if hasattr(base, "targets"):
        labels = base.targets
    elif hasattr(base, "tensors") and len(base.tensors) >= 2:
        labels = base.tensors[1]
    else:
        return {}
    observed = np.asarray(labels)[list(indices)]
    values, counts = np.unique(observed, return_counts=True)
    return {int(label): int(count) for label, count in zip(values, counts)}


def _evaluate(
    model: nn.Module, test_loader: DataLoader
) -> tuple[float, float, np.ndarray]:
    """Return (overall_accuracy, mean_loss, per_class_accuracy) on test set.

    per_class_accuracy[c] = correct[c] / total[c]; entries with total[c]==0
    are NaN so plotting code can mask them.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    # Discover num_classes from first batch's logits.
    correct_per_class: torch.Tensor | None = None
    total_per_class: torch.Tensor | None = None
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            preds = outputs.argmax(1)
            if correct_per_class is None:
                num_classes = outputs.shape[1]
                correct_per_class = torch.zeros(num_classes, dtype=torch.long)
                total_per_class = torch.zeros(num_classes, dtype=torch.long)
            for c in labels.unique().tolist():
                mask = (labels == c)
                correct_per_class[c] += (preds[mask] == c).sum().item()
                total_per_class[c] += mask.sum().item()
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    if correct_per_class is None:
        return 0.0, 0.0, np.array([])
    with np.errstate(invalid="ignore", divide="ignore"):
        per_class_acc = (correct_per_class.numpy() /
                         np.maximum(total_per_class.numpy(), 1))
        per_class_acc = np.where(total_per_class.numpy() > 0,
                                  per_class_acc, np.nan)
    return correct / total, total_loss / total, per_class_acc


def _select_clients_sync(
    n_clients: int,
    k: int,
    rng: np.random.Generator,
    excluded: set[int] | None = None,
) -> list[int]:
    """Uniform random selection of k clients (sync mode).

    If excluded is provided, selects only from non-excluded clients.
    """
    if excluded:
        eligible = [c for c in range(n_clients) if c not in excluded]
        k_eff = min(k, len(eligible))
        return rng.choice(eligible, size=k_eff, replace=False).tolist()
    return rng.choice(n_clients, size=k, replace=False).tolist()


def _generate_latency_rates(
    n_clients: int,
    log_std: float,
    rng: np.random.Generator,
    dist: str = "lognormal",
) -> np.ndarray:
    """Generate per-client base latency rates.

    dist="lognormal" (default): rates ~ LogNormal(0, log_std). Heavy-tailed,
    most density at low rates with a long fast tail.
    dist="truncnormal": rates ~ |Normal(1, log_std)| reflected to be
    positive (symmetric bell around 1; bulk medium, finite slow/fast tails).

    Lower rate -> higher latency -> straggler.
    Higher rate -> lower latency -> fast client.
    """
    if dist == "lognormal":
        return rng.lognormal(mean=0.0, sigma=log_std, size=n_clients)
    elif dist == "truncnormal":
        # Reflect-at-zero so rates stay positive without zero-rate edge cases.
        rates = rng.normal(loc=1.0, scale=log_std, size=n_clients)
        return np.abs(rates) + 1e-3
    elif dist == "mixture":
        # 80% slow/medium bulk + 20% fast minority (smooth bulk + fast tail).
        is_fast = rng.random(n_clients) < 0.2
        rates = np.where(
            is_fast,
            rng.normal(loc=5.0, scale=log_std, size=n_clients),
            rng.normal(loc=1.0, scale=0.3, size=n_clients),
        )
        return np.abs(rates) + 1e-3
    elif dist == "trimodal":
        # Equal-thirds: slow≈0.5, medium≈2.0, fast≈5.0. Per-component std
        # = log_std so at σ_lat≥1 the components overlap into a continuous
        # smooth bell with bulk medium and tails on both sides.
        u = rng.random(n_clients)
        centers = np.where(u < 1/3, 0.5,
                           np.where(u < 2/3, 2.0, 5.0))
        rates = rng.normal(loc=centers, scale=log_std, size=n_clients)
        return np.abs(rates) + 1e-3
    raise ValueError(f"Unknown latency_dist: {dist!r}")


def _select_clients_async(
    rates: np.ndarray,
    k: int,
    rng: np.random.Generator,
    return_time: bool = False,
) -> list[int] | tuple[list[int], float]:
    """Select k fastest clients based on sampled latencies.

    Each client i samples latency ~ Exponential(1/rate_i).
    The k with the smallest latencies are selected.
    If return_time, also returns the k-th latency (time when round completes).
    """
    latencies = rng.exponential(scale=1.0 / rates)
    order = np.argsort(latencies)
    selected = order[:k].tolist()
    if return_time:
        round_time = float(latencies[order[k - 1]]) if k <= len(order) else float(latencies.max())
        return selected, round_time
    return selected


def _select_clients_async_with_cap(
    rates: np.ndarray,
    k: int,
    rng: np.random.Generator,
    participation_counts: list[int],
    t_max: int,
) -> list[int]:
    """Select k fastest non-capped clients based on sampled latencies.

    Like _select_clients_async but excludes clients that have reached T_max.
    May return fewer than k clients if many are capped.
    """
    eligible = [i for i in range(len(rates)) if participation_counts[i] < t_max]
    if not eligible:
        return []
    latencies = rng.exponential(scale=1.0 / rates)
    eligible_sorted = sorted(eligible, key=lambda i: latencies[i])
    return eligible_sorted[: min(k, len(eligible_sorted))]


def _select_buffer_then_subsample(
    rates: np.ndarray,
    buffer_size: int,
    n_selected: int,
    rng: np.random.Generator,
    *,
    eligible_fn=None,
    subsample_mode: str = "fixed_size",
    latencies: np.ndarray | None = None,
    coin_uniforms: np.ndarray | None = None,
) -> tuple[list[int], list[int], float, float]:
    """Buffer, then let each buffered client sample itself.

    Step 1 (latency-biased, public): sample latencies and take the first
    `buffer_size` eligible clients in order. After `eligible_fn` filters out
    retired clients this is the eligible set E_t, which is what the privacy
    ledger charges — a client is exposed to the round's mechanism by being
    in the pool the sample is drawn from, whether or not it ends up in it.

    Step 2 (secret), one of two regimes:
      "poisson": each eligible client independently draws its own inclusion
        coin at rate q = n_selected / buffer_size and submits either its real
        update or an encrypted zero. No party observes the realized sample,
        which is what amplification by subsampling requires (secrecy of the
        sample); the caller is responsible for making the two submissions
        indistinguishable.
      "fixed_size": exactly `n_selected` of the eligible set are drawn
        without replacement. This needs a coordinated draw, so some party
        necessarily learns the sample. Retained only as the
        weaker-assumption alternative, analyzed under replace-one adjacency.

    Args:
        rates: per-client latency rates.
        buffer_size: K, the buffer (first-to-arrive pool) size.
        n_selected: k' <= K, the target sample size (exact for "fixed_size",
            expected for "poisson").
        rng: numpy Generator for latency sampling and the inclusion coins.
        eligible_fn: optional predicate cid -> bool. Non-eligible clients are
            skipped when filling the buffer (e.g. retired clients).
        subsample_mode: "fixed_size" (default) or "poisson".

    Returns:
        (eligible, selected, round_time, realized_q):
            eligible: E_t, the public set the ledger charges, in arrival order.
            selected: the realized sample that contributes real updates.
            round_time: K-th order statistic of latencies — wall-clock cost
                of waiting for the buffer to fill.
            realized_q: the inclusion rate actually applied this round. Equal
                to the configured q under Poisson; 1.0 under fixed_size when
                the buffer underfilled and everyone was drawn.
    """
    if buffer_size < n_selected:
        raise ValueError(
            f"buffer_size ({buffer_size}) must be >= n_selected ({n_selected})"
        )
    if subsample_mode not in ("fixed_size", "poisson"):
        raise ValueError(f"Unknown subsample_mode {subsample_mode!r}")
    if latencies is None:
        latencies = rng.exponential(scale=1.0 / rates)
    else:
        latencies = np.asarray(latencies, dtype=float)
        if latencies.shape != rates.shape or not np.all(np.isfinite(latencies)):
            raise ValueError("latencies must have one finite draw per client")
    if coin_uniforms is not None:
        coin_uniforms = np.asarray(coin_uniforms, dtype=float)
        if (coin_uniforms.shape != rates.shape
                or not np.all(np.isfinite(coin_uniforms))
                or np.any((coin_uniforms < 0) | (coin_uniforms >= 1))):
            raise ValueError("coin_uniforms must have one draw in [0,1) per client")
    order = np.argsort(latencies)
    if eligible_fn is None:
        eligible = [int(c) for c in order[:buffer_size].tolist()]
    else:
        eligible = []
        for cid in order:
            if eligible_fn(int(cid)):
                eligible.append(int(cid))
            if len(eligible) >= buffer_size:
                break
    if not eligible:
        return [], [], 0.0, 0.0
    round_time = float(latencies[eligible[-1]])
    q = n_selected / buffer_size

    if subsample_mode == "poisson":
        # The coins are applied at the configured rate unconditionally, even
        # when the buffer underfilled. Short-circuiting to "take everyone"
        # would run the round at q = 1 while the ledger still charged the
        # q-amplified cost, which understates the true per-client loss.
        coins = (rng.random(len(eligible)) if coin_uniforms is None
                 else coin_uniforms[eligible]) < q
        selected = [eligible[i] for i in range(len(eligible)) if coins[i]]
        # An empty draw is possible but rare at realistic q; it yields a
        # noise-only round rather than a retry, since retrying would itself
        # need its own privacy accounting.
        return eligible, selected, round_time, q

    # Fixed-size draw. When the buffer underfilled, everyone is taken and the
    # realized rate is 1.0; the caller charges that rate rather than q.
    k = min(n_selected, len(eligible))
    chosen = rng.choice(len(eligible), size=k, replace=False)
    selected = [eligible[i] for i in sorted(chosen.tolist())]
    return eligible, selected, round_time, k / len(eligible)


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------


def run_simulation(config: FLConfig,
                   external_loaders: tuple | None = None,
                   canary_directions: dict[int, torch.Tensor] | None = None,
                   trace: SimulationTrace | None = None,
                   attempt_limit: int | None = None,
                   ) -> SimulationResults:
    """Run a full FL simulation.

    Supported modes: sync, async, async_capped, async_adaptive,
    distributed_adaptive, dpftrl_async.

    Args:
        config: Simulation configuration.
        attempt_limit: Optional pilot-only execution limit. Privacy/noise
            calibration still uses ``config.n_rounds``; the simulator simply
            stops after this many attempted rounds. Do not use a shortened
            ``config.n_rounds`` to pilot a longer planned study.

    Returns:
        SimulationResults with all tracked metrics.
    """
    if attempt_limit is not None and not (1 <= attempt_limit <= config.n_rounds):
        raise ValueError("attempt_limit must be between 1 and config.n_rounds")
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    if config.buffering_mode == "in_flight" and trace is None:
        trace = make_simulation_trace(config)
    if trace is not None:
        expected = (config.n_rounds + int(config.buffering_mode == "in_flight"),
                    config.n_clients)
        if (trace.latency_rates.shape != (config.n_clients,)
                or trace.latency_draws.shape != expected
                or trace.inclusion_uniforms.shape != expected
                or not np.isfinite(trace.latency_rates).all()
                or np.any(trace.latency_rates <= 0)):
            raise ValueError("simulation trace does not match clients and rounds")

    is_ftrl = config.mode == "dpftrl_async"
    is_adaptive = config.mode == "async_adaptive"
    is_distributed = config.mode == "distributed_adaptive"
    aggregate_noise = config.noise_share_source in ("committee", "trusted_curator")
    fixed_client_noise = config.noise_share_source == "client_fixed_k"
    gaussian_reference = config.experimental_gaussian_reference
    # A separate seeded stream leaves training, quantization and arrivals
    # unchanged. Matched arms share standard normals (common random numbers).
    gaussian_generator = (torch.Generator(device="cpu").manual_seed(
        int(np.random.SeedSequence([config.seed, 0x6A055]).generate_state(
            1, dtype=np.uint64)[0])) if gaussian_reference else None)
    is_capped = config.mode in ("async_capped", "dpftrl_async")

    # Subsampling-amplification factor for σ calibration.
    # - buffer_size set: q = n_selected / buffer_size, RIGOROUS (committee
    #   uniformly subsamples k' from K-sized buffer, see Sec X).
    # - amplify_by_sampling=True: q = n_selected / n_clients, APPROXIMATE
    #   (claim only; not enforced by any sampling primitive — kept as a
    #   utility-ceiling benchmark).
    # - otherwise: q = 1.0 (no amplification).
    if config.buffer_size is not None and config.buffer_size > 0:
        subsampling_q = config.n_selected / config.buffer_size
    elif config.amplify_by_sampling and config.n_clients > 0:
        subsampling_q = config.n_selected / config.n_clients
    else:
        subsampling_q = 1.0
    # Effective integer-space sensitivity for σ calibration: under amplification
    # σ shrinks by factor q, equivalent to using num_levels × q as sensitivity.
    eff_int_sensitivity = config.num_levels * subsampling_q

    # Generate latency rates early if correlated partition needs them
    pre_latency_rates = trace.latency_rates if trace is not None else None
    if pre_latency_rates is None and config.correlated_partition:
        pre_latency_rates = _generate_latency_rates(
            config.n_clients, config.latency_log_std, rng,
            dist=config.latency_dist)

    # Data — use external loaders if provided (e.g., for canary injection)
    if external_loaders is not None:
        client_loaders, test_loader, dataset_name, detected_nc = external_loaders
    else:
        client_loaders, test_loader, dataset_name, detected_nc = _create_dataloaders(
            config.n_clients, batch_size=64, rng=rng,
            dataset=config.dataset, partition=config.partition,
            dirichlet_alpha=config.dirichlet_alpha,
            classes_per_client=config.classes_per_client,
            latency_rates=pre_latency_rates,
            correlated_partition=config.correlated_partition,
        )

    # Model
    if config.dataset == "cifar100_pretrained":
        model = PretrainedLinear(num_classes=100)
    elif config.dataset == "cifar10_pretrained":
        model = PretrainedLinear(num_classes=10)
    elif config.dataset == "cifar10_pretrained_mlp":
        model = PretrainedMLP(num_classes=10)
    elif config.dataset == "cifar10":
        model = CifarCNN(num_classes=10)
    elif config.dataset == "femnist":
        nc = detected_nc or 62
        model = FemnistCNN(num_classes=nc)
    elif config.dataset == "federated_emnist":
        model = MnistCNN(num_classes=62)
    elif config.dataset.startswith("emnist"):
        # Reuse FemnistCNN — same 1-channel 28x28 input.
        model = FemnistCNN(num_classes=detected_nc or 47)
    elif config.dataset == "celeba":
        model = CelebaCNN(num_classes=2)
    elif config.dataset == "purchase":
        model = PurchaseMLP(num_classes=100)
    elif config.dataset == "sst2":
        model = DistilBertLinear(num_classes=2)
    elif config.dataset == "agnews":
        model = DistilBertLinear(num_classes=4)
    elif config.dataset == "dbpedia":
        model = DistilBertLinear(num_classes=14)
    else:
        model = MnistCNN()
    n_params = count_params(model)
    global_params = get_model_params(model)

    # --- Privacy setup ---
    adaptive_budget: AdaptiveGDPBudget | None = None
    distributed_budget: DistributedGDPBudget | None = None

    if is_distributed:
        budget_type = DistributedGDPBudget
        budget_options = {}
        if config.experimental_buffer_noise_limit is not None:
            from .buffer_noise_tradeoff import BoundedBufferBudget
            budget_type = BoundedBufferBudget
            budget_options["max_noise_ratio"] = config.experimental_buffer_noise_limit
        distributed_budget = budget_type(
            **budget_options,
            n_clients=config.n_clients,
            n_rounds=config.n_rounds,
            n_selected=config.n_selected,
            clip_norm=config.clip_norm,
            target_epsilon=config.target_epsilon,
            target_delta=config.target_delta,
            policy=config.spending_policy,
            retirement_threshold_frac=config.retirement_threshold,
            num_levels=config.num_levels,
            subsampling_rate=subsampling_q,
            use_rdp_safety=config.use_rdp_safety,
            use_pld_safety=config.use_pld_safety,
            use_clt_gdp=config.use_clt_gdp,
            enforce_privacy_cap=config.enforce_privacy_cap,
            filter_cap=config.filter_cap,
            subsample_mode=config.subsample_mode,
            discrete_honest_floor=(
                1 if config.noise_share_source == "trusted_curator"
                else config.buffer_size if fixed_client_noise
                else config.honest_live_floor if aggregate_noise else None),
            dimension=n_params if aggregate_noise or fixed_client_noise else None,
            # Charging happens per buffered round on this path, since the
            # inclusion coin is the client's own secret and cannot be
            # conditioned on. The budget calibrates against K/n, not k'/n.
            buffer_size=config.buffer_size,
        )
        noise_multiplier = 0.0
        ftrl_eps = 0.0
        t_max = 0
        budget = PrivacyBudget.from_target(
            config.target_epsilon, config.target_delta, config.n_rounds
        )
        sigma_local_sq = calibrate_sigma_local(
            sensitivity=eff_int_sensitivity,
            target_rho_per_round=budget.rho_per_round,
            n_expected=config.n_selected,
        )
    elif is_adaptive:
        # Adaptive GDP: per-client budget, noise calibrated on the fly
        adaptive_budget = AdaptiveGDPBudget(
            n_clients=config.n_clients,
            n_rounds=config.n_rounds,
            n_selected=config.n_selected,
            clip_norm=config.clip_norm,
            target_epsilon=config.target_epsilon,
            target_delta=config.target_delta,
            num_levels=config.num_levels,
            subsampling_rate=subsampling_q,
        )
        # We still create a uniform budget/ledger for comparison reporting
        noise_multiplier = 0.0
        ftrl_eps = 0.0
        t_max = 0
        budget = PrivacyBudget.from_target(
            config.target_epsilon, config.target_delta, config.n_rounds
        )
        sigma_local_sq = calibrate_sigma_local(
            sensitivity=eff_int_sensitivity,
            target_rho_per_round=budget.rho_per_round,
            n_expected=config.n_selected,
        )
    elif is_ftrl:
        # DP-FTRL: calibrate noise for tree aggregation
        t_max = config.participation_cap
        if t_max is None:
            t_max = config.n_rounds * config.n_selected // config.n_clients

        # Find noise_multiplier (sigma / clip_norm) achieving target epsilon
        noise_multiplier = calibrate_noise_multiplier(
            target_epsilon=config.target_epsilon,
            delta=config.target_delta,
            total_steps=config.n_rounds,
            max_participation=t_max,
            min_separation=config.min_separation,
        )
        # noise_std for the tree aggregator: noise_multiplier is σ/Δ where
        # Δ=1 (unit sensitivity per leaf). Since we accumulate AVERAGED deltas,
        # one client's sensitivity per leaf is clip_norm / n_selected.
        noise_std = noise_multiplier * config.clip_norm / config.n_selected

        # Initialize tree aggregator (server-side noise)
        tree_agg = EfficientTreeAggregator(
            noise_std=noise_std,
            shape=(n_params,),
            seed=config.seed + 1000,
        )
        tree_state = tree_agg.init_state()

        # For per-client tracking, we still use a ledger but with a
        # placeholder rho_per_round derived from tree accounting
        ftrl_eps = compute_tree_epsilon(
            noise_multiplier, config.n_rounds, t_max,
            config.min_separation, config.target_delta,
        )
        # Approximate per-client zCDP cost per round for ledger tracking.
        # Client sensitivity = clip_norm/k, noise = noise_std, so
        # ρ = (clip_norm/k)² / (2·noise_std²) = 1 / (2·noise_multiplier²)
        rho_per_round_approx = 1.0 / (2.0 * noise_multiplier ** 2)
        budget = PrivacyBudget(rho_per_round=rho_per_round_approx)
        sigma_local_sq = 0.0  # clients add NO noise in FTRL mode

        # FTRL also tracks the init_weight and sum_grad for the FTRL update rule
        init_weight = global_params.clone()
        sum_grad = torch.zeros_like(global_params)
    else:
        noise_multiplier = 0.0
        ftrl_eps = 0.0

        # Compute t_max for capped modes
        if is_capped:
            t_max = config.participation_cap
            if t_max is None:
                t_max = config.n_rounds * config.n_selected // config.n_clients
        else:
            t_max = 0

        # Calibrate noise for expected per-client participation (q*T),
        # not total rounds T.  The system reports eps_target assuming
        # uniform sampling at rate q=k/n.  Clients that participate
        # more than q*T times will exceed eps_target — this is the
        # violation that naive accounting creates.
        expected_rounds_per_client = max(
            config.n_rounds * config.n_selected // config.n_clients, 1)
        budget = PrivacyBudget.from_target(
            config.target_epsilon, config.target_delta,
            expected_rounds_per_client
        )
        sigma_local_sq = calibrate_sigma_local(
            sensitivity=eff_int_sensitivity,
            target_rho_per_round=budget.rho_per_round,
            n_expected=config.n_selected,
        )

    # Per-client ledger (zCDP-based, used for all modes for comparison)
    ledger = ClientPrivacyLedger(
        n_clients=config.n_clients,
        rho_per_round=budget.rho_per_round,
    )

    # Async latency rates (reuse pre-generated if correlated partition)
    if pre_latency_rates is not None:
        latency_rates = pre_latency_rates
    else:
        latency_rates = _generate_latency_rates(
            config.n_clients, config.latency_log_std, rng,
            dist=config.latency_dist,
        )

    # Inform adaptive/distributed budget of latency rates
    if is_adaptive and adaptive_budget is not None:
        adaptive_budget.set_prior_rates(latency_rates)
    if is_distributed and distributed_budget is not None:
        distributed_budget.set_prior_rates(latency_rates)

    results = SimulationResults(mode=config.mode, config=config)
    results.initial_model_sha256 = hashlib.sha256(
        global_params.detach().cpu().numpy().tobytes()).hexdigest()
    results.model_dimension = n_params
    partition_digest = hashlib.sha256()
    for loader in client_loaders:
        dataset = loader.dataset
        indices = (dataset.indices if isinstance(dataset, Subset)
                   else range(len(dataset)))
        indices = np.asarray(indices, dtype="<i8")
        partition_digest.update(len(indices).to_bytes(8, "big"))
        partition_digest.update(indices.tobytes())
    results.partition_sha256 = partition_digest.hexdigest()
    results.latency_rates = latency_rates
    results.client_class_counts = [
        _client_class_counts(loader) for loader in client_loaders
    ]
    if config.dataset == "cifar100_pretrained":
        client_model = PretrainedLinear(num_classes=100)
    elif config.dataset == "cifar10_pretrained":
        client_model = PretrainedLinear(num_classes=10)
    elif config.dataset == "cifar10_pretrained_mlp":
        client_model = PretrainedMLP(num_classes=10)
    elif config.dataset == "cifar10":
        client_model = CifarCNN(num_classes=10)
    elif config.dataset == "femnist":
        nc = detected_nc or 62
        client_model = FemnistCNN(num_classes=nc)
    elif config.dataset == "federated_emnist":
        client_model = MnistCNN(num_classes=62)
    elif config.dataset.startswith("emnist"):
        client_model = FemnistCNN(num_classes=detected_nc or 47)
    elif config.dataset == "celeba":
        client_model = CelebaCNN(num_classes=2)
    elif config.dataset == "purchase":
        client_model = PurchaseMLP(num_classes=100)
    elif config.dataset == "sst2":
        client_model = DistilBertLinear(num_classes=2)
    elif config.dataset == "agnews":
        client_model = DistilBertLinear(num_classes=4)
    elif config.dataset == "dbpedia":
        client_model = DistilBertLinear(num_classes=14)
    else:
        client_model = MnistCNN()
    participation_counts = [0] * config.n_clients
    # Rounds where the client's own inclusion coin actually placed its update
    # in the aggregate; <= participation_counts under self-sampling.
    contribution_counts = [0] * config.n_clients

    # Print header
    if config.experimental_noiseless_control:
        print("  EXPERIMENTAL NOISELESS CONTROL: reference scheduling only; NO DP guarantee.")
    if gaussian_reference:
        print("  GAUSSIAN-REFERENCE UTILITY SIMULATION: one continuous sum draw; "
              "lattice ledger retained for reference scheduling, not a sampler certificate.", flush=True)
    mode_label = config.mode.upper()
    if is_capped:
        mode_label += f" (T_max={t_max})"
    if is_distributed:
        mode_label += f" ({config.spending_policy})"
    if is_adaptive:
        mode_label += f" (GDP, μ²_budget={adaptive_budget.mu_sq_budget:.4f})"
    amp_tag = (f", amplify q={subsampling_q:.3f}"
               if config.amplify_by_sampling else "")
    print(f"[{mode_label}] Starting FL: {config.n_clients} clients, "
          f"k={config.n_selected}, {config.n_rounds} rounds{amp_tag}")
    if is_ftrl:
        print(f"  Model params: {n_params}, noise_multiplier: {noise_multiplier:.2f}, "
              f"noise_std: {noise_std:.2f}, guaranteed ε: {ftrl_eps:.2f}")
    elif is_distributed:
        print(f"  Model params: {n_params}, GDP μ²_budget={distributed_budget.mu_sq_budget:.4f}, "
              f"policy={config.spending_policy}, target ε={config.target_epsilon}")
    elif is_adaptive:
        print(f"  Model params: {n_params}, GDP μ²_budget={adaptive_budget.mu_sq_budget:.4f}, "
              f"target ε={config.target_epsilon}")
    else:
        print(f"  Model params: {n_params}, σ²_local: {sigma_local_sq:.2f}, "
              f"ρ/round: {budget.rho_per_round:.6f}")

    cumulative_round_time: float = 0.0
    round_times: list[float] = []
    # Server-side velocity buffer for FedAvgM (zero when momentum=0).
    server_velocity = torch.zeros_like(global_params)

    # Preannounce one client-share scale, before starting any client jobs.
    # This public calibration uses planned K, not a future realised buffer.
    fixed_client_sigma_sq = None
    if fixed_client_noise:
        _, fixed_client_sigma_sq, initial_cohort, _ = distributed_budget.get_round_params(
            list(range(config.buffer_size)), 0, q_override=subsampling_q)
        if len(initial_cohort) != config.buffer_size or not math.isfinite(fixed_client_sigma_sq):
            raise ValueError("fixed-K client calibration did not admit a full initial buffer")
        print(f"  Fixed client share squared lattice scale: {fixed_client_sigma_sq:.9g}; "
              f"honest contributors required: {config.buffer_size}", flush=True)

    execution_limit = config.n_rounds if attempt_limit is None else attempt_limit
    inflight = None
    job_eligible = lambda cid: not distributed_budget.is_retired(cid)
    if config.buffering_mode == "in_flight":
        if any(loader.num_workers != 0 for loader in client_loaders):
            raise ValueError("in_flight job-seeded training requires num_workers=0")
        inflight = InFlightScheduler(
            global_params, config.buffer_size, trace.latency_draws,
            trace.inclusion_uniforms, job_eligible,
        )

    def finish_inflight(*, restart: bool = True) -> None:
        if inflight is not None:
            if config.experimental_buffer_noise_limit is not None:
                restart = restart and sum(job_eligible(c) for c in range(config.n_clients)) >= config.buffer_size
            inflight.finish_buffer(
                global_params, len(results.release_attempt_indices), job_eligible,
                restart=(restart and rnd + 1 < execution_limit
                         and (config.time_budget is None
                              or cumulative_round_time < config.time_budget)),
            )

    for rnd in range(execution_limit):
        if (config.experimental_buffer_noise_limit is not None
                and sum(job_eligible(c) for c in range(config.n_clients)) < config.buffer_size):
            print("  Stopping before requesting an impossible full buffer.")
            break
        # 1. Select k clients (and record wall-clock time for this round)
        round_time: float = 1.0  # default for sync (placeholder)
        # Set only on the buffer-then-self-sample path: the public eligible
        # set E_t that the ledger charges, and the inclusion rate actually
        # applied. None means "charged set == contributing set" (every other
        # mode), which keeps the legacy paths untouched.
        eligible_set: list[int] | None = None
        realized_q: float | None = None
        jobs = {}
        deadline_reached = False
        if inflight is not None:
            completed = inflight.next_buffer(job_eligible, deadline=config.time_budget)
            jobs = {job.client_id: job for job in completed.jobs}
            eligible_set = list(jobs)
            realized_q = subsampling_q
            selected = [cid for cid, job in jobs.items()
                        if job.inclusion_uniform < realized_q]
            round_time = completed.elapsed
            deadline_reached = completed.deadline_reached
            results.completed_uploads_per_attempt.append(
                [job.upload_id for job in completed.jobs])
        elif config.mode == "sync":
            selected = _select_clients_sync(
                config.n_clients, config.n_selected, rng,
                excluded=config.excluded_clients or None,
            )
        elif is_capped:  # async_capped or dpftrl_async
            selected = _select_clients_async_with_cap(
                latency_rates, config.n_selected, rng,
                participation_counts, t_max,
            )
        elif is_adaptive:
            if config.buffer_size is not None:
                _eligible, selected, round_time, _q = _select_buffer_then_subsample(
                    latency_rates, config.buffer_size, config.n_selected, rng,
                    eligible_fn=lambda c: not adaptive_budget.is_retired(c),
                    subsample_mode=config.subsample_mode,
                    latencies=None if trace is None else trace.latency_draws[rnd],
                    coin_uniforms=None if trace is None else trace.inclusion_uniforms[rnd],
                )
            else:
                candidates, round_time = _select_clients_async(
                    latency_rates, config.n_selected, rng, return_time=True
                )
                selected = [c for c in candidates if not adaptive_budget.is_retired(c)]
        elif is_distributed:
            if config.buffer_size is not None:
                # Buffer-then-subsample: first K to arrive form the buffer
                # (latency-biased, preserves disparity), committee uniformly
                # picks k' for aggregation. Yields q = k'/K amplification.
                eligible_fn = lambda cid: not distributed_budget.is_retired(cid)
                eligible_set, selected, round_time, realized_q = \
                    _select_buffer_then_subsample(
                        latency_rates, config.buffer_size, config.n_selected, rng,
                        eligible_fn=eligible_fn,
                        subsample_mode=config.subsample_mode,
                        latencies=None if trace is None else trace.latency_draws[rnd],
                        coin_uniforms=None if trace is None else trace.inclusion_uniforms[rnd],
                    )
            else:
                all_latencies = rng.exponential(scale=1.0 / latency_rates)
                order = np.argsort(all_latencies)
                selected = []
                for cid in order:
                    if not distributed_budget.is_retired(int(cid)):
                        selected.append(int(cid))
                    if len(selected) >= config.n_selected:
                        break
                if selected:
                    round_time = float(all_latencies[selected[-1]])
        else:  # async (uncapped)
            if config.buffer_size is not None:
                if config.excluded_clients:
                    eligible_fn = lambda c: c not in config.excluded_clients
                else:
                    eligible_fn = None
                _eligible, selected, round_time, _q = _select_buffer_then_subsample(
                    latency_rates, config.buffer_size, config.n_selected, rng,
                    eligible_fn=eligible_fn,
                    subsample_mode=config.subsample_mode,
                    latencies=None if trace is None else trace.latency_draws[rnd],
                    coin_uniforms=None if trace is None else trace.inclusion_uniforms[rnd],
                )
            elif config.excluded_clients:
                all_latencies = rng.exponential(scale=1.0 / latency_rates)
                order = np.argsort(all_latencies)
                selected = []
                for cid in order:
                    if int(cid) not in config.excluded_clients:
                        selected.append(int(cid))
                    if len(selected) >= config.n_selected:
                        break
                if selected:
                    round_time = float(all_latencies[selected[-1]])
            else:
                selected, round_time = _select_clients_async(
                    latency_rates, config.n_selected, rng, return_time=True
                )

        cumulative_round_time += round_time
        round_times.append(cumulative_round_time)

        if deadline_reached:
            # A time limit is not permission to open an undersized buffer.
            finish_inflight(restart=False)
            print(f"  Attempt {rnd + 1}: Simulated-time budget reached before buffer filled.")
            break

        # The ledger charges the eligible set, so an empty *sample* is a
        # legitimate noise-only round; only an empty eligible set ends the run.
        charged_set = selected if eligible_set is None else eligible_set
        if len(charged_set) == 0:
            finish_inflight(restart=False)
            print(f"  Round {rnd + 1}: All clients retired/capped. Stopping early.")
            break

        # 2. Determine per-round noise and active buffer
        if is_distributed:
            mu_sq_round, dist_sigma_sq, active_buffer, retired_this_round = \
                distributed_budget.get_round_params(
                    charged_set, rnd, q_override=realized_q)
            if not active_buffer:
                # Every buffered client was retired, pre-emptively or already.
                # As with the cohort floor below, the round still cost
                # wall-clock but released nothing, so carry the accuracy
                # forward to keep the accuracy and time series index-aligned.
                print(f"  Round {rnd + 1}: Buffer empty after retirement. Skipping.")
                if results.round_accuracies:
                    results.round_accuracies.append(results.round_accuracies[-1])
                    results.round_losses.append(results.round_losses[-1])
                finish_inflight()
                continue
        else:
            active_buffer = selected
            mu_sq_round = 0.0
            dist_sigma_sq = 0.0

        # Minimum cohort size, as in the samplable-anonymous-aggregation
        # primitive: release nothing unless at least `min_eligible` clients are
        # charged this round. Late in a campaign retirement can leave a handful
        # of eligible clients, and since the noise total is calibrated to the
        # round (not to the realised contributor count) those rounds are almost
        # pure noise and destroy the model. Skipping is privacy-safe because
        # |E_t| is public and the decision is data-independent; the skipped
        # round charges nobody.
        if config.min_eligible is not None and len(active_buffer) < config.min_eligible:
            # Retirement is permanent, so if the whole non-retired population
            # has fallen below the floor no later round can clear it either.
            # Stop rather than idling through the remaining round budget.
            if distributed_budget is not None:
                n_live = sum(1 for c in range(config.n_clients)
                             if not distributed_budget.is_retired(c))
            else:
                n_live = config.n_clients  # no retirement outside this path
            if n_live < config.min_eligible:
                finish_inflight(restart=False)
                print(f"  Round {rnd + 1}: {n_live} clients un-retired "
                      f"(< min_eligible={config.min_eligible}); no further "
                      f"round can run. Stopping.")
                break
            # A transient shortfall: this round releases nothing, but the
            # clients did respond and the buffer did fill, so the wall-clock
            # cost was still paid. Carry the accuracy forward so the accuracy
            # and time series stay index-aligned and the resulting curve shows
            # a flat segment -- time advancing with no progress -- which is
            # what actually happened.
            print(f"  Round {rnd + 1}: only {len(active_buffer)} eligible "
                  f"(< min_eligible={config.min_eligible}). Skipping.")
            if results.round_accuracies:
                results.round_accuracies.append(results.round_accuracies[-1])
                results.round_losses.append(results.round_losses[-1])
            finish_inflight()
            continue

        if fixed_client_noise and (
            len(active_buffer) != config.buffer_size
            or not math.isclose(dist_sigma_sq, fixed_client_sigma_sq, rel_tol=1e-12)
        ):
            raise AssertionError("client upload-time noise scale or full-buffer requirement changed")

        # active_buffer is the charged set minus anyone retired pre-emptively
        # this round: everyone in it submits a ciphertext and is charged.
        # Contributors are the subset whose private coin came up 1.
        if eligible_set is None:
            contributors = set(active_buffer)
        else:
            _sampled = set(selected)
            contributors = {c for c in active_buffer if c in _sampled}

        # 3. Each active client runs full pipeline
        updates = []
        for cid in active_buffer:
            # The fixed-K share is independent of admission time and the coin.
            if gaussian_reference:
                client_sigma_sq = 0.0
            elif fixed_client_noise:
                client_sigma_sq = fixed_client_sigma_sq
            elif is_distributed and aggregate_noise:
                client_sigma_sq = 0.0
            elif is_distributed:
                client_sigma_sq = dist_sigma_sq * config.noise_overhead
            elif is_adaptive:
                client_sigma_sq = adaptive_budget.get_sigma_sq(cid, rnd)
            else:
                client_sigma_sq = sigma_local_sq
            # Excluded clients submit zero updates (for LiRA shadows)
            if cid in config.excluded_clients:
                from .client import ClientUpdate, add_noise
                zeros = torch.zeros(n_params, dtype=torch.long)
                zero_update = ClientUpdate(
                    noisy_quantized=(add_noise(zeros, client_sigma_sq, exact=True)
                                     if fixed_client_noise else zeros),
                    scale_factor=config.clip_norm / config.num_levels,
                    client_id=cid,
                )
                updates.append(zero_update)
                continue

            # Client-side self-sampling: an eligible client whose private coin
            # came up 0 submits an encrypted zero in place of its real update.
            # Legacy client-share noise is still added to that zero. In the
            # committee mode, noise is added once after client aggregation.
            # Neither path makes the noise depend on the hidden coin.
            if cid not in contributors:
                from .client import ClientUpdate, add_noise
                zeros = torch.zeros(n_params, dtype=torch.long)
                updates.append(ClientUpdate(
                    noisy_quantized=add_noise(
                        zeros, client_sigma_sq, exact=config.exact_noise),
                    scale_factor=config.clip_norm / config.num_levels,
                    client_id=cid,
                ))
                continue

            # Parameter-space canary override (Andrew, Kairouz, Maddock 2023):
            # if cid is a designated canary client, replace its training-based
            # update with PROJ(c_i; clip_norm) — the canary direction scaled
            # to the clipping bound — then quantize and noise as usual. This
            # bypasses local training but keeps the canary indistinguishable
            # from a real client at the SecAgg layer.
            if canary_directions is not None and cid in canary_directions:
                from .client import ClientUpdate, quantize, add_noise
                c = canary_directions[cid].to(global_params.dtype)
                if c.shape[0] != n_params:
                    raise ValueError(
                        f"Canary direction for client {cid} has shape "
                        f"{tuple(c.shape)}, expected ({n_params},).")
                # Project to unit norm and scale to clip bound (PROJ).
                c_norm = c.norm()
                if c_norm <= 1e-12:
                    raise ValueError(f"Canary direction for client {cid} is zero.")
                delta = c * (config.clip_norm / c_norm)
                quantized, scale = quantize(
                    delta, config.num_levels, config.clip_norm)
                noisy = add_noise(
                    quantized, client_sigma_sq, exact=config.exact_noise)
                updates.append(ClientUpdate(
                    noisy_quantized=noisy, scale_factor=scale, client_id=cid))
                continue

            update = run_client(
                client_id=cid,
                model=client_model,
                # Deferred execution is equivalent to training when the job
                # started: its weights are the immutable fetched snapshot,
                # never the newer model at arrival/aggregation time.
                global_params=jobs[cid].model_params if inflight is not None else global_params,
                dataloader=client_loaders[cid],
                epochs=config.local_epochs,
                lr=config.local_lr,
                clip_norm=config.clip_norm,
                num_levels=config.num_levels,
                sigma_local_sq=client_sigma_sq,
                exact_noise=config.exact_noise,
                **({"job_seed": int(np.random.SeedSequence([
                    config.seed, 0x10CA1, cid, jobs[cid].sequence,
                ]).generate_state(1, dtype=np.uint64)[0])} if inflight is not None else {}),
            )
            updates.append(update)

        # Update participation counts & accounting. participation_counts is
        # the number of *charged* rounds (eligibility); contribution_counts is
        # the number of rounds whose coin actually put the client's update in
        # the aggregate. The two coincide off the self-sampling path.
        for cid in active_buffer:
            participation_counts[cid] += 1
            if cid in contributors:
                contribution_counts[cid] += 1
            if is_adaptive:
                adaptive_budget.record_participation(cid, rnd)
        if is_distributed:
            distributed_budget.record_round(
                active_buffer, mu_sq_round, rnd, q_override=realized_q)

        # Invariant behind the secrecy argument: every charged client submits
        # exactly one ciphertext; the aggregate noise is calibrated from
        # public round state, not the realized sample. If this ever failed,
        # the upload count could leak the realized sample size.
        if eligible_set is not None:
            assert len(updates) == len(active_buffer), (
                f"round {rnd}: {len(updates)} ciphertexts for "
                f"{len(active_buffer)} charged clients — noise total would "
                f"leak the realized sample size"
            )

        # 3. Server aggregates. Normalize by the expected contributor count
        # q|E_t|: len(updates) would count the zero submissions, and the
        # realized |S'_t| is not known to any party.
        summed = aggregate(updates)
        if gaussian_reference:
            if fixed_client_noise:
                share_scale_sq = fixed_client_sigma_sq
                noise_contributors = config.buffer_size
            else:
                noise_contributors = (config.committee_size if config.live_privatisers is None
                                      else config.live_privatisers)
                share_scale_sq = dist_sigma_sq * len(active_buffer) / config.honest_live_floor
            summed = summed.to(torch.float64) + sample_gaussian_reference_sum(
                share_scale_sq, noise_contributors, (n_params,), generator=gaussian_generator)
        elif (is_distributed and config.noise_share_source == "trusted_curator"
                and not config.experimental_noiseless_control):
            # The h=1 accountant case describes this single draw, including
            # quantisation sensitivity, with no distributed-trust inflation.
            summed = summed + sample_discrete_gaussian(
                dist_sigma_sq * len(active_buffer), (n_params,))
        if not gaussian_reference and is_distributed and config.noise_share_source == "committee":
            live = (config.committee_size if config.live_privatisers is None
                    else config.live_privatisers)
            # get_round_params divides the guaranteed aggregate squared scale
            # across |E_t| only for the legacy client-share implementation.
            # Recover that scale, divide it over h_min privatisers, and add
            # the live committee's independent shares to the protected sum.
            guaranteed_sigma_sq = dist_sigma_sq * len(active_buffer)
            summed = summed + sample_committee_share_sum(
                guaranteed_sigma_sq, (n_params,),
                live_privatisers=live,
                honest_floor=config.honest_live_floor,
                exact=config.exact_noise,
            )
        if eligible_set is not None and realized_q:
            divisor = max(realized_q * len(updates), 1e-12)
        else:
            divisor = float(len(updates))
        delta_avg = dequantize_and_average(
            summed, updates[0].scale_factor, divisor
        )

        params_before_release = global_params
        if is_ftrl:
            # DP-FTRL update rule:
            # sum_grad accumulates all round deltas
            sum_grad = sum_grad + delta_avg
            # Get tree-aggregated cumulative noise
            cumsum_noise, tree_state = tree_agg.get_cumsum_and_update(tree_state)
            # FTRL: weight = init_weight + noised cumulative sum of deltas
            global_params = init_weight + sum_grad + cumsum_noise
        else:
            global_params, server_velocity, _ = apply_update(
                global_params, delta_avg, server_velocity,
                server_lr=config.server_lr,
                server_momentum=config.server_momentum,
            )

        if config.record_model_deltas:
            results.released_aggregate_deltas.append(
                delta_avg.detach().cpu().clone()
            )
            results.model_deltas.append(
                (global_params - params_before_release).detach().cpu().clone()
            )
            results.model_delta_rounds.append(rnd + 1)

        # 4. System-level accounting
        budget.consume_round()

        # 5. Per-client accounting (zCDP ledger — for comparison). Charged on
        # eligibility: active_buffer, not the secret sample.
        ledger.record_round(active_buffer)
        # Track per-round charged clients so non-GDP modes can reconstruct
        # the cumulative-ε trajectory post-hoc.
        results.participants_per_round.append(list(active_buffer))
        results.contributors_per_round.append(sorted(contributors))
        results.denied_clients_per_round.append(
            list(retired_this_round) if is_distributed else [])
        results.inclusion_rate_per_round.append(
            float(realized_q) if realized_q is not None else 1.0)
        results.release_time_per_round.append(cumulative_round_time)
        results.release_attempt_indices.append(rnd + 1)
        if inflight is not None:
            release_version = len(results.release_attempt_indices) - 1
            results.source_model_versions_per_round.append(
                [jobs[cid].model_version for cid in active_buffer])
            results.update_staleness_per_round.append(
                [release_version - jobs[cid].model_version for cid in active_buffer])
            results.upload_ids_per_round.append([jobs[cid].upload_id for cid in active_buffer])
            results.job_start_times_per_round.append([jobs[cid].started_at for cid in active_buffer])
            results.job_completion_times_per_round.append(
                [jobs[cid].completed_at for cid in active_buffer])
            finish_inflight()
        if is_distributed:
            if config.experimental_noiseless_control:
                overhead = 0.0
            elif config.noise_share_source == "trusted_curator":
                overhead = 1.0
            elif config.noise_share_source == "committee":
                live = (config.committee_size if config.live_privatisers is None
                        else config.live_privatisers)
                overhead = live / config.honest_live_floor
            else:
                overhead = config.noise_overhead
            results.noise_multiplier_per_round.append(
                math.sqrt(dist_sigma_sq * overhead
                          * len(active_buffer)) / config.num_levels)
        else:
            results.noise_multiplier_per_round.append(float("nan"))

        # 6. Evaluate
        set_model_params(model, global_params)
        acc, loss, per_class_acc = _evaluate(model, test_loader)
        results.round_accuracies.append(acc)
        results.round_losses.append(loss)
        results.release_accuracies.append(acc)
        # Fairness metrics derived from per-class accuracy.
        if per_class_acc.size > 0:
            valid = ~np.isnan(per_class_acc)
            valid_vals = per_class_acc[valid] if valid.any() else np.array([0.0])
            results.round_balanced_accuracy.append(float(valid_vals.mean()))
            results.round_min_class_accuracy.append(float(valid_vals.min()))
            results.round_per_class_accuracy.append(per_class_acc.tolist())
        else:
            results.round_balanced_accuracy.append(0.0)
            results.round_min_class_accuracy.append(0.0)
            results.round_per_class_accuracy.append([])
        results.release_balanced_accuracy.append(results.round_balanced_accuracy[-1])
        results.release_min_class_accuracy.append(results.round_min_class_accuracy[-1])
        results.release_per_class_accuracy.append(results.round_per_class_accuracy[-1])

        # Pareto marker: first round where max per-client ε hits target
        if results.wall_clock_to_budget < 0:
            if is_distributed and distributed_budget is not None:
                current_max_eps = max(
                    distributed_budget.get_client_epsilon(c)
                    for c in range(config.n_clients))
            elif is_adaptive and adaptive_budget is not None:
                current_max_eps = max(
                    adaptive_budget.get_client_epsilon(c)
                    for c in range(config.n_clients))
            else:
                current_max_eps = 0.0
            if current_max_eps >= config.target_epsilon:
                results.wall_clock_to_budget = cumulative_round_time
                results.accuracy_at_budget = acc
                results.round_at_budget = rnd + 1

        # Budget-consumption markers: first round where total μ²_spent
        # reaches 95% / 100% of n_clients × μ²_budget.
        active_bud = (distributed_budget if is_distributed
                      else adaptive_budget if is_adaptive else None)
        if active_bud is not None and active_bud.mu_sq_budget > 0:
            total_spent = sum(active_bud.mu_sq_spent)
            total_max = config.n_clients * active_bud.mu_sq_budget
            frac_spent = total_spent / total_max
            results.final_frac_spent = frac_spent
            if (results.wall_clock_to_95pct_spent < 0
                    and frac_spent >= 0.95):
                results.wall_clock_to_95pct_spent = cumulative_round_time
                results.round_at_95pct_spent = rnd + 1
                results.accuracy_at_95pct_spent = acc
            if (results.wall_clock_to_100pct_spent < 0
                    and frac_spent >= 0.999):
                results.wall_clock_to_100pct_spent = cumulative_round_time
                results.round_at_100pct_spent = rnd + 1
                results.accuracy_at_100pct_spent = acc

        if (rnd + 1) % max(1, config.n_rounds // 10) == 0 or rnd == 0 or fixed_client_noise or gaussian_reference:
            if is_distributed:
                n_retired = sum(1 for c in range(config.n_clients)
                                if distributed_budget.is_retired(c))
                max_gdp_eps = max(
                    distributed_budget.get_client_epsilon(c)
                    for c in range(config.n_clients)
                )
                print(f"  Round {rnd + 1}/{config.n_rounds}: "
                      f"acc={acc:.4f}, loss={loss:.4f}, "
                      f"max_ε_gdp={max_gdp_eps:.2f}, "
                      f"μ²_rnd={mu_sq_round:.4f}, "
                      f"active={len(active_buffer)}, retired={n_retired}")
            elif is_adaptive:
                retired = sum(1 for c in range(config.n_clients)
                              if adaptive_budget.is_retired(c))
                max_gdp_eps = max(
                    adaptive_budget.get_client_epsilon(c)
                    for c in range(config.n_clients)
                )
                print(f"  Round {rnd + 1}/{config.n_rounds}: "
                      f"acc={acc:.4f}, loss={loss:.4f}, "
                      f"max_ε_gdp={max_gdp_eps:.2f}, retired={retired}")
            else:
                capped = sum(1 for c in participation_counts if c >= t_max) if is_capped else 0
                extra = f", capped={capped}" if is_capped else ""
                print(f"  Round {rnd + 1}/{config.n_rounds}: "
                      f"acc={acc:.4f}, loss={loss:.4f}, "
                      f"ε_sys={budget.current_epsilon(config.target_delta):.2f}"
                      f"{extra}")

        if (config.time_budget is not None
                and cumulative_round_time >= config.time_budget):
            print(f"  Round {rnd + 1}: Wall-clock budget reached "
                  f"({cumulative_round_time:.2f} >= {config.time_budget:.2f}). "
                  f"Stopping.")
            break

        if config.budget_stop_fraction is not None:
            active_bud = (distributed_budget if is_distributed
                          else adaptive_budget if is_adaptive else None)
            if active_bud is not None and active_bud.mu_sq_budget > 0:
                total_spent = sum(active_bud.mu_sq_spent)
                total_max = config.n_clients * active_bud.mu_sq_budget
                frac = total_spent / total_max
                if frac >= config.budget_stop_fraction:
                    print(f"  Round {rnd + 1}: Privacy budget reached "
                          f"({frac*100:.1f}% >= "
                          f"{config.budget_stop_fraction*100:.1f}%). "
                          f"Stopping.")
                    break

    # Final metrics
    results.system_epsilon = budget.current_epsilon(config.target_delta)
    results.per_client_epsilon = ledger.get_per_client_epsilon(config.target_delta)
    results.per_client_participation = list(ledger.rounds_participated)
    results.per_client_contributions = list(contribution_counts)
    results.assumed_epsilon = ledger.get_assumed_epsilon(
        config.n_rounds, config.n_selected, config.n_clients, config.target_delta
    )
    results.final_accuracy = results.round_accuracies[-1] if results.round_accuracies else 0.0
    results.final_model_params = global_params.clone()

    if is_capped:
        results.participation_cap = t_max
        results.clients_capped = [
            i for i in range(config.n_clients) if participation_counts[i] >= t_max
        ]
    if is_ftrl:
        results.ftrl_guaranteed_epsilon = ftrl_eps
    if is_adaptive:
        results.adaptive_gdp_epsilon = adaptive_budget.get_per_client_epsilon()
        results.adaptive_budget_spent = [
            adaptive_budget.get_budget_fraction_spent(c)
            for c in range(config.n_clients)
        ]
        results.adaptive_epsilon_trajectory = [
            list(traj) for traj in adaptive_budget.epsilon_trajectory
        ]
    if is_distributed:
        results.spending_policy = config.spending_policy
        results.adaptive_gdp_epsilon = distributed_budget.get_per_client_epsilon()
        results.active_accountant_epsilon = dict(results.adaptive_gdp_epsilon)
        if config.use_rdp_safety and distributed_budget.enforce_privacy_cap:
            largest = max(results.active_accountant_epsilon.values(), default=0.0)
            if largest > config.target_epsilon + 1e-6:
                raise AssertionError(
                    f"active RDP ledger exceeded per-client cap: "
                    f"{largest} > {config.target_epsilon}")
        results.adaptive_budget_spent = [
            distributed_budget.get_budget_fraction_spent(c)
            for c in range(config.n_clients)
        ]
        results.adaptive_epsilon_trajectory = [
            list(traj) for traj in distributed_budget.epsilon_trajectory
        ]
        results.per_round_mu_sq = list(distributed_budget.mu_sq_per_round)
        results.per_round_active_size = [
            len(ab) for ab in distributed_budget.active_buffer_per_round
        ]
        results.per_round_retired_count = [
            len(r) for r in distributed_budget.retired_per_round
        ]
        results.retired_clients_per_round = [
            list(r) for r in distributed_budget.retired_per_round
        ]

    results.per_round_time = list(round_times)
    if inflight is not None:
        results.jobs_started = inflight.jobs_started
        results.jobs_completed = inflight.jobs_completed
        results.jobs_cancelled = inflight.jobs_cancelled
        for job in inflight.outstanding_jobs:
            results.unfinished_upload_ids.append(job.upload_id)
            fraction = max(0., min(1., (inflight.now - job.started_at)
                                  / (job.completed_at - job.started_at)))
            results.unfinished_work_fraction += fraction
            if job.inclusion_uniform < subsampling_q:
                results.unfinished_selected_work_fraction += fraction
    if config.experimental_buffer_noise_limit is not None:
        results.buffer_noise_experiment = distributed_budget.experiment_profile()
    results.system_rho_per_round = float(budget.rho_per_round)

    return results


def compare_policies(config: FLConfig) -> dict[str, SimulationResults]:
    """Run all 5 distributed DP spending policies with the same config.

    Returns dict keyed by policy name.
    """
    from .privacy import SPENDING_POLICIES

    results = {}
    for policy in SPENDING_POLICIES:
        policy_config = copy.copy(config)
        policy_config.mode = "distributed_adaptive"
        policy_config.spending_policy = policy
        print("=" * 60)
        print(f"Running policy: {policy.upper()}")
        print("=" * 60)
        results[policy] = run_simulation(policy_config)
        print()
    return results


def compare_sync_async(config: FLConfig) -> dict[str, SimulationResults]:
    """Run both sync and async simulations with the same config.

    Returns dict with keys "sync" and "async".
    """
    sync_config = copy.copy(config)
    sync_config.mode = "sync"
    async_config = copy.copy(config)
    async_config.mode = "async"

    print("=" * 60)
    print("Running SYNC simulation...")
    print("=" * 60)
    sync_results = run_simulation(sync_config)

    print()
    print("=" * 60)
    print("Running ASYNC simulation...")
    print("=" * 60)
    async_results = run_simulation(async_config)

    return {"sync": sync_results, "async": async_results}


def compare_all(config: FLConfig) -> dict[str, SimulationResults]:
    """Run sync, async, async_capped, and async_adaptive simulations.

    Returns dict with keys "sync", "async", "async_capped", "async_adaptive".
    """
    results = {}
    for mode_name in ["sync", "async", "async_capped", "async_adaptive"]:
        mode_config = copy.copy(config)
        mode_config.mode = mode_name
        print("=" * 60)
        print(f"Running {mode_name.upper()} simulation...")
        print("=" * 60)
        results[mode_name] = run_simulation(mode_config)
        print()
    return results
