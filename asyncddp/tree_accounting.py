"""DP-FTRL privacy accounting via tree sensitivity analysis.

Implements the dynamic-programming algorithm from Appendix D of
Kairouz et al. (2021) "Practical and Private (Deep) Learning without
Sampling or Shuffling" (arXiv:2103.00039).

The key idea: a client participating at most E times in T rounds
affects O(E log T) tree nodes. The worst-case squared L2 sensitivity
across all tree nodes is computed via DP and determines the zCDP (or RDP)
guarantee — valid for ANY participation pattern up to E times.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
# Dynamic programming for worst-case tree sensitivity
# ---------------------------------------------------------------------------

def _check_possible_tree_participation(
    num_participation: int,
    min_separation: int,
    start: int,
    end: int,
    steps: int,
) -> bool:
    """Check if a client can participate num_participation times in steps.

    Args:
        num_participation: Number of appearances.
        min_separation: Minimum gap between consecutive appearances.
        start: First appearance happens after this many steps.
        end: Client won't appear in the last `end` steps.
        steps: Total number of leaf nodes (rounds).
    """
    return start + (min_separation + 1) * num_participation <= steps + end


def _tree_sensitivity_square_sum(
    num_participation: int,
    min_separation: int,
    start: int,
    end: int,
    steps: int,
    cache: dict[tuple[int, int, int, int], float],
) -> float:
    """Compute worst-case sum of squared sensitivity via dynamic programming.

    This recursively splits the binary tree into left and right subtrees
    and exhausts all valid placements of `num_participation` appearances
    across `steps` leaf nodes. See Appendix D of arXiv:2103.00039.

    Args:
        num_participation: Number of times the client appears.
        min_separation: Minimum gap between appearances.
        start: Offset before first possible appearance.
        end: Offset after last possible appearance.
        steps: Total leaf nodes in this (sub)tree.
        cache: Memoization dict keyed by (num_participation, start, end, steps).

    Returns:
        Worst-case sum of squared sensitivities. -inf if infeasible.
    """
    key = (num_participation, start, end, steps)
    if key in cache:
        return cache[key]

    if not _check_possible_tree_participation(
        num_participation, min_separation, start, end, steps
    ):
        result = -np.inf
    elif num_participation == 0:
        result = 0.0
    elif num_participation == 1 and steps == 1:
        result = 1.0
    else:
        steps_log2 = math.log2(steps)
        max_2power = math.floor(steps_log2)
        if max_2power == steps_log2:
            # steps is a power of 2 → root node covers all leaves
            # client appears in the root num_participation times
            result = float(num_participation ** 2)
            max_2power -= 1
        else:
            result = 0.0

        # Try all splits of participations between left and right subtrees
        candidates: list[float] = []
        left_size = 2 ** max_2power
        right_size = steps - left_size

        for right_part in range(num_participation + 1):
            left_part = num_participation - right_part
            for right_start in range(min_separation + 1):
                left_sum = _tree_sensitivity_square_sum(
                    num_participation=left_part,
                    min_separation=min_separation,
                    start=start,
                    end=right_start,
                    steps=left_size,
                    cache=cache,
                )
                if np.isinf(left_sum) and left_sum < 0:
                    candidates.append(-np.inf)
                    continue
                right_sum = _tree_sensitivity_square_sum(
                    num_participation=right_part,
                    min_separation=min_separation,
                    start=right_start,
                    end=end,
                    steps=right_size,
                    cache=cache,
                )
                candidates.append(left_sum + right_sum)

        result += max(candidates) if candidates else 0.0

    cache[key] = result
    return result


def max_tree_sensitivity_square_sum(
    max_participation: int,
    min_separation: int,
    steps: int,
) -> float:
    """Compute worst-case sum of squared sensitivity for tree aggregation.

    Finds the worst case over all valid numbers of participations
    (1 to max_participation).

    Args:
        max_participation: Maximum times a client can participate (E / T_max).
        min_separation: Minimum gap between participations.
        steps: Total rounds (leaf nodes).

    Returns:
        Worst-case sum of squared sensitivities.
    """
    # Find the maximum feasible number of participations
    num_part = max_participation
    while not _check_possible_tree_participation(
        num_part, min_separation, 0, min_separation, steps
    ):
        num_part -= 1
    if num_part <= 0:
        return 0.0

    cache: dict[tuple[int, int, int, int], float] = {}
    candidates = []
    for n in range(1, num_part + 1):
        candidates.append(
            _tree_sensitivity_square_sum(
                n, min_separation, 0, min_separation, steps, cache
            )
        )
    return max(candidates)


# ---------------------------------------------------------------------------
# Privacy guarantees from tree sensitivity
# ---------------------------------------------------------------------------

# RDP orders for conversion to (ε,δ)-DP
_RDP_ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))


def _compute_gaussian_rdp(
    sigma: float, sum_sensitivity_sq: float, alpha: float
) -> float:
    """RDP of Gaussian mechanism at order alpha."""
    if np.isinf(alpha):
        return np.inf
    return alpha * sum_sensitivity_sq / (2.0 * sigma**2)


def _rdp_to_approx_dp(
    rdp: np.ndarray, orders: list[float], delta: float
) -> float:
    """Convert RDP curve to (ε,δ)-DP by optimizing over orders.

    ε = min_α { rdp(α) + log(1/δ) / (α-1) - log(α-1)/α / (α-1) }
    Simplified: ε = min_α { rdp(α) + log(1/δ)/(α-1) }
    """
    eps_candidates = []
    for alpha, rho in zip(orders, rdp):
        if alpha <= 1:
            continue
        eps = rho + math.log(1.0 / delta) / (alpha - 1.0)
        eps_candidates.append(eps)
    return min(eps_candidates) if eps_candidates else float("inf")


def compute_tree_rdp(
    noise_multiplier: float,
    total_steps: int,
    max_participation: int,
    min_separation: int = 0,
    orders: list[float] | None = None,
) -> tuple[np.ndarray, float]:
    """Compute RDP of tree aggregation protocol.

    Args:
        noise_multiplier: Ratio of noise std to L2 sensitivity (σ/Δ).
        total_steps: Total rounds T (leaf nodes).
        max_participation: Max times a client participates (E / T_max).
        min_separation: Min gap between participations.
        orders: RDP orders to evaluate.

    Returns:
        (rdp_array, sensitivity_sq) where rdp_array has one entry per order.
    """
    if orders is None:
        orders = _RDP_ORDERS
    if noise_multiplier <= 0:
        return np.full(len(orders), np.inf), 0.0

    sensitivity_sq = max_tree_sensitivity_square_sum(
        max_participation, min_separation, total_steps
    )
    rdp = np.array([
        _compute_gaussian_rdp(noise_multiplier, sensitivity_sq, alpha)
        for alpha in orders
    ])
    return rdp, sensitivity_sq


def compute_tree_zcdp(
    noise_multiplier: float, sensitivity_sq: float
) -> float:
    """Compute zCDP of tree aggregation: ρ = sensitivity_sq / (2σ²)."""
    return sensitivity_sq / (2.0 * noise_multiplier**2)


def compute_tree_epsilon(
    noise_multiplier: float,
    total_steps: int,
    max_participation: int,
    min_separation: int = 0,
    delta: float = 1e-5,
) -> float:
    """End-to-end: compute (ε,δ)-DP for tree aggregation.

    Uses RDP → (ε,δ)-DP conversion (tighter than zCDP for small ε).

    Args:
        noise_multiplier: σ/Δ ratio.
        total_steps: Total rounds.
        max_participation: Max client participations.
        min_separation: Min gap between participations.
        delta: Target δ.

    Returns:
        ε such that the mechanism is (ε,δ)-DP.
    """
    orders = _RDP_ORDERS
    rdp, _ = compute_tree_rdp(
        noise_multiplier, total_steps, max_participation,
        min_separation, orders
    )
    return _rdp_to_approx_dp(rdp, orders, delta)


def calibrate_noise_multiplier(
    target_epsilon: float,
    delta: float,
    total_steps: int,
    max_participation: int,
    min_separation: int = 0,
    tol: float = 0.01,
) -> float:
    """Find noise_multiplier achieving target (ε,δ)-DP via binary search.

    Args:
        target_epsilon: Target ε.
        delta: Target δ.
        total_steps: Total rounds T.
        max_participation: Max client participations T_max.
        min_separation: Min gap between participations.
        tol: Tolerance on ε for convergence.

    Returns:
        noise_multiplier (σ/Δ) achieving approximately target_epsilon.
    """
    lo, hi = 0.01, 1000.0

    # Ensure hi is large enough
    eps_hi = compute_tree_epsilon(hi, total_steps, max_participation,
                                   min_separation, delta)
    if eps_hi > target_epsilon:
        raise ValueError(
            f"Cannot achieve ε={target_epsilon} even with noise_multiplier={hi}. "
            f"Got ε={eps_hi:.2f}. Try fewer rounds or lower max_participation."
        )

    for _ in range(100):  # max iterations
        mid = (lo + hi) / 2.0
        eps_mid = compute_tree_epsilon(mid, total_steps, max_participation,
                                        min_separation, delta)
        if abs(eps_mid - target_epsilon) < tol:
            return mid
        if eps_mid > target_epsilon:
            lo = mid  # need more noise
        else:
            hi = mid  # can reduce noise
    return (lo + hi) / 2.0
