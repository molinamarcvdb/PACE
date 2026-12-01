"""Rényi differential privacy accounting for the subsampled Gaussian mechanism.

This module gives a non-asymptotic alternative to the GDP-based accounting in
``privacy.py``. Where ``DistributedGDPBudget`` collapses each round's privacy
cost to a single GDP parameter ``mu_t`` (exact for the plain Gaussian
mechanism, but only asymptotically justified for the *subsampled* Gaussian
mechanism as the number of rounds grows and the per-round cost shrinks), this
module tracks privacy loss directly as a small vector of Renyi divergences,
one per Renyi order, composed by simple addition every round. The conversion
from the composed Renyi curve to (epsilon, delta)-DP is a standard,
unconditionally valid inequality: it holds at every round, for any number of
rounds and any per-round cost, with no asymptotic regime required.

The intended use is as a cross-check alongside the existing GDP accounting,
not a replacement for it in the hot per-round retirement loop: the exact
per-order sum (``subsampled_gaussian_rdp``) is the standard Poisson-subsampled
Gaussian RDP bound (Mironov, Talwar & Zhang, 2019), computed exactly for
integer orders. Our protocol samples a fixed-size subset without replacement
rather than Poisson-subsampling; the Poisson bound is the standard, widely
implemented proxy for this (used by essentially every practical DP-SGD
accountant) and is documented here as an explicit modeling choice, not
silently substituted.
"""

from __future__ import annotations

import functools
import math

# Standard integer-order grid used by moments-accountant-style implementations
# (e.g. the classic TensorFlow Privacy RDP accountant). Restricting to integer
# orders keeps `subsampled_gaussian_rdp` an exact finite sum rather than
# requiring a separate approximation for non-integer orders.
DEFAULT_ALPHA_ORDERS: tuple[int, ...] = tuple(
    list(range(2, 33)) + [48, 64, 96, 128, 256]
)


def subsampled_gaussian_rdp(q: float, noise_multiplier: float, alpha: int) -> float:
    """Exact RDP of the Poisson-subsampled Gaussian mechanism at integer order alpha.

    Args:
        q: subsampling / inclusion rate in [0, 1].
        noise_multiplier: sigma / sensitivity of the *base* Gaussian mechanism,
            i.e. the mechanism that would be applied without subsampling.
        alpha: integer Renyi order, alpha >= 2.

    Returns:
        An upper bound on D_alpha(P || P') for this mechanism, exact for
        integer alpha (Mironov, Talwar & Zhang, 2019).
    """
    if alpha < 2 or alpha != int(alpha):
        raise ValueError("subsampled_gaussian_rdp requires an integer alpha >= 2")
    if q <= 0.0:
        return 0.0
    if noise_multiplier <= 0.0:
        return float("inf")
    if q >= 1.0:
        # No subsampling: reduces to the plain Gaussian mechanism, for which
        # this identity is exact, D_alpha = alpha / (2 sigma^2).
        return alpha / (2.0 * noise_multiplier**2)

    alpha = int(alpha)
    log_1mq = math.log1p(-q)
    log_q = math.log(q)
    log_terms = []
    for k in range(0, alpha + 1):
        log_binom = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        log_term = (
            log_binom
            + (alpha - k) * log_1mq
            + k * log_q
            + (k * k - k) / (2.0 * noise_multiplier**2)
        )
        log_terms.append(log_term)
    m = max(log_terms)
    log_sum = m + math.log(sum(math.exp(t - m) for t in log_terms))
    return log_sum / (alpha - 1)


def rdp_for_round(
    mu_t: float, q: float, alphas=DEFAULT_ALPHA_ORDERS,
    subsample_mode: str = "poisson",
) -> dict[int, float]:
    """Per-round RDP contribution at every order, from the delivered GDP parameter.

    ``mu_t`` is the post-amplification GDP parameter this round's mechanism is
    calibrated to (what ``DistributedGDPBudget`` calls ``sqrt(mu_sq_round)``).
    The corresponding *base* mechanism, before accounting for subsampling, has
    GDP parameter ``mu_t / q``; for a plain Gaussian mechanism, GDP parameter
    ``mu`` and noise multiplier are related exactly by ``noise_multiplier =
    1 / mu``, which gives the ``noise_multiplier`` passed to the subsampled
    RDP formula.

    ``subsample_mode`` selects which subsampling regime's RDP bound applies:
    "poisson" uses the exact Poisson-subsampled Gaussian RDP (Mironov, Talwar
    & Zhang 2019, add/remove adjacency); "fixed_size" uses the tight
    without-replacement bound (Wang, Balle & Kasiviswanathan 2019, Theorem 27,
    substitution adjacency), which requires strictly more noise for the same
    q since it composes under the harder substitution relation.
    """
    if mu_t <= 0.0:
        return {a: 0.0 for a in alphas}
    base_mu = mu_t / q if q > 0 else mu_t
    noise_multiplier = 1.0 / base_mu
    if subsample_mode == "fixed_size":
        return {a: subsampled_gaussian_rdp_wor(q, noise_multiplier, a) for a in alphas}
    return {a: subsampled_gaussian_rdp(q, noise_multiplier, a) for a in alphas}


def committee_lattice_rdp_for_round(
    mu_t: float,
    q: float,
    *,
    num_levels: int,
    dimension: int,
    honest_floor: int,
    alphas=DEFAULT_ALPHA_ORDERS,
) -> dict[int, float]:
    """Bound one hidden-Poisson round with exact lattice committee shares.

    ``mu_t = q*num_levels / aggregate_scale`` is the simulator's nominal
    parameter. Coordinate-wise stochastic rounding gives the zero-out integer
    sensitivity ``Delta = num_levels + sqrt(dimension)``. The lattice
    reference has the same integer-order Poisson RDP formula as a continuous
    Gaussian at ``mu_t * Delta / num_levels``. DDGauss's two-sided
    share-convolution bound adds ``2*zeta + zeta/(alpha-1)``; see the paper's
    discrete-bridge and discrete-RDP appendices. The smaller honest subset,
    not all live privatisers, determines this privacy cost.

    This is a conditional numerical accountant: it assumes the paper's
    authenticated hidden-Poisson and certified-release properties. It does
    not make this training simulator a cryptographic implementation.
    """
    if num_levels <= 0 or dimension <= 0 or honest_floor <= 0:
        raise ValueError("num_levels, dimension, and honest_floor must be positive")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if mu_t <= 0.0 or q == 0.0:
        return {a: 0.0 for a in alphas}

    aggregate_scale = num_levels * q / mu_t
    share_scale = aggregate_scale / math.sqrt(honest_floor)
    if honest_floor > 1 and share_scale < 0.5:
        # The DDGauss convolution bound requires every share scale >= 1/2.
        return {a: float("inf") for a in alphas}

    sensitivity = num_levels + math.sqrt(dimension)
    reference = rdp_for_round(
        mu_t * sensitivity / num_levels, q, alphas, subsample_mode="poisson")
    if honest_floor == 1:
        return reference

    scale_sq = share_scale * share_scale
    zeta = 5.0 * dimension * math.fsum(
        math.exp(-2.0 * math.pi**2 * scale_sq * r / (r + 1))
        for r in range(1, honest_floor)
    )
    # Conservative floor prevents an underflowed exponential being treated
    # as a proof that the bridge correction is mathematically zero.
    zeta = max(1e-12, math.nextafter(zeta, math.inf))
    return {
        a: reference[a] + 2.0 * zeta + zeta / (a - 1)
        for a in alphas
    }


def _log_binom(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _gaussian_base_rdp(k: int, noise_multiplier: float) -> float:
    """RDP of the plain (non-subsampled) Gaussian mechanism at integer order
    k >= 0; epsilon(0) = 0 by the same formula, needed for B(epsilon, l)."""
    return k / (2.0 * noise_multiplier**2)


@functools.lru_cache(maxsize=100_000)
def _forward_finite_difference_B(l: int, noise_multiplier: float) -> float:
    """B(epsilon, l) from Wang, Balle & Kasiviswanathan (2019), Appendix B.5:
    the l-th order forward finite difference of e^{(x-1) epsilon(x)} at 0,

        B(epsilon, l) = sum_{i=0}^{l} (-1)^i * C(l, i) * e^{(i-1) epsilon(i)}.

    Used by Theorem 27's tighter WOR bound, valid for mechanisms whose RDP
    guarantee is tight and self-consistent (Definition 26); the paper's own
    Lemma 30 proves this holds for the Gaussian mechanism.

    The individual terms grow like e^{i(i-1)/(2 sigma^2)}, quadratically in
    the exponent, and can overflow float64 well before the (possibly
    cancelling) alternating sum would. We use Python's arbitrary-precision
    Decimal for the summation to avoid this rather than silently truncating;
    if that still overflows (astronomically small noise_multiplier and large
    l), we return inf, which safely drops this order from the min in
    ``rdp_to_eps`` rather than crashing.
    """
    from decimal import Decimal, getcontext

    getcontext().prec = 80
    total = Decimal(0)
    try:
        for i in range(0, l + 1):
            sign = Decimal(1) if i % 2 == 0 else Decimal(-1)
            eps_i = _gaussian_base_rdp(i, noise_multiplier)
            binom = Decimal(math.comb(l, i))
            total += sign * binom * Decimal(i - 1).__mul__(Decimal(eps_i)).exp()
    except (OverflowError, ArithmeticError):
        return float("inf")
    try:
        return float(total)
    except OverflowError:
        return float("inf")


def subsampled_gaussian_rdp_wor_general(q: float, noise_multiplier: float, alpha: int) -> float:
    """RDP of the fixed-size-without-replacement (WOR) subsampled Gaussian
    mechanism at integer order alpha, sampling at ratio q = m/n, via the
    *general* (any-mechanism) bound, Theorem 9 of Wang, Balle &
    Kasiviswanathan (2019, AISTATS). Verified by hand against the paper's
    theorem statement (not just recalled): this is a correct implementation
    of Theorem 9, but Theorem 9 is deliberately general-purpose (applies to
    any base mechanism, not just Gaussian) and is looser than the
    Gaussian-specific refinement in ``subsampled_gaussian_rdp_wor`` (Theorem
    27 in the same paper). Kept for reference / as a fallback for mechanisms
    where the tighter theorem's preconditions do not hold.
    """
    if alpha < 2 or alpha != int(alpha):
        raise ValueError("subsampled_gaussian_rdp_wor_general requires an integer alpha >= 2")
    if q <= 0.0:
        return 0.0
    if noise_multiplier <= 0.0:
        return float("inf")
    alpha = int(alpha)

    d2 = _gaussian_base_rdp(2, noise_multiplier)
    term2 = math.exp(2 * math.log(q) + _log_binom(alpha, 2)) * min(
        4.0 * (math.exp(d2) - 1.0), 2.0 * math.exp(d2)
    )
    total = 1.0 + term2
    try:
        for k in range(3, alpha + 1):
            dk = _gaussian_base_rdp(k, noise_multiplier)
            term_k = math.exp(k * math.log(q) + _log_binom(alpha, k)) * 2.0 * math.exp((k - 1) * dk)
            total += term_k
    except OverflowError:
        return float("inf")
    return math.log(total) / (alpha - 1)


@functools.lru_cache(maxsize=100_000)
def subsampled_gaussian_rdp_wor(q: float, noise_multiplier: float, alpha: int) -> float:
    """RDP of the fixed-size-without-replacement (WOR) subsampled Gaussian
    mechanism at integer order alpha, sampling at ratio q = m/n, via the
    Gaussian-specific tighter bound, Theorem 27 (Appendix B.5) of Wang,
    Balle & Kasiviswanathan (2019, AISTATS). This theorem requires the base
    mechanism's RDP guarantee to be "tight and self-consistent" (their
    Definition 26); the paper's own Lemma 30 proves epsilon(alpha) =
    alpha / (2 sigma^2) satisfies this for the Gaussian mechanism, which is
    exactly our setting, so this bound applies directly, not by analogy.

        D_alpha(WOR) <= 1/(alpha-1) * log(
            1
            + C(alpha,2) * q^2 * min(4*(e^{D_2}-1), 2*e^{D_2})
            + 4 * sum_{j=3}^{alpha} C(alpha,j) * q^j
                  * sqrt(B(D, 2*floor(j/2)) * B(D, 2*ceil(j/2)))
        )

    where B is the forward finite difference defined in
    ``_forward_finite_difference_B``. This is a strict tightening of
    ``subsampled_gaussian_rdp_wor_general`` (Theorem 9) for the j >= 3
    terms; the j = 2 term is identical in both theorems.
    """
    if alpha < 2 or alpha != int(alpha):
        raise ValueError("subsampled_gaussian_rdp_wor requires an integer alpha >= 2")
    if q <= 0.0:
        return 0.0
    if noise_multiplier <= 0.0:
        return float("inf")
    alpha = int(alpha)

    d2 = _gaussian_base_rdp(2, noise_multiplier)
    try:
        term2 = math.exp(2 * math.log(q) + _log_binom(alpha, 2)) * min(
            4.0 * (math.exp(d2) - 1.0), 2.0 * math.exp(d2)
        )
    except OverflowError:
        # noise_multiplier tiny enough that even the j=2 term overflows
        # float64; the true RDP here is enormous regardless of exact value,
        # so returning inf is safe (rdp_to_eps takes a min over orders and
        # skips unhelpful ones, same fallback as _forward_finite_difference_B).
        return float("inf")
    total = 1.0 + term2
    for j in range(3, alpha + 1):
        b_lo = _forward_finite_difference_B(2 * (j // 2), noise_multiplier)
        b_hi = _forward_finite_difference_B(2 * -(-j // 2), noise_multiplier)  # ceil division
        cross = b_lo * b_hi
        if cross < 0.0:
            # Should not happen for the Gaussian mechanism per Lemma 30, but
            # guard against a numerically negative product under sqrt.
            cross = 0.0
        term_j = 4.0 * math.exp(j * math.log(q) + _log_binom(alpha, j)) * math.sqrt(cross)
        total += term_j
    return math.log(total) / (alpha - 1)


def compose_rdp(rdp_a: dict[int, float], rdp_b: dict[int, float]) -> dict[int, float]:
    """Compose two rounds' RDP vectors. Exact: RDP composes by simple addition
    at each fixed order, with no asymptotic step, unlike the GDP shortcut."""
    return {a: rdp_a.get(a, 0.0) + rdp_b.get(a, 0.0) for a in rdp_a}


def rdp_to_eps(rdp: dict[int, float], delta: float) -> float:
    """Convert a composed RDP curve to (epsilon, delta)-DP.

    Uses the standard conversion (Mironov, 2017): for any order alpha,
    epsilon(alpha) = rdp(alpha) + log(1/delta) / (alpha - 1). This holds
    unconditionally for every alpha, at every composition length, no
    asymptotic regime required. We minimize over the available orders to
    get the tightest bound this grid can provide.
    """
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError("delta must be in (0, 1)")
    best = float("inf")
    log_inv_delta = math.log(1.0 / delta)
    for alpha, r in rdp.items():
        if alpha <= 1:
            continue
        eps = r + log_inv_delta / (alpha - 1)
        if eps < best:
            best = eps
    return best


def zero_rdp(alphas=DEFAULT_ALPHA_ORDERS) -> dict[int, float]:
    """An empty RDP accumulator, one entry per order, all zero."""
    return {a: 0.0 for a in alphas}


def find_max_round_mu_t(
    current_rdp: dict[int, float],
    q: float,
    target_epsilon: float,
    delta: float,
    mu_hi: float = 50.0,
    tol: float = 1e-4,
    max_iter: int = 40,
    subsample_mode: str = "poisson",
) -> float:
    """Largest per-round GDP-equivalent mu_t such that composing this round's
    RDP contribution into ``current_rdp`` keeps the resulting (epsilon,
    delta)-DP guarantee at or below ``target_epsilon``.

    This is the RDP analogue of the GDP safety cap
    ``min(mu_sq_budget - mu_sq_spent)``: under RDP there is no single
    remaining-budget scalar to subtract from, since the binding Renyi order
    can change round to round, so the cap is found by search rather than
    closed form. epsilon(mu_t) is monotonically increasing in mu_t (more
    round noise-cost strictly increases every order's RDP, and rdp_to_eps is
    a min over increasing functions, hence itself increasing), so bisection
    is well posed.
    """

    def eps_at(mu_t: float) -> float:
        if mu_t <= 0.0:
            return rdp_to_eps(current_rdp, delta)
        candidate = compose_rdp(current_rdp, rdp_for_round(mu_t, q, subsample_mode=subsample_mode))
        return rdp_to_eps(candidate, delta)

    if eps_at(0.0) >= target_epsilon:
        return 0.0
    lo, hi = 0.0, mu_hi
    if eps_at(hi) <= target_epsilon:
        return hi
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        if eps_at(mid) <= target_epsilon:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def find_constant_schedule_mu_t(
    n_rounds_expected: float,
    q: float,
    target_epsilon: float,
    delta: float,
    mu_hi: float = 10.0,
    tol: float = 1e-5,
    max_iter: int = 50,
    subsample_mode: str = "poisson",
) -> float:
    """Constant per-round GDP-equivalent mu_t such that composing it over
    ``n_rounds_expected`` rounds lands exactly at ``target_epsilon`` under
    exact RDP accounting.

    This is the RDP analogue of the GDP "fixed" policy's
    ``mu_sq_budget / expected_participations`` division: both compute a flat
    per-round spend calibrated to just reach the target over the expected
    number of participations. The GDP version has a closed form because GDP
    composes by simple scalar addition; this one needs a search because the
    binding Renyi order, and hence the composed epsilon, is not linear in
    mu_t. Monotonicity of epsilon in mu_t (see ``find_max_round_mu_t``) makes
    the search well posed.

    Without this, a policy that proposes the GDP-calibrated spend every
    round while a *different* accounting tool enforces the actual safety cap
    will have most of its proposals rejected outright once the true
    per-round cost is higher than the GDP estimate assumed, causing many
    clients to be simultaneously and prematurely retired rather than the
    population thinning out gradually.
    """
    n = max(n_rounds_expected, 1.0)

    def eps_at(mu_t: float) -> float:
        if mu_t <= 0.0:
            return 0.0
        per_round = rdp_for_round(mu_t, q, subsample_mode=subsample_mode)
        composed = {a: v * n for a, v in per_round.items()}
        return rdp_to_eps(composed, delta)

    if eps_at(mu_hi) <= target_epsilon:
        return mu_hi
    lo, hi = 0.0, mu_hi
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        if eps_at(mid) <= target_epsilon:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def find_constant_committee_lattice_mu_t(
    n_rounds_expected: float,
    q: float,
    target_epsilon: float,
    delta: float,
    *,
    num_levels: int,
    dimension: int,
    honest_floor: int,
    mu_hi: float = 10.0,
    tol: float = 1e-7,
    max_iter: int = 60,
) -> float:
    """Calibrate the fixed schedule against the committee lattice RDP curve.

    The returned nominal ``mu_t`` is converted to the guaranteed aggregate
    squared scale by ``(num_levels*q/mu_t)**2``. Bisection uses precisely the
    per-round curve later used for cap checks and ledger updates.
    """
    n = max(n_rounds_expected, 1.0)

    def eps_at(mu_t: float) -> float:
        if mu_t <= 0.0:
            return 0.0
        one_round = committee_lattice_rdp_for_round(
            mu_t, q, num_levels=num_levels, dimension=dimension,
            honest_floor=honest_floor,
        )
        return rdp_to_eps({a: n * v for a, v in one_round.items()}, delta)

    if eps_at(mu_hi) <= target_epsilon:
        return mu_hi
    lo, hi = 0.0, mu_hi
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        if eps_at(mid) <= target_epsilon:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo
