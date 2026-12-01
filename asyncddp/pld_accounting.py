"""Privacy-loss-distribution (PLD) accounting for the subsampled Gaussian.

Third accountant next to the GDP scalar (``privacy.py``) and the Renyi
curve (``rdp_accounting.py``). The three answer the same question, "what
(epsilon, delta) does this client's participation history cost?", with
different validity/tightness profiles:

* GDP scalar with mu_t = q / sigma: a heuristic. It is exact for a plain
  Gaussian and only asymptotically justified for the *subsampled* Gaussian.
  At finite compositions it is not a bound at all (it under-reports).
* RDP: composition is exact in Renyi space, but the conversion to
  (epsilon, delta) (Mironov 2017) is a loose upper bound whose slack,
  log(1/delta)/(alpha-1), does not shrink with the number of rounds. Valid,
  pessimistic.
* PLD (Koskela et al. 2020; Gopi, Lee & Wutschitz 2021): numerically
  composes the privacy-loss random variable of the actual mechanism and
  reads (epsilon, delta) off it directly. Valid (the discretisation is
  one-sided, ``pessimistic_estimate=True``) and tight up to that
  discretisation. This is what production accountants use and what the
  ledger should enforce.

Implementation uses Google's ``dp_accounting`` PLD (add/remove adjacency for
the Poisson-subsampled Gaussian, which is the neighbouring relation of the
per-round mechanism in the paper). The mu_t <-> sigma mapping is the same as
``rdp_accounting.rdp_for_round`` so the three accountants are always scoring
the *same* deployed mechanism: base noise multiplier sigma = q / mu_t.

Cost: one PLD compose is an FFT convolution (~20 ms); ``self_compose`` of a
constant per-round PLD over n rounds is ~0.2 s. Per-client ledgers are kept
as multisets of round descriptors and their composed epsilon is memoised on
the multiset, so the fixed-spend policy (every charged client shares the
same multiset up to count) costs one composition per distinct count.
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from typing import Mapping

from dp_accounting.pld import privacy_loss_distribution as _pld

# Discretisation of the privacy-loss grid. 1e-4 is the dp_accounting default
# and gives epsilon to ~3 decimals at delta=1e-5 for the paper's operating
# points; the estimate is pessimistic (a valid upper bound) at any grid.
VALUE_DISCRETIZATION_INTERVAL = 1e-4

# Round descriptors are keyed on (mu_t, q) rounded so that floating-point
# noise in a calibrated mu_t does not defeat memoisation.
_KEY_DECIMALS = 9


def _key(mu_t: float, q: float) -> tuple[float, float]:
    return (round(float(mu_t), _KEY_DECIMALS), round(float(q), _KEY_DECIMALS))


def sigma_from_mu_t(mu_t: float, q: float) -> float:
    """Base Gaussian noise multiplier for a round whose delivered
    (post-amplification) GDP-heuristic parameter is mu_t: sigma = q / mu_t.
    Identical to the mapping in ``rdp_accounting.rdp_for_round``."""
    if mu_t <= 0.0:
        return float("inf")
    base_mu = mu_t / q if q > 0 else mu_t
    return 1.0 / base_mu


@functools.lru_cache(maxsize=128)
def _pld_for_key(key: tuple[float, float]) -> _pld.PrivacyLossDistribution:
    mu_t, q = key
    sigma = sigma_from_mu_t(mu_t, q)
    return _pld.from_gaussian_mechanism(
        standard_deviation=sigma,
        sensitivity=1.0,
        sampling_prob=q,
        pessimistic_estimate=True,
        value_discretization_interval=VALUE_DISCRETIZATION_INTERVAL,
    )


def pld_for_round(mu_t: float, q: float) -> _pld.PrivacyLossDistribution:
    """PLD of one round of the Poisson-subsampled Gaussian at rate q whose
    base noise multiplier is sigma = q / mu_t (see ``sigma_from_mu_t``)."""
    return _pld_for_key(_key(mu_t, q))


def pld_for_sigma(sigma: float, q: float) -> _pld.PrivacyLossDistribution:
    """Same as ``pld_for_round`` but parameterised directly by sigma."""
    return _pld_for_key(_key(q / sigma, q))


# ---------------------------------------------------------------------------
# Per-client history = multiset of round descriptors
# ---------------------------------------------------------------------------

History = Mapping[tuple[float, float], int]


def zero_pld() -> Counter:
    """An empty per-client ledger: Counter[(mu_t, q)] -> charged rounds."""
    return Counter()


def compose_pld(history: Counter, mu_t: float, q: float) -> Counter:
    """Return a new history with one more round of (mu_t, q) charged."""
    out = Counter(history)
    if mu_t > 0.0:
        out[_key(mu_t, q)] += 1
    return out


def _frozen(history: History) -> tuple[tuple[tuple[float, float], int], ...]:
    return tuple(sorted((k, c) for k, c in history.items() if c > 0))


@functools.lru_cache(maxsize=65536)
def _composed_pld(frozen: tuple) -> _pld.PrivacyLossDistribution | None:
    """Composed PLD of a multiset, built incrementally: the multiset with one
    fewer round of its last key is looked up (cached) and composed with a
    single-round PLD (~20 ms), so a ledger that grows one round at a time
    never pays for a full self_compose."""
    if not frozen:
        return None
    key, count = frozen[-1]
    if count > 1:
        prev = frozen[:-1] + ((key, count - 1),)
    else:
        prev = frozen[:-1]
    base = _composed_pld(prev)
    part = _pld_for_key(key)
    return part if base is None else base.compose(part)


def pld_to_eps(history: History, delta: float) -> float:
    """(epsilon, delta)-DP of a composed history, read directly off the PLD."""
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError("delta must be in (0, 1)")
    composed = _composed_pld(_frozen(history))
    if composed is None:
        return 0.0
    return float(composed.get_epsilon_for_delta(delta))


def constant_schedule_eps(n_rounds: int, mu_t: float, q: float, delta: float) -> float:
    """epsilon after n_rounds identical rounds of (mu_t, q).

    Fixed schedules use ``self_compose`` directly and cache only the scalar
    epsilon. This avoids retaining a full PLD for every intermediate charge
    count in the live ledger.
    """
    if n_rounds <= 0 or mu_t <= 0.0:
        return 0.0
    return _constant_schedule_eps(_key(mu_t, q), int(n_rounds), float(delta))


@functools.lru_cache(maxsize=4096)
def _constant_schedule_eps(
    key: tuple[float, float], n_rounds: int, delta: float,
) -> float:
    return float(
        _pld_for_key(key).self_compose(n_rounds).get_epsilon_for_delta(delta)
    )


# ---------------------------------------------------------------------------
# Calibration (bisection; epsilon is monotone increasing in mu_t)
# ---------------------------------------------------------------------------

def find_constant_schedule_mu_t(
    n_rounds_expected: float,
    q: float,
    target_epsilon: float,
    delta: float,
    mu_hi: float = 10.0,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> float:
    """Constant per-round mu_t such that n_rounds_expected identical rounds
    land exactly at target_epsilon under PLD accounting. PLD analogue of
    ``rdp_accounting.find_constant_schedule_mu_t``."""
    n = int(math.ceil(max(n_rounds_expected, 1.0)))

    def eps_at(mu_t: float) -> float:
        return constant_schedule_eps(n, mu_t, q, delta)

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


def find_max_round_mu_t(
    history: History,
    q: float,
    target_epsilon: float,
    delta: float,
    mu_hi: float = 50.0,
    tol: float = 1e-4,
    max_iter: int = 40,
) -> float:
    """Largest mu_t this client can be charged next round without its PLD
    epsilon exceeding target_epsilon. PLD analogue of
    ``rdp_accounting.find_max_round_mu_t``."""

    def eps_at(mu_t: float) -> float:
        return pld_to_eps(compose_pld(Counter(history), mu_t, q), delta)

    if pld_to_eps(history, delta) >= target_epsilon:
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


def find_sigma_for_target(
    n_rounds: int, q: float, target_epsilon: float, delta: float,
    lo: float = 0.3, hi: float = 20.0, tol: float = 1e-5,
) -> float:
    """Base noise multiplier sigma such that n_rounds identical Poisson-
    subsampled Gaussian rounds at rate q cost exactly target_epsilon."""
    def eps_at(sigma: float) -> float:
        return constant_schedule_eps(n_rounds, q / sigma, q, delta)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if eps_at(mid) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi
