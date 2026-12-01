"""Integer discrete-Gaussian sampling.

The exact sampler follows the rejection construction of Canonne, Kamath,
and Steinke (NeurIPS 2020, Algorithm 1 and its Bernoulli/geometric
subroutines). Its parameter is the *squared lattice scale*, not the
distribution's exact variance. Random bits come from SystemRandom unless a
generator is supplied explicitly for tests.
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
import multiprocessing
from typing import Protocol


_parallel_sampler: ContextVar[tuple[ProcessPoolExecutor, int] | None] = ContextVar(
    "exact_noise_parallel_sampler", default=None)


@contextmanager
def parallel_exact_noise(workers: int = 1):
    """Parallelise independent exact draws; leave their law and OS RNG unchanged.

    A functional experiment may distribute coordinate draws over CPU workers.
    This is not simulated client/committee communication or a deployment timing.
    Explicit test RNGs always use the serial path.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("noise workers must be a positive integer")
    if workers == 1:
        yield
        return
    if _parallel_sampler.get() is not None:
        raise RuntimeError("parallel exact-noise contexts must not be nested")
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        token = _parallel_sampler.set((executor, workers))
        try:
            yield
        finally:
            _parallel_sampler.reset(token)


class _IntegerRandom(Protocol):
    def randrange(self, stop: int) -> int: ...


def _bernoulli(p: Fraction, rng: _IntegerRandom) -> bool:
    """Draw Bernoulli(p) using an integer uniform draw, for rational p."""
    if not 0 <= p <= 1:
        raise ValueError("Bernoulli parameter must lie in [0, 1]")
    return rng.randrange(p.denominator) < p.numerator


def _bernoulli_exp_unit(x: Fraction, rng: _IntegerRandom) -> bool:
    """Draw Bernoulli(exp(-x)) for rational 0 <= x <= 1.

    Continuing through k trials has probability x**k/k!, so the parity
    of the first failed trial has probability exp(-x) of being odd.
    """
    k = 1
    while _bernoulli(x / k, rng):
        k += 1
    return k % 2 == 1


def _bernoulli_exp(x: Fraction, rng: _IntegerRandom) -> bool:
    """Draw Bernoulli(exp(-x)) for any nonnegative rational x."""
    if x < 0:
        raise ValueError("exponential Bernoulli parameter must be nonnegative")
    while x > 1:
        if not _bernoulli_exp_unit(Fraction(1), rng):
            return False
        x -= 1
    return _bernoulli_exp_unit(x, rng)


def _geometric_exp(x: Fraction, rng: _IntegerRandom) -> int:
    """Sample k >= 0 with mass proportional to exp(-x*k).

    The decomposition into a residue modulo x.denominator and a
    geometric(exp(-1)) quotient avoids O(1/x) Bernoulli trials when the
    Gaussian lattice scale is large.
    """
    if x <= 0:
        raise ValueError("geometric scale must be positive")
    denominator = x.denominator
    while True:
        residue = rng.randrange(denominator)
        if _bernoulli_exp(Fraction(residue, denominator), rng):
            break
    quotient = 0
    while _bernoulli_exp(Fraction(1), rng):
        quotient += 1
    return (quotient * denominator + residue) // x.numerator


def _discrete_laplace(scale: int, rng: _IntegerRandom) -> int:
    """Sample an integer with mass proportional to exp(-abs(k)/scale)."""
    if scale <= 0:
        raise ValueError("Laplace scale must be positive")
    while True:
        negative = bool(rng.randrange(2))
        magnitude = _geometric_exp(Fraction(1, scale), rng)
        if negative and magnitude == 0:
            continue  # Do not count zero twice.
        return -magnitude if negative else magnitude


def _discrete_gaussian_one(sigma_sq: Fraction, rng: _IntegerRandom) -> int:
    """Sample from mass proportional to exp(-k*k/(2*sigma_sq))."""
    if sigma_sq == 0:
        return 0
    if sigma_sq < 0:
        raise ValueError("squared lattice scale must be nonnegative")
    # Exact floor(sqrt(sigma_sq)), without floating-point rounding.
    scale = math.isqrt(sigma_sq.numerator // sigma_sq.denominator) + 1
    while True:
        candidate = _discrete_laplace(scale, rng)
        bias = (abs(candidate) - sigma_sq / scale) ** 2 / (2 * sigma_sq)
        if _bernoulli_exp(bias, rng):
            return candidate


def sample_discrete_gaussian_ints(
    sigma_sq: float | Fraction,
    count: int,
    *,
    rng: _IntegerRandom | None = None,
) -> list[int]:
    """Draw independent exact lattice-Gaussian coordinates.

    A float parameter denotes its exact binary rational value. Passing a
    Fraction preserves a public rational scale without floating-point
    conversion. The default RNG uses operating-system randomness.
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    if isinstance(sigma_sq, float) and not math.isfinite(sigma_sq):
        raise ValueError("squared lattice scale must be finite")
    scale_sq = Fraction(sigma_sq)
    if scale_sq < 0:
        raise ValueError("squared lattice scale must be nonnegative")
    source = random.SystemRandom() if rng is None else rng
    return [_discrete_gaussian_one(scale_sq, source) for _ in range(count)]


def sample_discrete_gaussian(
    sigma_sq: float | Fraction,
    shape: tuple[int, ...],
    *,
    rng: _IntegerRandom | None = None,
) -> torch.Tensor:
    """Return independent discrete-Gaussian coordinates as an integer tensor."""
    import torch

    if any(size < 0 for size in shape):
        raise ValueError("shape dimensions must be nonnegative")
    count = math.prod(shape)
    parallel = _parallel_sampler.get()
    if rng is None and parallel is not None and count >= 4096:
        executor, workers = parallel
        size, remainder = divmod(count, workers)
        counts = [size + int(i < remainder) for i in range(workers)]
        # Spawned workers construct independent SystemRandom sources. No seeded
        # PRNG state is copied, and no sum is replaced by a single Gaussian draw.
        parts = executor.map(sample_discrete_gaussian_ints,
                             [sigma_sq] * workers, counts)
        values = [value for part in parts for value in part]
    else:
        values = sample_discrete_gaussian_ints(sigma_sq, count, rng=rng)
    return torch.tensor(values, dtype=torch.long).reshape(shape)


def sample_committee_share_sum(
    guaranteed_sigma_sq: float | Fraction,
    shape: tuple[int, ...],
    *,
    live_privatisers: int,
    honest_floor: int,
    exact: bool = True,
    rng: _IntegerRandom | None = None,
) -> torch.Tensor:
    """Sum independent lattice shares after calibrating at the honest floor.

    Each share has squared scale ``guaranteed_sigma_sq / honest_floor``.
    The all-honest utility simulation draws ``live_privatisers`` shares, while
    the privacy ledger must certify the smaller, guaranteed honest subset.
    This models the aggregate noise law, not the protected submission or
    committee communication protocol.
    """
    import torch

    if not 1 <= honest_floor <= live_privatisers:
        raise ValueError("honest_floor must be between 1 and live_privatisers")
    if any(size < 0 for size in shape):
        raise ValueError("shape dimensions must be nonnegative")
    scale_sq = Fraction(guaranteed_sigma_sq) / honest_floor
    if scale_sq < 0:
        raise ValueError("guaranteed_sigma_sq must be nonnegative")
    if scale_sq == 0:
        return torch.zeros(shape, dtype=torch.long)
    full_shape = (live_privatisers, *shape)
    if exact:
        shares = sample_discrete_gaussian(scale_sq, full_shape, rng=rng)
    else:
        if rng is not None:
            raise ValueError("rng is supported only by the exact sampler")
        shares = sample_dgauss_approx(float(scale_sq), full_shape)
    return shares.sum(dim=0)


def sample_gaussian_reference_sum(
    share_scale_sq: float,
    contributors: int,
    shape: tuple[int, ...],
    *,
    generator=None,
) -> torch.Tensor:
    """Simulate a continuous Gaussian share sum with one floating-point draw.

    Independent N(0, s^2) shares sum to N(0, contributors*s^2). This is
    exact for that continuous reference, not for a discrete-Gaussian sum.
    It is an experiment-only utility surrogate, with no sampler DP claim.
    """
    import torch

    if (type(contributors) is not int or contributors < 1
            or not math.isfinite(share_scale_sq) or share_scale_sq < 0
            or any(type(size) is not int or size < 0 for size in shape)):
        raise ValueError("invalid Gaussian-reference scale, count, or shape")
    total_scale_sq = share_scale_sq * contributors
    if not math.isfinite(total_scale_sq):
        raise ValueError("Gaussian-reference sum scale must be finite")
    return torch.randn(shape, dtype=torch.float64, generator=generator) * math.sqrt(total_scale_sq)


def sample_dgauss_approx(sigma_sq: float, shape: tuple[int, ...]) -> torch.Tensor:
    """Fast rounded-continuous approximation for non-certified experiments."""
    import torch

    sigma = math.sqrt(sigma_sq)
    continuous = torch.randn(shape) * sigma
    return torch.round(continuous).to(torch.long)
