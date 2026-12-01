"""Small vectorized Shamir implementation for the prototype backend.

This is a correctness-oriented reference implementation over the Mersenne
prime 2**31 - 1.  It is suitable for synthetic integer vectors whose released
sum stays inside (-P/2, P/2); it is not a replacement for OPA's packed secret
sharing or production finite-field code.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


PRIME = 2_147_483_647


def _as_field(values: np.ndarray, prime: int = PRIME) -> np.ndarray:
    return np.asarray(values, dtype=np.int64) % prime


def share_vector(
    secret: np.ndarray,
    *,
    threshold: int,
    n_shares: int,
    rng: np.random.Generator,
    prime: int = PRIME,
) -> list[np.ndarray]:
    """Share one integer vector among points 1..n_shares."""
    if not 1 <= threshold <= n_shares:
        raise ValueError("threshold must be in [1, n_shares]")
    secret_f = _as_field(secret, prime)
    coefficients = [secret_f]
    coefficients.extend(
        rng.integers(0, prime, size=secret_f.shape, dtype=np.int64)
        for _ in range(threshold - 1)
    )

    shares: list[np.ndarray] = []
    for x in range(1, n_shares + 1):
        value = coefficients[-1].copy()
        for coefficient in reversed(coefficients[:-1]):
            # x is at most the committee size, so this multiplication remains
            # safely inside int64 before the modular reduction.
            value = (value * x + coefficient) % prime
        shares.append(value)
    return shares


def aggregate_vectors(
    vectors: Iterable[np.ndarray], *, prime: int = PRIME
) -> np.ndarray:
    iterator = iter(vectors)
    try:
        total = _as_field(next(iterator), prime).copy()
    except StopIteration as exc:
        raise ValueError("at least one vector is required") from exc
    for vector in iterator:
        total = (total + _as_field(vector, prime)) % prime
    return total


def lagrange_coefficient_at_zero(
    x: int, points: Sequence[int], *, prime: int = PRIME
) -> int:
    """Coefficient for the share at x when interpolating at zero."""
    if x not in points or len(set(points)) != len(points):
        raise ValueError("x must occur once in a set of distinct points")
    numerator = 1
    denominator = 1
    for other in points:
        if other == x:
            continue
        numerator = (numerator * (-other)) % prime
        denominator = (denominator * (x - other)) % prime
    return (numerator * pow(denominator, -1, prime)) % prime


def _lagrange_coefficient_at(
    x: int, evaluation: int, points: Sequence[int], *, prime: int
) -> int:
    numerator = 1
    denominator = 1
    for other in points:
        if other == x:
            continue
        numerator = (numerator * (evaluation - other)) % prime
        denominator = (denominator * (x - other)) % prime
    return (numerator * pow(denominator, -1, prime)) % prime


def reconstruct_consistent_vector(
    shares: Sequence[tuple[int, np.ndarray]],
    *,
    threshold: int,
    prime: int = PRIME,
) -> np.ndarray:
    """Reconstruct only if every share lies on the same degree-<threshold curve."""
    if not 1 <= threshold <= len(shares):
        raise ValueError("too few shares for the reconstruction threshold")
    points = [point for point, _ in shares]
    if len(set(points)) != len(points) or any(
        point <= 0 or point >= prime for point in points
    ):
        raise ValueError("share points must be distinct nonzero field elements")
    dimension = np.asarray(shares[0][1]).shape
    if any(np.asarray(share).shape != dimension for _, share in shares):
        raise ValueError("share vectors have different dimensions")
    if any(
        not np.issubdtype(np.asarray(share).dtype, np.integer)
        or np.any(np.asarray(share) < 0)
        or np.any(np.asarray(share) >= prime)
        for _, share in shares
    ):
        raise ValueError("share is not a canonical field element")

    basis = shares[:threshold]
    basis_points = points[:threshold]
    for point, actual in shares[threshold:]:
        expected = np.zeros_like(np.asarray(actual, dtype=np.int64))
        for base_point, base_share in basis:
            coefficient = _lagrange_coefficient_at(
                base_point, point, basis_points, prime=prime
            )
            term = np.asarray(base_share, dtype=np.int64) * coefficient % prime
            expected = (expected + term) % prime
        if not np.array_equal(expected, actual):
            raise ValueError("opening shares are not polynomial-consistent")
    return reconstruct_vector(basis, prime=prime)


def reconstruct_vector(
    shares: Sequence[tuple[int, np.ndarray]], *, prime: int = PRIME
) -> np.ndarray:
    """Reconstruct a vector from (evaluation point, share) pairs."""
    if not shares:
        raise ValueError("at least one share is required")
    points = [point for point, _ in shares]
    result = np.zeros_like(_as_field(shares[0][1], prime))
    for point, share in shares:
        coefficient = lagrange_coefficient_at_zero(point, points, prime=prime)
        # Both factors are below PRIME, so their product fits in signed int64.
        term = (_as_field(share, prime) * coefficient) % prime
        result = (result + term) % prime
    return result


def decode_signed(values: np.ndarray, *, prime: int = PRIME) -> np.ndarray:
    """Map field residues back to their centered signed representatives."""
    residues = _as_field(values, prime)
    return np.where(residues > prime // 2, residues - prime, residues).astype(
        np.int64, copy=False
    )
