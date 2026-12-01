"""Coordinate-wise Shamir sharing of OPALWR seeds in the generator's field.

This is exact, variable-time reference arithmetic, not OPA's full active
protocol or packed sharing. Private seed shares are local teaching objects,
not server-facing plaintext messages. Recipient encryption, collection
labels, signatures, accepted-input validation, and PACE's charge-before-
opening gate belong to the later protocol integration.

The generator fixes both the field q and seed length k. The sharing setup
checks primality for q < 2**64; larger moduli need another validated field
setup. No LWR parameter security estimate is implied by a prime-field check.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import secrets

from .opalwr import LWRMaskGenerator, _integer


@lru_cache(maxsize=128)
def _prime_under_64_bits(q: int) -> bool:
    """Deterministic Miller--Rabin for this explicitly bounded field setup.

    The first twelve prime bases suffice below 2**64, since the first
    common strong pseudoprime is larger (Sorenson--Webster, Theorem 1.1):
    https://arxiv.org/html/1509.00864v1#S1
    Do not silently extend the supported range using these same witnesses.
    """
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if not 2 <= q < 1 << 64:
        return False
    if q in bases:
        return True
    if any(q % base == 0 for base in bases):
        return False
    exponent, powers = q - 1, 0
    while exponent % 2 == 0:
        exponent //= 2
        powers += 1
    for base in bases:
        value = pow(base, exponent, q)
        if value in (1, q - 1):
            continue
        for _ in range(powers - 1):
            value = value * value % q
            if value == q - 1:
                break
        else:
            return False
    return True


@dataclass(frozen=True, slots=True)
class SeedShare:
    """One recipient point and its k canonical residues, with field metadata.

    Metadata checks prevent accidental field/point mixing. This object is
    not authenticated and has no input identity or collection label.
    """

    seed_modulus: int
    point: int
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        q = _integer(self.seed_modulus, "share field modulus")
        point = _integer(self.point, "share evaluation point")
        values = tuple(_integer(value, "share coordinate") for value in self.values)
        if q < 2 or not 1 <= point < q:
            raise ValueError("share point must be a nonzero field element")
        if not values or any(not 0 <= value < q for value in values):
            raise ValueError("share coordinates must be nonempty canonical field residues")
        object.__setattr__(self, "seed_modulus", q)
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "values", values)


def _interpolate(
    shares: Sequence[SeedShare], evaluation: int, q: int,
) -> tuple[int, ...]:
    """Evaluate the degree-<len(shares) interpolant, using Python integers."""
    weights = []
    for share in shares:
        numerator = denominator = 1
        for other in shares:
            if other.point != share.point:
                numerator = numerator * (evaluation - other.point) % q
                denominator = denominator * (share.point - other.point) % q
        weights.append(numerator * pow(denominator, -1, q) % q)
    return tuple(
        sum(weight * share.values[coordinate] for weight, share in zip(weights, shares)) % q
        for coordinate in range(len(shares[0].values))
    )


@dataclass(frozen=True, slots=True)
class PrimeFieldSharing:
    """Coordinate-wise Shamir sharing for one fixed prime field and width.

    The points are public recipient indices 1..committee_size, with
    1 <= threshold <= committee_size < q. Random polynomials have degree
    at most threshold-1, independently for every input and seed coordinate.
    Every nonconstant coefficient is uniform in F_q, including zero.

    Fewer than threshold shares reveal no seed through Shamir sharing alone.
    threshold=1 is allowed for arithmetic tests, but has no such secrecy.
    This statement is not a full-view OPALWR security claim.
    """

    seed_modulus: int
    secret_dimension: int
    threshold: int
    committee_size: int

    def __post_init__(self) -> None:
        threshold = _integer(self.threshold, "reconstruction threshold")
        size = _integer(self.committee_size, "committee size")
        q = _integer(self.seed_modulus, "sharing field modulus")
        dimension = _integer(self.secret_dimension, "shared secret dimension")
        if q >= 1 << 64:
            raise ValueError("seed sharing supports a validated prime q below 2**64")
        if not _prime_under_64_bits(q):
            raise ValueError("the generator's seed modulus q must be prime for seed sharing")
        if not 1 <= threshold <= size < q:
            raise ValueError("require 1 <= threshold <= committee_size < q")
        if dimension < 1:
            raise ValueError("shared secret dimension must be positive")
        object.__setattr__(self, "seed_modulus", q)
        object.__setattr__(self, "secret_dimension", dimension)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "committee_size", size)

    def split(self, seed: Sequence[int]) -> tuple[SeedShare, ...]:
        """Draw fresh OS-backed coefficients and return one k-vector per recipient.

        These private shares must later travel through recipient-encrypted
        transport. They must not be handed to the real server in plaintext.
        """
        canonical = tuple(_integer(value, "shared secret coordinate") for value in seed)
        q = self.seed_modulus
        if len(canonical) != self.secret_dimension or any(not 0 <= value < q for value in canonical):
            raise ValueError("shared secret must have the configured width and canonical field residues")
        coefficients = [canonical]
        coefficients.extend(
            tuple(secrets.randbelow(q) for _ in canonical)
            for _ in range(self.threshold - 1)
        )
        shares = []
        for point in range(1, self.committee_size + 1):
            values = [0] * len(canonical)
            for coefficient in reversed(coefficients):
                values = [(value * point + term) % q
                          for value, term in zip(values, coefficient)]
            shares.append(SeedShare(q, point, tuple(values)))
        return tuple(shares)

    def _checked_share(self, share: SeedShare) -> SeedShare:
        if not isinstance(share, SeedShare):
            raise TypeError("provide SeedShare objects, not raw share arrays")
        if share.seed_modulus != self.seed_modulus:
            raise ValueError("share field differs from the generator's seed modulus q")
        if not 1 <= share.point <= self.committee_size:
            raise ValueError("share point is not a configured recipient")
        if len(share.values) != self.secret_dimension:
            raise ValueError("share dimension differs from the configured secret width")
        return share

    def aggregate(self, shares: Iterable[SeedShare]) -> SeedShare:
        """Add one recipient's shares for an externally approved input set.

        Every supplied share must be for this same recipient and field.
        Input identities, deduplication, and agreement on that input set
        are not checked by this arithmetic method; certification supplies
        them when this module is integrated with PACE.
        """
        batch = tuple(self._checked_share(share) for share in shares)
        if not batch:
            raise ValueError("at least one input share is required")
        point = batch[0].point
        if any(share.point != point for share in batch):
            raise ValueError("aggregate only shares for the same recipient point")
        q = self.seed_modulus
        values = tuple(sum(share.values[j] for share in batch) % q
                       for j in range(self.secret_dimension))
        return SeedShare(q, point, values)

    def reconstruct(self, shares: Iterable[SeedShare]) -> tuple[int, ...]:
        """Reconstruct from >=threshold distinct points, checking all extras.

        Exactly threshold points always fit some degree-<threshold
        polynomial. Extra points check polynomial consistency, not input
        authenticity or dealer correctness. Coherent false shares can
        still pass; this is not VSS, Byzantine correction, or a release gate.
        It can also reconstruct a single seed if given that seed's shares;
        only the later protocol restricts opening to approved aggregate shares.
        A failure here does not authorize refunding an already opened charge.
        """
        batch = tuple(self._checked_share(share) for share in shares)
        if len(batch) < self.threshold:
            raise ValueError("too few shares for the reconstruction threshold")
        if len({share.point for share in batch}) != len(batch):
            raise ValueError("reconstruction points must be distinct")
        ordered = sorted(batch, key=lambda share: share.point)
        basis = ordered[:self.threshold]
        q = self.seed_modulus
        for share in ordered[self.threshold:]:
            if _interpolate(basis, share.point, q) != share.values:
                raise ValueError("seed shares are not polynomial-consistent")
        return _interpolate(basis, 0, q)


@dataclass(frozen=True, slots=True)
class LWRSeedSharing:
    """Share exactly the generator's k seed coordinates in its prime field.

    PrimeFieldSharing also serves the independent hash-mask secret and the
    combined opening columns. This wrapper prevents accidental changes to
    the LWR seed field or width while retaining the existing interface.
    """

    generator: LWRMaskGenerator
    threshold: int
    committee_size: int
    _field: PrimeFieldSharing = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.generator, LWRMaskGenerator):
            raise TypeError("seed sharing requires an LWRMaskGenerator")
        sharing = PrimeFieldSharing(self.generator.seed_modulus, self.generator.seed_dimension,
                                    self.threshold, self.committee_size)
        object.__setattr__(self, "threshold", sharing.threshold)
        object.__setattr__(self, "committee_size", sharing.committee_size)
        object.__setattr__(self, "_field", sharing)

    def split(self, seed: Sequence[int]) -> tuple[SeedShare, ...]:
        return self._field.split(self.generator._seed(seed))

    def aggregate(self, shares: Iterable[SeedShare]) -> SeedShare:
        return self._field.aggregate(shares)

    def reconstruct(self, shares: Iterable[SeedShare]) -> tuple[int, ...]:
        return self._field.reconstruct(shares)
