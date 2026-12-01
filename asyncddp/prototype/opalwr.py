"""Python reference arithmetic for OPA's LWR masks and a modular codec.

This implements Construction 1 of https://arxiv.org/abs/2410.22303v3.
The matrix stores A-transpose: one row per output coordinate. It uses
Python integers and OS randomness, without unsigned machine-word overflow.

The codec follows the +1 offset in OPA's correctness derivation, with a
fixed input-count bound and an explicitly separate application modulus.
Coordinate-wise prime-field seed sharing is provided separately by
``opalwr_sharing``; encrypted, signed delivery is separate in
``opalwr_transport``. These arithmetic modules implement neither the active
variant's second mask nor input-validation proofs. No cryptographic security
level is claimed. Python integer operations are variable-time. Sharing
uses the same seed modulus, validated as a suitable prime field.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
import secrets


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _moduli(seed_modulus: int, mask_modulus: int) -> tuple[int, int]:
    q = _integer(seed_modulus, "seed modulus")
    p = _integer(mask_modulus, "mask modulus")
    if not 2 <= p < q:
        raise ValueError("moduli must satisfy 2 <= mask modulus < seed modulus")
    return q, p


@dataclass(frozen=True, slots=True)
class LWRCodec:
    """Preserve a signed-input sum modulo M despite the bounded LWR carry.

    M is ``application_modulus``, p is ``mask_modulus``, N_max is
    ``max_inputs``, and B is ``padding_range``. Spacing is fixed at N_max*B
    before uploads, and p must equal M*spacing. Wrapping at this boundary
    removes the extra integer lift of the modular sum before it is opened.
    This codec property alone is not a complete OPA simulation proof.

    Explicit padding is for arithmetic tests/teaching, not a production
    caller's choice. The default uses fresh OS-backed randomness. This is
    the checked reference codec, not the full active OPA implementation.
    """

    application_modulus: int
    mask_modulus: int
    max_inputs: int
    padding_range: int

    def __post_init__(self) -> None:
        for field in ("application_modulus", "mask_modulus", "max_inputs", "padding_range"):
            object.__setattr__(self, field, _integer(getattr(self, field), field))
        if self.application_modulus < 2:
            raise ValueError("application modulus M must be at least 2")
        if self.max_inputs < 1 or self.padding_range < 1:
            raise ValueError("maximum input count and padding range must be positive")
        if self.mask_modulus != self.required_mask_modulus:
            raise ValueError(
                f"mask modulus p must equal {self.required_mask_modulus} "
                "(M * N_max * B) so the opened encoding hides extra full turns"
            )

    @property
    def spacing(self) -> int:
        return self.max_inputs * self.padding_range

    @property
    def required_mask_modulus(self) -> int:
        return self.spacing * self.application_modulus

    @property
    def minimum_mask_modulus(self) -> int:
        """Legacy property name; only this exact modulus is accepted."""
        return self.required_mask_modulus

    def encode(
        self, values: Sequence[int], *, padding: Sequence[int] | None = None,
    ) -> tuple[int, ...]:
        """Encode signed integers as (Delta*(u mod M) + eta + 1) mod p."""
        integers = tuple(_integer(value, "input coordinate") for value in values)
        if not integers:
            raise ValueError("input vector must be nonempty")
        if padding is None:
            pads = tuple(secrets.randbelow(self.padding_range) for _ in integers)
        else:
            pads = tuple(_integer(value, "padding coordinate") for value in padding)
            if len(pads) != len(integers):
                raise ValueError("padding and input vectors must have the same dimension")
            if any(not 0 <= value < self.padding_range for value in pads):
                raise ValueError("padding coordinates must lie in [0, B)")
        return tuple(
            (self.spacing * (value % self.application_modulus) + pad + 1)
            % self.mask_modulus
            for value, pad in zip(integers, pads)
        )

    def decode(self, opened: Sequence[int], *, input_count: int) -> tuple[int, ...]:
        """Decode an already opened encoded aggregate to residues modulo M.

        Count validation covers client AND protected noise inputs. Invalid
        opened values are rejected as arithmetic errors, not treated as an
        uncharged protocol abort: this class performs no release control.
        """
        count = _integer(input_count, "input count")
        if not 1 <= count <= self.max_inputs:
            raise ValueError("input count must lie in [1, N_max]")
        integers = tuple(_integer(value, "opened coordinate") for value in opened)
        if not integers:
            raise ValueError("opened vector must be nonempty")
        decoded = []
        for value in integers:
            if not 0 <= value < self.mask_modulus:
                raise ValueError("opened coordinate must be a canonical residue in [0, p)")
            # Subtract modulo p BEFORE division. In particular W=0 is valid
            # at the top of the last encoding bin; rejecting it loses sums.
            residue, remainder_minus_one = divmod(
                (value - 1) % self.mask_modulus, self.spacing
            )
            if remainder_minus_one + 1 > count * self.padding_range:
                raise ValueError("opened coordinate is outside the configured codec range")
            decoded.append(residue)
        return tuple(decoded)


@dataclass(frozen=True, slots=True)
class LWRMaskGenerator:
    """An explicit public matrix and the two moduli for seed expansion.

    ``seed_modulus`` is OPA's q, not the client's Poisson sampling rate.
    ``mask_modulus`` is OPA's p. All parties in one instance use the same
    matrix and moduli. They each sample a separate private seed.
    Construction validates arithmetic inputs, not primality or LWR hardness.
    The explicit matrix is a reference representation, not a memory-optimized
    implementation for large models.
    """

    seed_modulus: int
    mask_modulus: int
    matrix: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        q, p = _moduli(self.seed_modulus, self.mask_modulus)
        rows = tuple(
            tuple(_integer(value, "matrix entry") for value in row)
            for row in self.matrix
        )
        if not rows or not rows[0]:
            raise ValueError("public matrix must have nonempty rows and columns")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("public matrix rows must have equal length")
        if any(not 0 <= value < q for row in rows for value in row):
            raise ValueError("matrix entries must be canonical seed-modulus residues")
        object.__setattr__(self, "seed_modulus", q)
        object.__setattr__(self, "mask_modulus", p)
        object.__setattr__(self, "matrix", rows)

    @classmethod
    def sample_public_matrix(
        cls,
        *,
        seed_modulus: int,
        mask_modulus: int,
        seed_dimension: int,
        output_dimension: int,
    ) -> LWRMaskGenerator:
        """Sample the public matrix uniformly, using OS-backed randomness."""
        q, p = _moduli(seed_modulus, mask_modulus)
        width = _integer(seed_dimension, "seed dimension")
        height = _integer(output_dimension, "output dimension")
        if width < 1 or height < 1:
            raise ValueError("seed and output dimensions must be positive")
        matrix = tuple(
            tuple(secrets.randbelow(q) for _ in range(width))
            for _ in range(height)
        )
        return cls(q, p, matrix)

    @property
    def seed_dimension(self) -> int:
        return len(self.matrix[0])

    @property
    def output_dimension(self) -> int:
        return len(self.matrix)

    def _seed(self, values: Sequence[int]) -> tuple[int, ...]:
        seed = tuple(_integer(value, "seed entry") for value in values)
        if len(seed) != self.seed_dimension:
            raise ValueError("seed length must equal the public matrix width")
        if any(not 0 <= value < self.seed_modulus for value in seed):
            raise ValueError("seed entries must be canonical seed-modulus residues")
        return seed

    def sample_seed(self) -> tuple[int, ...]:
        """Sample one private seed uniformly modulo the seed modulus."""
        return tuple(
            secrets.randbelow(self.seed_modulus)
            for _ in range(self.seed_dimension)
        )

    def expand(self, seed: Sequence[int]) -> tuple[int, ...]:
        """Return floor(p * ((A-transpose * seed) mod q) / q).

        Reduce each dot product modulo q *before* scaling and flooring.
        The returned mask has one entry in [0, p) per matrix row.
        """
        canonical_seed = self._seed(seed)
        q, p = self.seed_modulus, self.mask_modulus
        mask = []
        for row in self.matrix:
            dot_product = sum(a * s for a, s in zip(row, canonical_seed))
            residue = dot_product % q
            mask.append((p * residue) // q)
        return tuple(mask)

    def sum_seeds(self, seeds: Iterable[Sequence[int]]) -> tuple[int, ...]:
        """Add private seeds componentwise modulo q for arithmetic checks.

        The opening protocol will reconstruct this sum from threshold
        shares; individual client seeds must never be sent to the server.
        """
        total = [0] * self.seed_dimension
        count = 0
        for values in seeds:
            seed = self._seed(values)
            total = [
                (a + b) % self.seed_modulus for a, b in zip(total, seed)
            ]
            count += 1
        if count == 0:
            raise ValueError("at least one seed is required")
        return tuple(total)
