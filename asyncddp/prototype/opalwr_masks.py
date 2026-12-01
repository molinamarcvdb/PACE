"""OPA's independently seeded hash mask, in exact reference arithmetic.

SHAKE-256 with domain separation and rejection sampling instantiates H as a
deterministic vector expansion. OPA models H as a programmable random oracle
in its active-server proof; implementing this function is not that proof.
The scalar seed lies in the sharing field q. In particular q<2**64 does not
provide a 128-bit secret space, whatever the SHAKE output length is.
"""

from dataclasses import dataclass
import hashlib
import secrets
import struct

from .opalwr import _integer, _moduli


@dataclass(frozen=True, slots=True)
class HashMaskGenerator:
    seed_modulus: int
    mask_modulus: int
    output_dimension: int

    def __post_init__(self) -> None:
        q, p = _moduli(self.seed_modulus, self.mask_modulus)
        dimension = _integer(self.output_dimension, "hash-mask dimension")
        if not q < 1 << 64 or not 1 <= dimension < 1 << 64:
            raise ValueError("hash-mask reference parameters must fit uint64 with positive dimension")
        object.__setattr__(self, "seed_modulus", q)
        object.__setattr__(self, "mask_modulus", p)
        object.__setattr__(self, "output_dimension", dimension)

    def sample_seed(self) -> int:
        return secrets.randbelow(self.seed_modulus)

    def expand(self, seed: int) -> tuple[int, ...]:
        seed = _integer(seed, "hash-mask seed")
        if not 0 <= seed < self.seed_modulus:
            raise ValueError("hash-mask seed must be a canonical sharing-field residue")
        prefix = b"pace-opalwr-hash-mask-shake256-v1" + struct.pack(
            ">4Q", self.seed_modulus, self.mask_modulus, self.output_dimension, seed,
        )
        bits = (self.mask_modulus - 1).bit_length()
        width, bit_mask = (bits + 7) // 8, (1 << bits) - 1
        values = []
        for coordinate in range(self.output_dimension):
            attempt = 0
            while True:
                block = hashlib.shake_256(prefix + struct.pack(">QQ", coordinate, attempt)).digest(width)
                candidate = int.from_bytes(block, "big") & bit_mask
                if candidate < self.mask_modulus:
                    values.append(candidate)
                    break
                attempt += 1
        return tuple(values)
