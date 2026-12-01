"""Laboratory KTX commitments linking proved shares to recipient openings.

This extends the arithmetic slice, NOT the live committee admission path.
The test key has no approved SIS binding strength. SHAKE consistency and
OPA-compatible joint extraction/simulation are still excluded.

The commitment is the standard binary KTX relation C = D*b + B*r mod Q.
See Libert et al., https://eprint.iacr.org/2018/716.pdf, Section 2.1.
Matrices must be generated and pinned independently of an untrusted sender.
"""

import hashlib
import json
import secrets
from dataclasses import dataclass

from .opalwr import _integer
from .opalwr_input_relation import (
    BoundedVariable,
    InputStatement,
    InputWitness,
    LinearEquation,
    RelationViolation,
    _Builder,
    arithmetic_assignment,
    check_private_relation,
    compile_arithmetic_slice,
)
from .opalwr_sharing import _prime_under_64_bits

BOUND_SCOPE = "OPALWR arithmetic plus share commitments; NOT accepted-input validity"
MISSING_BOUND_CONSTRAINTS = (
    "SHAKE256/rejection-sampling output linked to the second-mask seed",
    "approved commitment/LWR/proof parameters and authenticated key generation",
    "joint extraction/simulation required by the active OPA reduction",
)


def _bits(values, length, name):
    result = tuple(values)
    if len(result) != length or any(
        type(b) is not int or b not in (0, 1) for b in result
    ):
        raise RelationViolation(f"{name}: expected fixed-length binary opening")
    return result


@dataclass(frozen=True, slots=True)
class ShareCommitmentKey:
    """Pinned, experimental KTX matrices. A digest is not key authentication.

    Q is separate from the LWR field q, masked modulus p and proof modulus.
    The random matrix construction has a leftover-hash hiding bound; it is
    NOT a binding-security estimate. These bounded dimensions are for tests.
    """

    modulus: int
    share_modulus: int
    share_width: int
    message_matrix: tuple[tuple[int, ...], ...]
    randomness_matrix: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        Q = _integer(self.modulus, "commitment modulus")
        q = _integer(self.share_modulus, "share modulus")
        width = _integer(self.share_width, "share width")
        if not _prime_under_64_bits(Q) or not 2 <= q < 1 << 64:
            raise ValueError(
                "commitment modulus must be prime and share modulus fit uint64"
            )
        if not 1 <= width <= 64:
            raise ValueError("laboratory share width must be between 1 and 64")
        D = tuple(
            tuple(_integer(a, "commitment coefficient") for a in row)
            for row in self.message_matrix
        )
        B = tuple(
            tuple(_integer(a, "commitment coefficient") for a in row)
            for row in self.randomness_matrix
        )
        message_bits = width * (q - 1).bit_length()
        if not 1 <= len(D) <= 8 or len(B) != len(D):
            raise ValueError("laboratory commitment must have 1..8 matching rows")
        if not B or not 1 <= len(B[0]) <= 256:
            raise ValueError("laboratory opening must have 1..256 bits")
        if any(len(row) != message_bits for row in D) or any(
            len(row) != len(B[0]) for row in B
        ):
            raise ValueError(
                "commitment matrix dimensions differ from the share encoding"
            )
        if any(not 0 <= a < Q for matrix in (D, B) for row in matrix for a in row):
            raise ValueError("commitment coefficients must be canonical modulo Q")
        object.__setattr__(self, "modulus", Q)
        object.__setattr__(self, "share_modulus", q)
        object.__setattr__(self, "share_width", width)
        object.__setattr__(self, "message_matrix", D)
        object.__setattr__(self, "randomness_matrix", B)

    @property
    def bit_width(self):
        return (self.share_modulus - 1).bit_length()

    @property
    def opening_bits(self):
        return len(self.randomness_matrix[0])

    def public_data(self):
        return {
            "scheme": "KTX-binary-laboratory-v1",
            "Q": self.modulus,
            "share_modulus": self.share_modulus,
            "share_width": self.share_width,
            "message_matrix": self.message_matrix,
            "randomness_matrix": self.randomness_matrix,
            "approved_binding_security": False,
        }

    def public_digest(self):
        return hashlib.sha256(
            b"pace-share-commitment-key-v1\x00"
            + json.dumps(
                self.public_data(), sort_keys=True, separators=(",", ":")
            ).encode()
        ).digest()

    def hiding_log2_bound(self):
        """log2 TV upper bound, averaged over uniform setup, NOT binding bits.

        Leftover hashing: TV <= 1/2 sqrt(Q**rows / 2**opening_bits).
        This applies to fresh independent uniform binary openings and a
        uniformly sampled B. It does not certify an arbitrary fixed key.
        """
        import math

        return min(
            0.0,
            -1
            + (len(self.message_matrix) * math.log2(self.modulus) - self.opening_bits)
            / 2,
        )

    def share_bits(self, shares):
        values = tuple(_integer(s, "private recipient share") for s in shares)
        if len(values) != self.share_width or any(
            not 0 <= s < self.share_modulus for s in values
        ):
            raise RelationViolation(
                "recipient shares: wrong width or noncanonical residue"
            )
        return tuple((s >> bit) & 1 for s in values for bit in range(self.bit_width))

    def commit(self, shares, opening):
        bits = self.share_bits(shares)
        randomness = _bits(opening, self.opening_bits, "commitment randomness")
        return tuple(
            (
                sum(a * b for a, b in zip(d, bits))
                + sum(a * b for a, b in zip(row, randomness))
            )
            % self.modulus
            for d, row in zip(self.message_matrix, self.randomness_matrix)
        )

    def check_opening(self, commitment, shares, opening):
        expected = self.commit(shares, opening)
        if tuple(commitment) != expected:
            raise RelationViolation("recipient commitment opening mismatch")

    @classmethod
    def generate(
        cls, share_modulus, share_width, *, modulus=65537, rows=2, opening_bits=128
    ):
        """Uniform independent matrices from OS randomness, for the lab only."""
        # Validate public dimensions before allocating or sampling.
        if (
            type(rows) is not int
            or not 1 <= rows <= 8
            or type(opening_bits) is not int
            or not 1 <= opening_bits <= 256
        ):
            raise ValueError("invalid laboratory commitment dimensions")
        q, width = (
            _integer(share_modulus, "share modulus"),
            _integer(share_width, "share width"),
        )
        if (
            not 2 <= q < 1 << 64
            or not 1 <= width <= 64
            or not _prime_under_64_bits(modulus)
        ):
            raise ValueError("invalid laboratory commitment fields/width")
        matrix = lambda n: tuple(
            tuple(secrets.randbelow(modulus) for _ in range(n)) for _ in range(rows)
        )
        return cls(
            modulus,
            q,
            width,
            matrix(width * (q - 1).bit_length()),
            matrix(opening_bits),
        )


@dataclass(frozen=True, slots=True)
class ShareBoundStatement:
    input: InputStatement
    key: ShareCommitmentKey
    commitments: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if not isinstance(self.input, InputStatement) or not isinstance(
            self.key, ShareCommitmentKey
        ):
            raise TypeError("provide checked input statement and commitment key")
        setup = self.input.setup
        if (
            self.key.share_modulus != setup.generator.seed_modulus
            or self.key.share_width != setup.generator.seed_dimension + 1
        ):
            raise ValueError("commitment key must encode both seed-share families")
        commitments = tuple(
            tuple(_integer(c, "public commitment") for c in row)
            for row in self.commitments
        )
        if len(commitments) != setup.committee_size or any(
            len(row) != len(self.key.message_matrix)
            or any(not 0 <= c < self.key.modulus for c in row)
            for row in commitments
        ):
            raise ValueError(
                "public commitments must be canonical and in recipient order"
            )
        object.__setattr__(self, "commitments", commitments)

    def public_digest(self):
        return hashlib.sha256(
            b"pace-share-bound-statement-v1\x00"
            + self.input.public_digest()
            + self.key.public_digest()
            + json.dumps(self.commitments, separators=(",", ":")).encode()
        ).digest()


@dataclass(frozen=True, slots=True, repr=False)
class ShareBoundWitness:
    input: InputWitness
    openings: tuple[tuple[int, ...], ...]

    def __repr__(self):
        return "<ShareBoundWitness: private prover data>"


def bind_private_shares(statement, witness, key):
    """Fresh independent commitment randomness, without re-sharing the seeds."""
    check_private_relation(statement, witness)
    if (
        key.share_modulus != statement.setup.generator.seed_modulus
        or key.share_width != statement.setup.generator.seed_dimension + 1
    ):
        raise ValueError("commitment key differs from both seed-share families")
    openings = tuple(
        tuple(secrets.randbits(1) for _ in range(key.opening_bits))
        for _ in witness.recipient_shares
    )
    public = ShareBoundStatement(
        statement,
        key,
        tuple(key.commit(s, r) for s, r in zip(witness.recipient_shares, openings)),
    )
    private = ShareBoundWitness(witness, openings)
    check_private_bound_relation(public, private)
    return public, private


def check_private_bound_relation(statement, witness):
    """Local full predicate; not a public proof verifier or admission check."""
    if not isinstance(statement, ShareBoundStatement) or not isinstance(
        witness, ShareBoundWitness
    ):
        raise TypeError("provide share-bound public/private data")
    check_private_relation(statement.input, witness.input)
    if len(witness.openings) != statement.input.setup.committee_size:
        raise RelationViolation("wrong recipient-opening count")
    for commitment, shares, opening in zip(
        statement.commitments, witness.input.recipient_shares, witness.openings
    ):
        statement.key.check_opening(commitment, shares, opening)


def compile_share_bound_slice(statement):
    """Add KTX rows using the SAME binary share columns as the Shamir rows.

    Each binary opening bit has an unused binary companion. One positive
    sum equation per recipient forces all these polynomial coefficients to
    be scalars (no nonconstant terms). Pairwise complementation is not needed
    for opening validity: the useful columns are independently binary.
    The honest encoder chooses the companions as 1-r to satisfy that sum.
    """
    base = compile_arithmetic_slice(statement.input)
    builder = _Builder()
    builder.variables = list(base.variables)
    builder.rows = list(base.equations)
    builder.columns = base.columns
    shares = {v.name: v for v in base.variables}
    key = statement.key
    for point, commitments in enumerate(statement.commitments, 1):
        opening = []
        # Avoid one range row per bit, keeping the scalar embedding manageable.
        first = builder.columns
        for bit in range(key.opening_bits):
            v = BoundedVariable(f"opening:{point}:{bit}", 1, builder.columns, 1)
            builder.variables.append(v)
            builder.columns += 2
            opening.append(v)
        builder.rows.append(
            LinearEquation(
                f"opening_scalars:{point}",
                tuple((j, 1) for j in range(first, builder.columns)),
                key.opening_bits,
                key.opening_bits,
            )
        )
        for row, (d, b, commitment) in enumerate(
            zip(key.message_matrix, key.randomness_matrix, commitments)
        ):
            terms = []
            for coordinate in range(key.share_width):
                variable = shares[f"share:{point}:{coordinate}"]
                terms.extend(
                    (variable.offset + bit, d[coordinate * key.bit_width + bit])
                    for bit in range(key.bit_width)
                )
            terms.extend((v.offset, a) for v, a in zip(opening, b))
            maximum = sum(a for _, a in terms)
            quotient = builder.variable(
                f"commitment_quotient:{point}:{row}", maximum // key.modulus
            )
            terms.extend(
                (quotient.offset + bit, -key.modulus * (1 << bit))
                for bit in range(quotient.bit_width)
            )
            builder.rows.append(
                LinearEquation(
                    f"commitment:{point}:{row}",
                    tuple((j, a) for j, a in terms if a),
                    commitment,
                    key.modulus - 1,
                )
            )
    # Apply exactly the existing laboratory allocation and row limits.
    from .opalwr_input_relation import MAX_BINARY_COLUMNS

    if builder.columns > MAX_BINARY_COLUMNS:
        raise ValueError("share-bound slice exceeds the laboratory binary-column limit")
    return builder.finish().with_statement_binding(statement.public_digest())


def share_bound_assignment(statement, witness):
    check_private_bound_relation(statement, witness)
    values = arithmetic_assignment(statement.input, witness.input)
    for point, (shares, opening) in enumerate(
        zip(witness.input.recipient_shares, witness.openings), 1
    ):
        values.update({f"opening:{point}:{bit}": r for bit, r in enumerate(opening)})
        bits = statement.key.share_bits(shares)
        for row, (d, b) in enumerate(
            zip(statement.key.message_matrix, statement.key.randomness_matrix)
        ):
            total = sum(a * bit for a, bit in zip(d, bits)) + sum(
                a * r for a, r in zip(b, opening)
            )
            values[f"commitment_quotient:{point}:{row}"] = (
                total // statement.key.modulus
            )
    return values
