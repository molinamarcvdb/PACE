"""Exact private-witness checks and a LaZer arithmetic-slice compiler.

This laboratory module does not admit uploads. The private checker includes
the current SHAKE mask; the binary linear proof slice does NOT prove SHAKE
or link its private share values to encrypted recipient deliveries. Its
result must never be treated as a complete OPA accepted-input proof.

All arithmetic uses Python integers. The proof-ring modulus is distinct
from both OPA moduli and is chosen to exclude wraparound in every equation.
"""

import hashlib
import json
import secrets
from dataclasses import dataclass, replace

from .opalwr import LWRCodec, LWRMaskGenerator, _integer
from .opalwr_masks import HashMaskGenerator
from .opalwr_sharing import PrimeFieldSharing

ARITHMETIC_SCOPE = (
    "OPALWR floor/codec/Shamir arithmetic slice; NOT accepted-input validity"
)
MISSING_PROOF_CONSTRAINTS = (
    "SHAKE256/rejection-sampling output linked to the second-mask seed",
    "hiding share commitments and their openings inside recipient envelopes",
    "joint extraction/simulation required by the active OPA reduction",
)
MAX_BINARY_COLUMNS = 4096
MAX_LINEAR_ROWS = 1024
MAX_DENSE_CELLS = 250_000


class RelationViolation(ValueError):
    """A local private witness fails a named consistency check."""


def _fixed_bytes(value: bytes, width: int, name: str) -> bytes:
    if not isinstance(value, bytes) or len(value) != width:
        raise ValueError(f"{name} must have {width} bytes")
    return value


@dataclass(frozen=True, slots=True)
class InputContext:
    """Public upload context; no sampling coin or private seed."""

    collection_label: bytes
    setup_digest: bytes
    sender_role: str
    sender_id: int
    upload_id: bytes
    metadata_digest: bytes

    def __post_init__(self):
        for name, width in (
            ("collection_label", 32),
            ("setup_digest", 32),
            ("upload_id", 16),
            ("metadata_digest", 32),
        ):
            _fixed_bytes(getattr(self, name), width, name)
        if self.sender_role not in ("client", "noise"):
            raise ValueError("sender role must be client or noise")
        sender_id = _integer(self.sender_id, "sender ID")
        if not 0 <= sender_id < 1 << 64:
            raise ValueError("sender ID must fit uint64")
        object.__setattr__(self, "sender_id", sender_id)

    def public_data(self) -> dict:
        return {
            "collection_label": self.collection_label.hex(),
            "setup_digest": self.setup_digest.hex(),
            "sender_role": self.sender_role,
            "sender_id": self.sender_id,
            "upload_id": self.upload_id.hex(),
            "metadata_digest": self.metadata_digest.hex(),
        }


@dataclass(frozen=True, slots=True)
class RelationSetup:
    generator: LWRMaskGenerator
    codec: LWRCodec
    threshold: int
    committee_size: int

    def __post_init__(self):
        if not isinstance(self.generator, LWRMaskGenerator) or not isinstance(
            self.codec, LWRCodec
        ):
            raise TypeError("provide the checked generator and codec")
        if self.generator.mask_modulus != self.codec.mask_modulus:
            raise ValueError("generator and codec must use the same p")
        sharing = PrimeFieldSharing(
            self.generator.seed_modulus,
            self.generator.seed_dimension + 1,
            self.threshold,
            self.committee_size,
        )
        object.__setattr__(self, "threshold", sharing.threshold)
        object.__setattr__(self, "committee_size", sharing.committee_size)
        if self.generator.output_dimension > 64 or self.generator.seed_dimension > 64:
            raise ValueError(
                "the scalar proof experiment supports at most 64 coordinates"
            )
        if self.committee_size > 64:
            raise ValueError(
                "the scalar proof experiment supports at most 64 recipients"
            )

    def public_data(self) -> dict:
        return {
            "q": self.generator.seed_modulus,
            "p": self.generator.mask_modulus,
            "matrix": [list(row) for row in self.generator.matrix],
            "M": self.codec.application_modulus,
            "B": self.codec.padding_range,
            "N_max": self.codec.max_inputs,
            "codec": "wrapped-modular-v2",
            "threshold": self.threshold,
            "committee_size": self.committee_size,
            "hash": "pace-opalwr-hash-mask-shake256-v1",
        }


@dataclass(frozen=True, slots=True)
class InputStatement:
    setup: RelationSetup
    context: InputContext
    masked_input: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.setup, RelationSetup) or not isinstance(
            self.context, InputContext
        ):
            raise TypeError("provide a checked setup and input context")
        values = tuple(_integer(x, "masked coordinate") for x in self.masked_input)
        if len(values) != self.setup.generator.output_dimension:
            raise ValueError("masked input has the wrong dimension")
        if any(not 0 <= x < self.setup.generator.mask_modulus for x in values):
            raise ValueError("masked input must have canonical residues modulo p")
        object.__setattr__(self, "masked_input", values)

    def public_digest(self) -> bytes:
        public = {
            "setup": self.setup.public_data(),
            "context": self.context.public_data(),
            "masked_input": self.masked_input,
            "scope": ARITHMETIC_SCOPE,
        }
        return hashlib.sha256(
            b"pace-opalwr-arithmetic-statement-v1\x00"
            + json.dumps(public, sort_keys=True, separators=(",", ":")).encode()
        ).digest()


@dataclass(frozen=True, slots=True, repr=False)
class InputWitness:
    """Private prover data. There is intentionally no wire/JSON serializer."""

    values: tuple[int, ...]
    padding: tuple[int, ...]
    lwr_seed: tuple[int, ...]
    hash_seed: int
    lwr_coefficients: tuple[tuple[int, ...], ...]
    hash_coefficients: tuple[int, ...]
    # Recipient order is points 1..m; each row contains k LWR shares then xi's share.
    recipient_shares: tuple[tuple[int, ...], ...]

    def __repr__(self):
        return "<InputWitness: private prover data>"


def _canonical(values, length: int, modulus: int, name: str) -> tuple[int, ...]:
    try:
        result = tuple(_integer(x, name) for x in values)
    except (TypeError, ValueError) as error:
        raise RelationViolation(f"{name}: invalid integer vector") from error
    if len(result) != length or any(not 0 <= x < modulus for x in result):
        raise RelationViolation(f"{name}: wrong length or noncanonical residue")
    return result


def _evaluations(
    setup: RelationSetup, seed, hash_seed, coefficients, hash_coefficients
):
    q = setup.generator.seed_modulus
    polynomials = tuple((s, *c) for s, c in zip(seed, coefficients)) + (
        (hash_seed, *hash_coefficients),
    )
    return tuple(
        tuple(
            sum(a * pow(point, degree, q) for degree, a in enumerate(poly)) % q
            for poly in polynomials
        )
        for point in range(1, setup.committee_size + 1)
    )


def check_private_relation(statement: InputStatement, witness: InputWitness) -> None:
    """Check the full concrete *local* relation, not signatures/envelopes/ZK.

    Success requires access to the private witness. It is not a public
    verifier and must not run on committee/server-visible secret inputs.
    Errors report the failed constraint, never the secret value.
    """
    if not isinstance(statement, InputStatement) or not isinstance(
        witness, InputWitness
    ):
        raise TypeError("provide an InputStatement and private InputWitness")
    setup, generator, codec = (
        statement.setup,
        statement.setup.generator,
        statement.setup.codec,
    )
    q, p = generator.seed_modulus, generator.mask_modulus
    width, dimension = generator.seed_dimension, generator.output_dimension
    values = _canonical(
        witness.values, dimension, codec.application_modulus, "input residues"
    )
    pads = _canonical(witness.padding, dimension, codec.padding_range, "padding")
    seed = _canonical(witness.lwr_seed, width, q, "LWR seed")
    xi = _canonical((witness.hash_seed,), 1, q, "hash seed")[0]
    if len(witness.lwr_coefficients) != width:
        raise RelationViolation("LWR polynomial count differs from seed width")
    coefficients = tuple(
        _canonical(row, setup.threshold - 1, q, "LWR polynomial coefficients")
        for row in witness.lwr_coefficients
    )
    hash_coefficients = _canonical(
        witness.hash_coefficients,
        setup.threshold - 1,
        q,
        "hash polynomial coefficients",
    )
    if len(witness.recipient_shares) != setup.committee_size:
        raise RelationViolation("recipient share count differs from committee size")
    shares = tuple(
        _canonical(row, width + 1, q, "recipient shares")
        for row in witness.recipient_shares
    )
    if shares != _evaluations(setup, seed, xi, coefficients, hash_coefficients):
        raise RelationViolation(
            "recipient shares do not evaluate the mask-seed polynomials"
        )
    encoded = codec.encode(values, padding=pads)
    first_mask = generator.expand(seed)
    second_mask = HashMaskGenerator(q, p, dimension).expand(xi)
    expected = tuple(
        (e + z + h) % p for e, z, h in zip(encoded, first_mask, second_mask)
    )
    if statement.masked_input != expected:
        raise RelationViolation(
            "masked input differs from codec plus the two exact masks"
        )


def prepare_private_input(
    setup: RelationSetup,
    context: InputContext,
    values,
    *,
    padding=None,
    lwr_seed=None,
    hash_seed=None,
    lwr_coefficients=None,
    hash_coefficients=None,
):
    """Create a laboratory witness without changing the live upload format.

    Explicit secrets/padding support deterministic arithmetic tests. The
    default samples fresh OS randomness. Signed application values are
    reduced modulo M, never clipped or truncated here.
    """
    generator, codec = setup.generator, setup.codec
    q, dimension, width = (
        generator.seed_modulus,
        generator.output_dimension,
        generator.seed_dimension,
    )
    canonical = tuple(
        _integer(x, "input coordinate") % codec.application_modulus for x in values
    )
    canonical = _canonical(
        canonical, dimension, codec.application_modulus, "input residues"
    )
    pads = (
        tuple(secrets.randbelow(codec.padding_range) for _ in range(dimension))
        if padding is None
        else tuple(padding)
    )
    seed = generator.sample_seed() if lwr_seed is None else tuple(lwr_seed)
    xi = secrets.randbelow(q) if hash_seed is None else hash_seed
    coefficients = (
        tuple(
            tuple(secrets.randbelow(q) for _ in range(setup.threshold - 1))
            for _ in range(width)
        )
        if lwr_coefficients is None
        else tuple(tuple(row) for row in lwr_coefficients)
    )
    hash_coeffs = (
        tuple(secrets.randbelow(q) for _ in range(setup.threshold - 1))
        if hash_coefficients is None
        else tuple(hash_coefficients)
    )
    # Validate all dimensions/ranges before evaluation or calls into the codec.
    seed = _canonical(seed, width, q, "LWR seed")
    xi = _canonical((xi,), 1, q, "hash seed")[0]
    pads = _canonical(pads, dimension, codec.padding_range, "padding")
    if len(coefficients) != width:
        raise RelationViolation("LWR polynomial count differs from seed width")
    coefficients = tuple(
        _canonical(row, setup.threshold - 1, q, "LWR polynomial coefficients")
        for row in coefficients
    )
    hash_coeffs = _canonical(
        hash_coeffs, setup.threshold - 1, q, "hash polynomial coefficients"
    )
    shares = _evaluations(setup, seed, xi, coefficients, hash_coeffs)
    witness = InputWitness(canonical, pads, seed, xi, coefficients, hash_coeffs, shares)
    masks = zip(
        codec.encode(canonical, padding=pads),
        generator.expand(seed),
        HashMaskGenerator(q, generator.mask_modulus, dimension).expand(xi),
    )
    statement = InputStatement(
        setup, context, tuple(sum(parts) % generator.mask_modulus for parts in masks)
    )
    check_private_relation(statement, witness)
    return statement, witness


@dataclass(frozen=True, slots=True)
class BoundedVariable:
    name: str
    maximum: int
    offset: int
    bit_width: int


@dataclass(frozen=True, slots=True)
class LinearEquation:
    name: str
    terms: tuple[tuple[int, int], ...]  # (binary column, signed integer coefficient)
    target: int
    target_absolute_bound: int


@dataclass(frozen=True, slots=True)
class PublicStatementBinding:
    """Lossless public digest bits, constrained as complete polynomials.

    These are public statement data, not secret witness material or a seed
    for LaZer's commitment matrices. At degree 64, four identity rows bind
    all 256 bits without enlarging the application's scalar modulus.
    """

    digest: bytes
    ring_degree: int = 64

    def __post_init__(self):
        _fixed_bytes(self.digest, 32, "public statement digest")
        if type(self.ring_degree) is not int or self.ring_degree not in (64, 128, 256):
            raise ValueError("statement binding requires ring degree 64, 128 or 256")

    @property
    def polynomials(self) -> tuple[tuple[int, ...], ...]:
        bits = tuple(
            (byte >> bit) & 1 for byte in self.digest for bit in range(7, -1, -1)
        )
        return tuple(
            bits[start:start + self.ring_degree]
            for start in range(0, len(bits), self.ring_degree)
        )

    @property
    def columns(self) -> int:
        return 256 // self.ring_degree

    def profile_data(self) -> dict:
        # The digest itself is a varying public target, never a profile parameter.
        return {
            "scheme": "sha256-public-binary-polynomials-v1",
            "ring_degree": self.ring_degree,
            "columns": self.columns,
        }


@dataclass(frozen=True, slots=True)
class BinaryArithmeticSystem:
    """Binary linear constraints; SHAKE and encrypted delivery are excluded.

    For each variable x in [0,U], binary expansions of x and U-x satisfy
    x+(U-x)=U. With constant public coefficients and a sufficiently large
    proof modulus this also forces every nonconstant polynomial coefficient
    to zero. This is a scalar, deliberately inefficient ring embedding.
    `columns` and `equations` describe that private arithmetic; `native_*`
    also include the separately fixed public statement polynomials.
    """

    variables: tuple[BoundedVariable, ...]
    equations: tuple[LinearEquation, ...]
    columns: int
    ring_degree: int = 64
    statement_binding: PublicStatementBinding | None = None

    @property
    def native_columns(self) -> int:
        extra = self.statement_binding.columns if self.statement_binding else 0
        return self.columns + extra

    @property
    def native_rows(self) -> int:
        extra = self.statement_binding.columns if self.statement_binding else 0
        return len(self.equations) + extra

    def with_statement_binding(self, digest: bytes):
        bound = replace(
            self, statement_binding=PublicStatementBinding(digest, self.ring_degree)
        )
        if (
            bound.native_columns > MAX_BINARY_COLUMNS
            or bound.native_rows > MAX_LINEAR_ROWS
            or bound.native_columns * bound.native_rows > MAX_DENSE_CELLS
        ):
            raise ValueError("statement-bound relation exceeds the laboratory matrix limit")
        return bound

    @property
    def residual_bound(self) -> int:
        return max(
            row.target_absolute_bound + sum(abs(a) for _, a in row.terms)
            for row in self.equations
        )

    @property
    def proof_modulus(self) -> int:
        # Odd modulus: inverse of 2 exists in LaZer's application ring.
        # Every integer residual has |residual| < modulus, so 0 mod modulus
        # implies the exact integer equality. This is not seed q or mask p.
        return 2 * self.residual_bound + 1

    def profile_digest(self) -> str:
        data = {
            "degree": self.ring_degree,
            "modulus": self.proof_modulus,
            "columns": self.columns,
            "statement_binding": (
                self.statement_binding.profile_data() if self.statement_binding else None
            ),
            "variables": [
                (v.name, v.maximum, v.offset, v.bit_width) for v in self.variables
            ],
            "rows": [
                (r.name, r.terms, r.target_absolute_bound) for r in self.equations
            ],
        }
        # Actual public targets and upload context vary; the profile shape does not.
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def encode_witness(self, values: dict[str, int]) -> tuple[int, ...]:
        if set(values) != {v.name for v in self.variables}:
            raise RelationViolation(
                "arithmetic assignment has missing or unexpected variables"
            )
        bits = []
        for variable in self.variables:
            x = _integer(values[variable.name], "arithmetic variable")
            if not 0 <= x <= variable.maximum:
                raise RelationViolation(
                    f"{variable.name}: outside the configured bound"
                )
            for value in (x, variable.maximum - x):
                bits.extend((value >> j) & 1 for j in range(variable.bit_width))
        self.check_binary_witness(tuple(bits))
        return tuple(bits)

    def check_binary_witness(self, bits: tuple[int, ...]) -> None:
        if len(bits) != self.columns or any(
            type(x) is not int or x not in (0, 1) for x in bits
        ):
            raise RelationViolation(
                "arithmetic witness must contain exactly the configured binary columns"
            )
        for row in self.equations:
            if sum(a * bits[j] for j, a in row.terms) != row.target:
                raise RelationViolation(f"arithmetic equation failed: {row.name}")

    def parameter_source(self) -> str:
        return (
            f'vname = "param"\ndeg = {self.ring_degree}\nmod = {self.proof_modulus}\n'
            f"dim = ({self.native_rows}, {self.native_columns})\n"
            f"wpart = [list(range({self.native_columns}))]\nwl2 = [0]\nwbin = [1]\nwlinf = 1\n"
        )


class _Builder:
    def __init__(self):
        self.variables = []
        self.rows = []
        self.columns = 0

    def variable(self, name: str, maximum: int):
        width = max(1, maximum.bit_length())
        variable = BoundedVariable(name, maximum, self.columns, width)
        if self.columns + 2 * width > MAX_BINARY_COLUMNS:
            raise ValueError(
                "arithmetic slice exceeds the laboratory binary-column limit"
            )
        self.variables.append(variable)
        self.columns += 2 * width
        terms = tuple(
            (variable.offset + half * width + j, 1 << j)
            for half in range(2)
            for j in range(width)
        )
        self.rows.append(LinearEquation("range:" + name, terms, maximum, maximum))
        return variable

    def equation(self, name: str, terms, target=0, target_bound=None):
        expanded = {}
        for variable, coefficient in terms:
            for j in range(variable.bit_width):
                col = variable.offset + j
                expanded[col] = expanded.get(col, 0) + coefficient * (1 << j)
        self.rows.append(
            LinearEquation(
                name,
                tuple(sorted((j, a) for j, a in expanded.items() if a)),
                target,
                abs(target) if target_bound is None else target_bound,
            )
        )

    def finish(self):
        if (
            len(self.rows) > MAX_LINEAR_ROWS
            or len(self.rows) * self.columns > MAX_DENSE_CELLS
        ):
            raise ValueError(
                "arithmetic slice exceeds the laboratory dense-matrix limit"
            )
        return BinaryArithmeticSystem(
            tuple(self.variables), tuple(self.rows), self.columns
        )


def compile_arithmetic_slice(statement: InputStatement) -> BinaryArithmeticSystem:
    """Compile exact floor, codec and both Shamir polynomials, not full OPA.

    h_j is range-constrained but NOT proved to equal SHAKE(xi)_j. Likewise
    shares are private algebraic variables, NOT commitments/envelope contents.
    These omissions are intentional and recorded in MISSING_PROOF_CONSTRAINTS.
    """
    setup, generator, codec = (
        statement.setup,
        statement.setup.generator,
        statement.setup.codec,
    )
    q, p = generator.seed_modulus, generator.mask_modulus
    builder = _Builder()
    secrets_vars = [
        builder.variable(f"seed:{a}", q - 1) for a in range(generator.seed_dimension)
    ]
    secrets_vars.append(builder.variable("hash_seed", q - 1))
    for a, secret in enumerate(secrets_vars):
        coefficients = [
            builder.variable(f"coefficient:{a}:{d}", q - 1)
            for d in range(1, setup.threshold)
        ]
        for point in range(1, setup.committee_size + 1):
            terms = [(secret, 1)] + [
                (c, pow(point, d, q)) for d, c in enumerate(coefficients, 1)
            ]
            max_dot = sum(weight for _, weight in terms) * (q - 1)
            share = builder.variable(f"share:{point}:{a}", q - 1)
            quotient = builder.variable(f"share_quotient:{point}:{a}", max_dot // q)
            builder.equation(
                f"shamir:{point}:{a}", [*terms, (share, -1), (quotient, -q)]
            )
    for j, (row, masked) in enumerate(zip(generator.matrix, statement.masked_input)):
        quotient = builder.variable(f"dot_quotient:{j}", sum(row) * (q - 1) // q)
        residue = builder.variable(f"dot_residue:{j}", q - 1)
        first_mask = builder.variable(f"lwr_mask:{j}", p - 1)
        remainder = builder.variable(f"round_remainder:{j}", q - 1)
        value = builder.variable(f"value:{j}", codec.application_modulus - 1)
        pad = builder.variable(f"padding:{j}", codec.padding_range - 1)
        second_mask = builder.variable(f"hash_mask:{j}", p - 1)
        max_encoded = (
            codec.spacing * (codec.application_modulus - 1) + codec.padding_range
        )
        carry = builder.variable(
            f"masked_quotient:{j}", (max_encoded + 2 * (p - 1)) // p
        )
        builder.equation(
            f"dot_reduce:{j}",
            [(s, a) for s, a in zip(secrets_vars[:-1], row)]
            + [(quotient, -q), (residue, -1)],
        )
        builder.equation(
            f"exact_floor:{j}", [(residue, p), (first_mask, -q), (remainder, -1)]
        )
        builder.equation(
            f"masked_codec:{j}",
            [
                (value, codec.spacing),
                (pad, 1),
                (first_mask, 1),
                (second_mask, 1),
                (carry, -p),
            ],
            masked - 1,
            p - 1,
        )
    return builder.finish().with_statement_binding(statement.public_digest())


def arithmetic_assignment(
    statement: InputStatement, witness: InputWitness
) -> dict[str, int]:
    """Derive bounded quotient/remainder witnesses after the full local check."""
    check_private_relation(statement, witness)
    setup, generator, codec = (
        statement.setup,
        statement.setup.generator,
        statement.setup.codec,
    )
    q, p = generator.seed_modulus, generator.mask_modulus
    values = {f"seed:{a}": s for a, s in enumerate(witness.lwr_seed)}
    values["hash_seed"] = witness.hash_seed
    polynomials = tuple(
        (s, *c) for s, c in zip(witness.lwr_seed, witness.lwr_coefficients)
    ) + ((witness.hash_seed, *witness.hash_coefficients),)
    for a, poly in enumerate(polynomials):
        values.update({f"coefficient:{a}:{d}": c for d, c in enumerate(poly[1:], 1)})
        for point in range(1, setup.committee_size + 1):
            quotient, share = divmod(
                sum(c * pow(point, d, q) for d, c in enumerate(poly)), q
            )
            values[f"share:{point}:{a}"] = share
            values[f"share_quotient:{point}:{a}"] = quotient
    hash_mask = HashMaskGenerator(q, p, generator.output_dimension).expand(
        witness.hash_seed
    )
    # The integer proof equation is before reduction modulo p. encode() now
    # returns canonical residues, including 0 at the single-input boundary.
    encoded = tuple(
        codec.spacing * value + pad + 1
        for value, pad in zip(witness.values, witness.padding)
    )
    for j, row in enumerate(generator.matrix):
        quotient, residue = divmod(sum(a * s for a, s in zip(row, witness.lwr_seed)), q)
        first_mask, remainder = divmod(p * residue, q)
        values.update(
            {
                f"dot_quotient:{j}": quotient,
                f"dot_residue:{j}": residue,
                f"lwr_mask:{j}": first_mask,
                f"round_remainder:{j}": remainder,
                f"value:{j}": witness.values[j],
                f"padding:{j}": witness.padding[j],
                f"hash_mask:{j}": hash_mask[j],
                f"masked_quotient:{j}": (encoded[j] + first_mask + hash_mask[j]) // p,
            }
        )
    return values
