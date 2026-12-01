"""Seed-sharing admission relation and pinned native LaZer adapter.

This is the seed/commitment relation used by the late-mask simulation. It
does not constrain the hash expansion or certify DP sampling. The protected
vector and all submission metadata are public statement-bound data. Native
parameters are generated for the actual field, seed width and committee,
not reused from the two-coordinate arithmetic demonstration.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import secrets

from .opalwr_input_relation import (
    BinaryArithmeticSystem, BoundedVariable, InputContext, LinearEquation,
    PublicStatementBinding, RelationViolation, _Builder,
)
from .opalwr_share_binding import ShareCommitmentKey
from .opalwr_sharing import _prime_under_64_bits

MAX_COLUMNS = 32768
MAX_ROWS = 2048
MAX_CELLS = 16_000_000
MAX_PROOF_BYTES = 4 << 20
NATIVE_STACK_BYTES = 256 << 20
_NATIVE_GATE = None


def install_native_gate(gate):
    """Optional single-host resource scheduler; never authorises an input."""
    global _NATIVE_GATE
    _NATIVE_GATE = gate


def native_execution():
    from contextlib import nullcontext
    return _NATIVE_GATE if _NATIVE_GATE is not None else nullcontext()


def ensure_native_stack():
    """LaZer's variable-length native work arrays need more than Linux's 8 MiB.

    This changes a process resource limit, not proof or security parameters.
    Run the adapter in a worker's main thread; a pthread has a separate stack.
    """
    import resource
    import threading
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("native seed proofs require the worker process's main thread")
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if soft == resource.RLIM_INFINITY or soft >= NATIVE_STACK_BYTES:
        return
    if hard != resource.RLIM_INFINITY and hard < NATIVE_STACK_BYTES:
        raise RuntimeError("native proof stack hard limit is below the configured 256 MiB")
    resource.setrlimit(resource.RLIMIT_STACK, (NATIVE_STACK_BYTES, hard))


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True, slots=True)
class SeedProofSpec:
    seed_modulus: int
    seed_dimension: int
    threshold: int
    committee_size: int
    key: ShareCommitmentKey

    def __post_init__(self):
        if any(type(x) is not int for x in (self.seed_modulus, self.seed_dimension,
                                           self.threshold, self.committee_size)):
            raise TypeError("seed-proof dimensions must be integers")
        if not _prime_under_64_bits(self.seed_modulus):
            raise ValueError("seed-proof field must be a prime below 2**64")
        if not (1 <= self.seed_dimension <= 63
                and 1 <= self.threshold <= self.committee_size <= 32
                and self.committee_size < self.seed_modulus):
            raise ValueError("unsupported seed-proof dimensions")
        if (not isinstance(self.key, ShareCommitmentKey)
                or self.key.share_modulus != self.seed_modulus
                or self.key.share_width != self.seed_dimension + 1):
            raise ValueError("commitment key must cover both seed-share families")

    def public_data(self):
        return json.loads(_canonical({"seed_modulus": self.seed_modulus, "seed_dimension": self.seed_dimension,
                "threshold": self.threshold, "committee_size": self.committee_size,
                "key": self.key.public_data()}))

    @property
    def digest(self):
        return hashlib.sha256(b"pace-seed-sharing-spec-v1\x00" + _canonical(self.public_data())).digest()

    @classmethod
    def from_data(cls, data):
        key = data["key"]
        return cls(data["seed_modulus"], data["seed_dimension"], data["threshold"],
                   data["committee_size"], ShareCommitmentKey(
                       key["Q"], key["share_modulus"], key["share_width"],
                       tuple(map(tuple, key["message_matrix"])),
                       tuple(map(tuple, key["randomness_matrix"]))))


@dataclass(frozen=True, slots=True)
class SeedProofStatement:
    spec: SeedProofSpec
    context: InputContext
    masked_digest: bytes
    commitments: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if not isinstance(self.spec, SeedProofSpec) or not isinstance(self.context, InputContext):
            raise TypeError("provide checked seed-proof spec and submission context")
        if not isinstance(self.masked_digest, bytes) or len(self.masked_digest) != 32:
            raise ValueError("masked-vector digest must have 32 bytes")
        commitments = tuple(tuple(row) for row in self.commitments)
        if (len(commitments) != self.spec.committee_size
                or any(len(row) != len(self.spec.key.message_matrix)
                       or any(type(c) is not int or not 0 <= c < self.spec.key.modulus for c in row)
                       for row in commitments)):
            raise ValueError("commitments must be canonical and in recipient order")
        object.__setattr__(self, "commitments", commitments)

    def public_digest(self):
        c = self.context
        data = (c.collection_label.hex(), c.setup_digest.hex(), c.sender_role, c.sender_id,
                c.upload_id.hex(), c.metadata_digest.hex(), self.masked_digest.hex(),
                self.commitments)
        return hashlib.sha256(b"pace-seed-sharing-statement-v1\x00" + self.spec.digest
                              + _canonical(data)).digest()


@dataclass(frozen=True, slots=True)
class SeedProofWitness:
    polynomials: tuple[tuple[int, ...], ...]
    shares: tuple[tuple[int, ...], ...]
    openings: tuple[tuple[int, ...], ...]


class SeedProofSystem(BinaryArithmeticSystem):
    """Same scalar binary embedding, with explicit larger admission limits."""

    def with_statement_binding(self, digest):
        system = replace(self, statement_binding=PublicStatementBinding(digest, self.ring_degree))
        if (system.native_columns > MAX_COLUMNS or system.native_rows > MAX_ROWS
                or system.native_columns * system.native_rows > MAX_CELLS):
            raise ValueError("seed-sharing proof exceeds the declared matrix limits")
        return system


class _SeedBuilder(_Builder):
    def variable(self, name, maximum):
        if type(maximum) is not int or maximum < 0:
            raise ValueError("variable bound must be a nonnegative integer")
        width = max(1, maximum.bit_length())
        if self.columns + 2 * width > MAX_COLUMNS:
            raise ValueError("seed-sharing proof exceeds the column limit")
        variable = BoundedVariable(name, maximum, self.columns, width)
        self.variables.append(variable)
        self.columns += 2 * width
        terms = tuple((variable.offset + half * width + bit, 1 << bit)
                      for half in range(2) for bit in range(width))
        self.rows.append(LinearEquation("range:" + name, terms, maximum, maximum))
        return variable

    def finish(self):
        return SeedProofSystem(tuple(self.variables), tuple(self.rows), self.columns)


def compile_seed_sharing(statement):
    spec, key = statement.spec, statement.spec.key
    q, width = spec.seed_modulus, spec.seed_dimension + 1
    builder = _SeedBuilder()
    shares = {}
    for coordinate in range(width):
        coefficients = [builder.variable(f"coefficient:{coordinate}:{degree}", q - 1)
                        for degree in range(spec.threshold)]
        for point in range(1, spec.committee_size + 1):
            terms = [(c, pow(point, degree, q)) for degree, c in enumerate(coefficients)]
            share = builder.variable(f"share:{point}:{coordinate}", q - 1)
            quotient = builder.variable(f"share_quotient:{point}:{coordinate}",
                                        sum(a for _, a in terms) * (q - 1) // q)
            builder.equation(f"shamir:{point}:{coordinate}",
                             [*terms, (share, -1), (quotient, -q)])
            shares[point, coordinate] = share
    for point, commitments in enumerate(statement.commitments, 1):
        # Grouped scalar constraint: independent useful opening bits plus
        # binary companions, matching the existing share-bound compiler.
        first = builder.columns
        opening = []
        for bit in range(key.opening_bits):
            variable = BoundedVariable(f"opening:{point}:{bit}", 1, builder.columns, 1)
            builder.variables.append(variable)
            builder.columns += 2
            opening.append(variable)
        builder.rows.append(LinearEquation(
            f"opening_scalars:{point}", tuple((i, 1) for i in range(first, builder.columns)),
            key.opening_bits, key.opening_bits))
        for row, (d, b, commitment) in enumerate(zip(key.message_matrix, key.randomness_matrix, commitments)):
            terms = [(shares[point, coordinate].offset + bit, d[coordinate * key.bit_width + bit])
                     for coordinate in range(width) for bit in range(key.bit_width)]
            terms += [(v.offset, a) for v, a in zip(opening, b)]
            quotient = builder.variable(f"commitment_quotient:{point}:{row}",
                                        sum(a for _, a in terms) // key.modulus)
            terms += [(quotient.offset + bit, -key.modulus * (1 << bit))
                      for bit in range(quotient.bit_width)]
            builder.rows.append(LinearEquation(f"commitment:{point}:{row}",
                                               tuple((i, a) for i, a in terms if a),
                                               commitment, key.modulus - 1))
    return builder.finish().with_statement_binding(statement.public_digest())


def seed_assignment(statement, witness):
    spec, key = statement.spec, statement.spec.key
    q, width = spec.seed_modulus, spec.seed_dimension + 1
    if (not isinstance(witness, SeedProofWitness) or len(witness.polynomials) != width
            or any(len(poly) != spec.threshold or any(type(c) is not int or not 0 <= c < q for c in poly)
                   for poly in witness.polynomials)
            or len(witness.shares) != spec.committee_size
            or len(witness.openings) != spec.committee_size):
        raise RelationViolation("seed-sharing witness has invalid dimensions or residues")
    values = {f"coefficient:{coordinate}:{degree}": c
              for coordinate, poly in enumerate(witness.polynomials) for degree, c in enumerate(poly)}
    for point, (shares, opening) in enumerate(zip(witness.shares, witness.openings), 1):
        if len(shares) != width:
            raise RelationViolation("seed-sharing witness has invalid share width")
        key.check_opening(statement.commitments[point - 1], shares, opening)
        for coordinate, (poly, share) in enumerate(zip(witness.polynomials, shares)):
            quotient, expected = divmod(sum(c * pow(point, degree, q)
                                           for degree, c in enumerate(poly)), q)
            if share != expected:
                raise RelationViolation("delivered share differs from its sharing polynomial")
            values[f"share:{point}:{coordinate}"] = share
            values[f"share_quotient:{point}:{coordinate}"] = quotient
        values.update({f"opening:{point}:{bit}": r for bit, r in enumerate(opening)})
        bits = key.share_bits(shares)
        for row, (d, b) in enumerate(zip(key.message_matrix, key.randomness_matrix)):
            values[f"commitment_quotient:{point}:{row}"] = (
                sum(a * bit for a, bit in zip(d, bits)) + sum(a * r for a, r in zip(b, opening))) // key.modulus
    return values


def prepare_seed_statement(spec, context, masked_digest, lwr_seed, hash_seed):
    seeds = tuple(lwr_seed) + (hash_seed,)
    q = spec.seed_modulus
    if len(seeds) != spec.seed_dimension + 1 or any(type(s) is not int or not 0 <= s < q for s in seeds):
        raise ValueError("both masking seeds must have the configured canonical width")
    polys = tuple((s, *(secrets.randbelow(q) for _ in range(spec.threshold - 1))) for s in seeds)
    shares = tuple(tuple(sum(c * pow(point, degree, q) for degree, c in enumerate(poly)) % q
                         for poly in polys) for point in range(1, spec.committee_size + 1))
    openings = tuple(tuple(secrets.randbits(1) for _ in range(spec.key.opening_bits))
                     for _ in shares)
    commitments = tuple(spec.key.commit(s, r) for s, r in zip(shares, openings))
    statement = SeedProofStatement(spec, context, masked_digest, commitments)
    return statement, SeedProofWitness(polys, shares, openings)


@dataclass(frozen=True, slots=True)
class SeedProofEvidence:
    commitments: tuple[tuple[int, ...], ...]
    proof: bytes

    def __post_init__(self):
        if not isinstance(self.proof, bytes) or not 0 < len(self.proof) <= MAX_PROOF_BYTES:
            raise ValueError("seed-sharing proof must be nonempty bounded bytes")
        object.__setattr__(self, "commitments", tuple(tuple(row) for row in self.commitments))

    def encoded(self):
        # Fixed canonical JSON for public commitments; no witness is included.
        public = _canonical(self.commitments)
        return len(public).to_bytes(8, "big") + public + len(self.proof).to_bytes(8, "big") + self.proof


@dataclass(frozen=True, slots=True)
class NativeSeedProofConfig:
    spec: SeedProofSpec
    lazer_root: str
    parameter_dir: str
    manifest_sha256: str

    def __post_init__(self):
        if not isinstance(self.spec, SeedProofSpec):
            raise TypeError("provide a checked seed-proof spec")
        if any(not isinstance(p, str) or not Path(p).is_absolute()
               for p in (self.lazer_root, self.parameter_dir)):
            raise ValueError("native proof paths must be absolute")
        if (not isinstance(self.manifest_sha256, str) or len(self.manifest_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.manifest_sha256)):
            raise ValueError("pin the canonical native profile manifest hash")

    @property
    def digest(self):
        return hashlib.sha256(b"pace-native-seed-admission-v1\x00" + self.spec.digest
                              + bytes.fromhex(self.manifest_sha256)).digest()

    def statement(self, upload):
        import struct
        context = InputContext(upload.collection_label, upload.setup_digest, upload.sender_role,
                               upload.sender_id, upload.upload_id, upload.metadata_digest)
        masked = hashlib.sha256(b"pace-seed-proof-masked-vector-v1\x00"
                                + struct.pack(">Q", len(upload.masked_input))
                                + b"".join(struct.pack(">Q", x) for x in upload.masked_input)).digest()
        return context, masked

    def backend(self):
        return _native_backend(self)

    def public_data(self):
        return {"spec": self.spec.public_data(), "lazer_root": self.lazer_root,
                "parameter_dir": self.parameter_dir, "manifest_sha256": self.manifest_sha256}

    @classmethod
    def from_data(cls, data):
        return cls(SeedProofSpec.from_data(data["spec"]), data["lazer_root"],
                   data["parameter_dir"], data["manifest_sha256"])


@lru_cache(maxsize=8)
def _native_backend(config):
    if hashlib.sha256((Path(config.parameter_dir) / "profile.json").read_bytes()).hexdigest() != config.manifest_sha256:
        raise ValueError("native seed-proof profile differs from authenticated setup")
    from native.lazer_demo.seed_sharing import SeedSharingNativeBackend
    backend = SeedSharingNativeBackend(config.spec, Path(config.lazer_root), Path(config.parameter_dir))
    # Release cached rings while the extension's globals are still live,
    # rather than relying on arbitrary interpreter module-clear order.
    import atexit
    atexit.register(_native_backend.cache_clear)
    return backend
