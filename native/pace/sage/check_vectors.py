# Independent recomputation of the Rust test vectors with SageMath.
#   micromamba run -n sage python check_vectors.py vectors.json [path/to/opalwr.py]
# Exits non-zero on the first mismatch. Uses exact arithmetic in GF(q),
# GF(q)[X]/(X^n + 1) and ZZ; the hash mask is recomputed with hashlib.

import sys, json, hashlib, importlib.util
from sage.all import (GF, ZZ, PolynomialRing, is_prime, RealField, binomial, exp, log,
                      RealDistribution, QQ)

V = json.load(open(sys.argv[1]))
q = ZZ(V["q"])
F = GF(q)
checks = []

def ok(name, cond):
    checks.append(name)
    if not cond:
        print("FAIL:", name); sys.exit(1)

ok("q is prime (proven)", is_prime(q))
ok("q = 1 mod 2^14", q % 2**14 == 1)
ok("q < 2^128", q < 2**128)

for t in V["field"]:
    a, b = F(ZZ(t["a"])), F(ZZ(t["b"]))
    ok("field product", a * b == F(ZZ(t["ab"])))
    ok("field inverse", a**-1 == F(ZZ(t["a_inv"])))

R = PolynomialRing(F, "x")
for t in V["shamir"]:
    m, r = t["m"], t["r"]
    shares = [[F(ZZ(x)) for x in row] for row in t["shares"]]
    for c, secret in enumerate(t["secret"]):
        poly = R.lagrange_polynomial([(F(j + 1), shares[j][c]) for j in range(r)])
        ok("shamir degree < r", poly.degree() < r)
        ok("shamir constant term is the secret", poly(0) == F(ZZ(secret)))
        ok("shamir every share on the polynomial", all(poly(F(j + 1)) == shares[j][c] for j in range(m)))

def floor_scale(x, p):
    return (ZZ(x) * p) // q

t = V["lwr_uniform"]
p = ZZ(t["p"]); s = [F(ZZ(x)) for x in t["seed"]]
for i, row in enumerate(t["public"]):
    lin = sum(F(ZZ(a)) * b for a, b in zip(row, s))
    ok("uniform LWR mask", floor_scale(ZZ(lin), p) == ZZ(t["mask"][i]))

t = V["lwr_ring"]
n, d, p = t["n"], t["d"], ZZ(t["p"])
X = R.gen(); S = R.quotient(X**n + 1)
sp = S(R([F(ZZ(x)) for x in t["seed"]]))
coeffs = []
for block in t["public"]:
    prod = (S(R([F(ZZ(x)) for x in block])) * sp).lift()
    coeffs += [prod[i] for i in range(n)]
ok("ring LWR mask", [floor_scale(ZZ(c), p) for c in coeffs[:d]] == [ZZ(x) for x in t["mask"]])

def hash_mask(ctx, secret, p, d):
    h = hashlib.shake_256()
    for part in (b"pace-opalwr-hash-mask-v1", len(ctx).to_bytes(8, "big"), ctx,
                 int(secret).to_bytes(16, "big"), int(p).to_bytes(16, "big"), int(d).to_bytes(8, "big")):
        h.update(part)
    bits = int(p - 1).bit_length(); width = (bits + 7) // 8
    stream = h.digest(width * (4 * d + 64)); out = []; pos = 0
    while len(out) < d:
        x = int.from_bytes(stream[pos:pos + width], "big") & ((1 << bits) - 1); pos += width
        if x < p: out.append(x)
    return out

for t in V["hash_mask"]:
    ok("hash mask", hash_mask(bytes.fromhex(t["ctx_hex"]), ZZ(t["secret"]), ZZ(t["p"]), t["d"]) == [int(x) for x in t["mask"]])

# Pipeline: open sum of masked inputs with G(sum of seeds) and every second mask, then decode.
t = V["pipeline"]
n, d, M, N, B, p = t["n"], t["d"], ZZ(t["M"]), ZZ(t["n_max"]), ZZ(t["B"]), ZZ(t["p"])
ok("pipeline p = M N_max B", p == M * N * B)
rows = [[F(ZZ(a)) for a in row] for row in t["public"]]
seed_sum = [F(ZZ(x)) for x in t["seed_sum"]]
G = [floor_scale(ZZ(sum(a * b for a, b in zip(row, seed_sum))), p) for row in rows]
opened = [sum(ZZ(it["masked"][i]) for it in t["inputs"]) % p for i in range(d)]
residual = [(opened[i] - G[i]) % p for i in range(d)]
for it in t["inputs"]:
    h = hash_mask(bytes.fromhex(it["ctx_hex"]), ZZ(it["hash_secret"]), p, d)
    residual = [(x - y) % p for x, y in zip(residual, h)]
spacing = N * B
count = len(t["inputs"])
dec = []
for y in residual:
    res, rem = divmod((y - 1) % p, spacing)
    ok("pipeline remainder inside one bin", rem + 1 <= count * B)
    dec.append(int(res) - int(M) if res > M // 2 else int(res))
ok("pipeline decodes as Rust", dec == t["decoded"])
ok("pipeline equals the plain sum mod M",
   dec == [int(((ZZ(x) % M) + M // 2) % M - M // 2) if False else (int(ZZ(x) % M) - int(M) if ZZ(x) % M > M // 2 else int(ZZ(x) % M)) for x in t["plain_sum"]])

# Cross-check the Python reference implementation (asyncddp/prototype/opalwr.py) on the same data.
if len(sys.argv) > 2:
    spec = importlib.util.spec_from_file_location("opalwr_ref", sys.argv[2])
    mod = importlib.util.module_from_spec(spec); sys.modules["opalwr_ref"] = mod; spec.loader.exec_module(mod)
    gen = mod.LWRMaskGenerator(int(q), int(p), tuple(tuple(int(a) for a in row) for row in t["public"]))
    ok("Python reference LWR mask", list(gen.expand([int(x) for x in seed_sum])) == [int(x) for x in G])
    codec = mod.LWRCodec(int(M), int(p), int(N), int(B))
    py = [r - int(M) if r > M // 2 else r for r in codec.decode([int(x) for x in residual], input_count=count)]
    ok("Python reference codec", py == t["decoded"])

# Discrete Gaussian: chi-square against the exact pmf.
t = V["discrete_gaussian"]
s2 = QQ(t["s2_num"]) / QQ(t["s2_den"])
RF = RealField(200)
weights = {x: exp(-RF(x * x) / (2 * RF(s2))) for x in range(-80, 81)}
Z = sum(weights.values())
samples = t["samples"]; total = len(samples)
cut = 9
bins = list(range(-cut, cut + 1))
obs = {b: 0 for b in bins}; obs["tail"] = 0
for x in samples:
    if abs(x) <= cut: obs[x] += 1
    else: obs["tail"] += 1
expected = {b: total * weights[b] / Z for b in bins}
expected["tail"] = total - sum(expected.values())
chi2 = sum((obs[k] - expected[k])**2 / expected[k] for k in obs)
dof = len(obs) - 1
crit = RealDistribution("chisquared", dof).cum_distribution_function_inv(0.999)
ok("discrete Gaussian chi-square (alpha = 0.001)", chi2 < crit)
var_exact = sum(RF(x * x) * w for x, w in weights.items()) / Z
var_emp = sum(x * x for x in samples) / RF(total)
ok("discrete Gaussian variance", abs(var_emp - var_exact) < 0.15)

# Accountant: integer-order subsampled Gaussian RDP in 200-bit precision.
for t in V["accountant"]:
    a, qq, sig = t["alpha"], RF(t["q"]), RF(t["sigma"])
    if qq == 1:
        exact = a / (2 * sig**2)
    else:
        exact = log(sum(binomial(a, k) * (1 - qq)**(a - k) * qq**k * exp((k * k - k) / (2 * sig**2)) for k in range(a + 1))) / (a - 1)
    ok("accountant RDP", abs(RF(t["rdp"]) - exact) <= 1e-10 * max(1, abs(exact)))

# Parameter profiles: exact modulus relations and padding bound.
for t in V["profiles"]:
    M, N, B, p = ZZ(t["M"]), ZZ(t["n_max"]), ZZ(t["B"]), ZZ(t["p"])
    ok(t["name"] + ": p = M N_max B", p == M * N * B)
    ok(t["name"] + ": p < q", p < q)
    if t["lambda_s"] > 0:
        ok(t["name"] + ": d (N - 1) / B <= 2^-lambda_s", QQ(t["d_max"] * (N - 1)) / B <= QQ(2)**(-t["lambda_s"]))
    print(f'{t["name"]}: n = {t["n"]}, log2 p = {float(log(RF(p), 2)):.2f}, log2 B = {float(log(RF(B), 2)):.2f}')

print(f"all {len(checks)} checks passed")
