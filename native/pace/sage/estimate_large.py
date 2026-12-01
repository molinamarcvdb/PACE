# Lattice-estimator check for million-parameter models (d = 2^20, so p ~ 2^105 with M = 2^24).
# The full estimate in estimate_profiles.py segfaults inside Sage on these instances, so this runs
# the primal attacks (and dual hybrid where it completes) under the core-SVP model directly.
#   micromamba run -n sage python estimate_large.py <lattice-estimator>
import sys, json, subprocess
sys.path.insert(0, sys.argv[1])
from estimator import LWE, ND
from estimator.reduction import RC
from sage.all import ZZ, log, RR
q = ZZ(2)**128 - 0x53fff
commit = subprocess.run(["git", "-C", sys.argv[1], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
# (name, ring degree, log2 p): p = M N_max B with B = 2^71 for d = 2^20, N_max = 1032.
B, N = ZZ(2)**71, ZZ(1032)
cases = [("pace128-ring-large-m24", 8192, ZZ(2)**24 * N * B), ("pace128-ring-large", 8192, ZZ(65537) * N * B),
         ("ring4096-at-d2^20-m24 (rejected)", 4096, ZZ(2)**24 * N * B)]
rows = []
for name, n, p in cases:
    logp = round(float(RR(log(p, 2))), 2); half = (q // p) // 2
    P = LWE.Parameters(n=n, q=q, Xs=ND.UniformMod(q), Xe=ND.Uniform(-half, half), m=16 * n, tag=name)
    row = {"profile": name, "n": n, "log2_p": logp, "samples": 16 * n}
    for attack, f in [("usvp", LWE.primal_usvp), ("bdd", LWE.primal_bdd)]:
        row[attack + "_coresvp"] = round(float(RR(log(f(P, red_cost_model=RC.ADPS16)["rop"], 2))), 1)
    if logp > 100:
        row["dual_hybrid_coresvp"] = round(float(RR(log(LWE.dual_hybrid(P, red_cost_model=RC.ADPS16)["rop"], 2))), 1)
    row["min_bits"] = min(v for k, v in row.items() if k.endswith("_coresvp"))
    rows.append(row); print(json.dumps(row), flush=True)
json.dump({"estimator_commit": commit, "q": str(q), "profiles": rows}, open("estimate_large.json", "w"), indent=1)
