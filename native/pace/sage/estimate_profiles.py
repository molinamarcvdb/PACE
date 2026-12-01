# Lattice-estimator check of the exact PACE profiles (LWR as LWE with uniform error of width q/p).
#   micromamba run -n sage python estimate_profiles.py <lattice-estimator> vectors.json
import sys, json, subprocess
sys.path.insert(0, sys.argv[1])
from estimator import LWE, ND
from sage.all import ZZ, log, RR
V = json.load(open(sys.argv[2]))
q = ZZ(V["q"])
commit = subprocess.run(["git", "-C", sys.argv[1], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rows = []
for t in V["profiles"]:
    p = ZZ(t["p"]); n = t["n"]
    half = (q // p) // 2
    # Attacks use a few multiples of n samples; capping at 16n avoids a Sage recursion crash at 2^20
    # samples and leaves the n = 4096 profiles (45,054 < 16n) unchanged.
    samples = min(t["d_max"], 16 * n)
    P = LWE.Parameters(n=n, q=q, Xs=ND.UniformMod(q), Xe=ND.Uniform(-half, half), m=samples, tag=t["name"])
    rough = LWE.estimate.rough(P, quiet=True)
    full = LWE.estimate(P, quiet=True, deny_list=("arora-gb", "bkw"))
    row = {"profile": t["name"], "n": n, "log2_p": float(RR(log(p, 2))), "samples": samples, "d_max": t["d_max"],
           "rough": {k: round(float(RR(log(v["rop"], 2))), 1) for k, v in rough.items()},
           "full": {k: round(float(RR(log(v["rop"], 2))), 1) for k, v in full.items()}}
    row["min_bits"] = min(list(row["rough"].values()) + list(row["full"].values()))
    rows.append(row); print(json.dumps(row), flush=True)
json.dump({"estimator_commit": commit, "q": str(q), "profiles": rows}, open("estimate_profiles.json", "w"), indent=1)
