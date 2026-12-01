"""Accounting constants quoted in the paper (Sections 4, 6.3 and 7, Appendices E-G).

Uses the same code as the training runs: the fixed-order Renyi filter of
asyncddp.policy_suitability (accountant v2: delta 7.9e-6, Canonne-Kamath-Steinke
conversion at order 3) and the dp_accounting PLD wrapper in asyncddp.pld_accounting.
Multipliers are in units of the clipping norm C; the quantised sensitivity is
1 + sqrt(p)/2^15 = 1.0065 C for the 45,054-parameter CNN.

  python scripts/analysis/accounting_constants.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asyncddp.pld_accounting import constant_schedule_eps, find_sigma_for_target  # noqa: E402
from asyncddp.policy_suitability import (  # noqa: E402
    ACCOUNTANTS, PolicyStudyConfig, PublicHistoryBudget, rdp_to_dp_offset)
from asyncddp.rdp_accounting import subsampled_gaussian_rdp  # noqa: E402
from scipy import integrate, optimize  # noqa: E402

EPS, Q, P, LEVELS = 10.0, 0.5, 45_054, 2 ** 15
V2 = ACCOUNTANTS["v2"]
DELTA = V2["delta"]


def budget(q=Q):
    fields = PolicyStudyConfig.__dataclass_fields__
    kwargs = dict(epsilon=EPS, delta=DELTA, alpha=3, q=q, rdp_conversion=V2["rdp_conversion"],
                  num_levels=LEVELS)
    return PublicHistoryBudget(PolicyStudyConfig(**{k: v for k, v in kwargs.items() if k in fields}), P)


def rdp_eps(n, sigma_over_C, q, orders):
    """Best epsilon over the given RDP orders for n charges at multiplier sigma (units of C)."""
    sens = 1 + math.sqrt(P) / LEVELS
    best = (math.inf, None)
    for a in orders:
        e = n * subsampled_gaussian_rdp(q, sigma_over_C / sens, a) + rdp_to_dp_offset(DELTA, a, "improved")
        best = min(best, (e, a))
    return best


def exact_rdp(a, s, q=Q):
    """Exact Renyi divergence of order a (real, > 1) for the Poisson-subsampled
    Gaussian, by numerical integration; s is the multiplier over the sensitivity."""
    f = lambda x: (math.exp(-x * x / (2 * s * s)) / math.sqrt(2 * math.pi * s * s)
                   * ((1 - q) + q * math.exp((2 * x - 1) / (2 * s * s))) ** a)
    v, _ = integrate.quad(f, -60 * s, 60 * s + 2, limit=500, epsabs=0, epsrel=1e-12)
    return math.log(v) / (a - 1)


def real_order_eps(n, sigma_over_C):
    s = sigma_over_C / (1 + math.sqrt(P) / LEVELS)
    g = lambda a: n * exact_rdp(a, s) + rdp_to_dp_offset(DELTA, a, "improved")
    r = optimize.minimize_scalar(g, bounds=(1.5, 8), method="bounded")
    return r.fun, r.x


b = budget()
sens = b.sensitivity_over_C
print(f"quantised sensitivity {sens:.4f} C; conversion offset at order 3 {b.conversion:.2f}; "
      f"RDP limit {b.limit:.3f}")

print("\nFixed counts: filter multiplier (order 3) and PLD multiplier at the same delta")
for n in (20, 23, 28, 40):
    filt = b.min_noise(b.limit / n)
    pld = find_sigma_for_target(n, Q, EPS, DELTA) * sens
    print(f"  {n:2d} charges  filter {filt:.4f}  PLD {pld:.4f}  variance ratio {(pld / filt) ** 2:.4f}")

filt40 = b.min_noise(b.limit / 40)
for label, s in (("printed 1.89", 1.89), ("exact", filt40)):
    e3, _ = rdp_eps(40, s, Q, [3])
    eb, ab = real_order_eps(40, s)
    ep = constant_schedule_eps(40, Q / (s / sens), Q, DELTA)
    print(f"\n40 charges at {label} ({s:.4f}): eps {e3:.2f} at order 3, {eb:.2f} at the best real "
          f"order {ab:.2f}, {ep:.2f} under PLD")

b1 = budget(q=1.0)
s1 = b1.min_noise(b1.limit / 40)
print(f"\nq = 1, 40 charges: multiplier {s1:.2f} at order 3")
best = min((math.sqrt(20 * a / (EPS - rdp_to_dp_offset(DELTA, a, 'improved'))) * sens, a)
           for a in range(2, 65) if EPS - rdp_to_dp_offset(DELTA, a, "improved") > 0)
print(f"  best order {best[1]}: multiplier {best[0]:.2f}")

print("\nSection 4 and Table 2 operating point (PLD, delta 1e-5, sigma 1.324)")
for n in (16, 19, 20):
    print(f"  {n:2d} charges, hidden sample (q 0.5): eps {constant_schedule_eps(n, Q / 1.324, Q, 1e-5):.2f}")
for n in (9, 10, 13):
    print(f"  {n:2d} inclusions, revealed participation (Table 2, R3): "
          f"eps {constant_schedule_eps(n, 1 / 1.324, 1.0, 1e-5):.2f}")

print("\nSection 7.2 enforced audit (sigma 1.324, q 0.5, v2 filter at delta 7.9e-6)")
for n in (16, 17):
    e = n * subsampled_gaussian_rdp(Q, 1.324, 3) + rdp_to_dp_offset(DELTA, 3, "improved")
    print(f"  {n} charges: eps {e:.2f} under the filter, {constant_schedule_eps(n, Q / 1.324, Q, DELTA):.2f} "
          f"under PLD at the same delta")
