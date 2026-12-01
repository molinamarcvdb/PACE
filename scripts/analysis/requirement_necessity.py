"""Privacy cost of dropping each per-client enforcement requirement.

Uses the paper's PLD accountant and fixed operating point (q=0.5,
sigma calibrated for 20 population-average charges, epsilon_max=10,
delta=1e-5). For each requirement R1--R4 it computes what a client's
realised epsilon becomes when an adversary exploits its absence, and
compares hidden Poisson sampling with revealed participation (as in
committee systems that forgo amplification).

Run from the asyncddp directory:
    .venv/bin/python scripts/analysis/requirement_necessity.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from dp_accounting.pld import privacy_loss_distribution as pld_lib
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asyncddp.pld_accounting import (  # noqa: E402
    VALUE_DISCRETIZATION_INTERVAL,
    constant_schedule_eps,
    find_sigma_for_target,
)

Q = 0.5
DELTA = 1e-5
EPS_MAX = 10.0
POPULATION_HORIZON = 20
COMMITTEE_M, COMMITTEE_H = 8, 6

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "requirement_necessity.json"


def gaussian_pld(sigma: float, q: float):
    return pld_lib.from_gaussian_mechanism(
        standard_deviation=sigma,
        sensitivity=1.0,
        sampling_prob=q,
        pessimistic_estimate=True,
        value_discretization_interval=VALUE_DISCRETIZATION_INTERVAL,
    )


def eps_constant(n: int, sigma: float, q: float) -> float:
    if n <= 0:
        return 0.0
    return constant_schedule_eps(n, q / sigma, q, DELTA)


def eps_mixed(parts: list[tuple[int, float, float]]) -> float:
    """parts: (count, sigma, q) blocks composed together."""
    total = None
    for count, sigma, q in parts:
        if count <= 0:
            continue
        block = gaussian_pld(sigma, q).self_compose(count)
        total = block if total is None else total.compose(block)
    return 0.0 if total is None else float(total.get_epsilon_for_delta(DELTA))


def max_charges(sigma: float, q: float, cap: float = EPS_MAX, limit: int = 400) -> int:
    n = 0
    while n < limit and eps_constant(n + 1, sigma, q) <= cap:
        n += 1
    return n


def main() -> None:
    calibrated = find_sigma_for_target(POPULATION_HORIZON, Q, EPS_MAX, DELTA)
    # The experiments use the calibrated multiplier rounded to three decimals.
    sigma = round(calibrated, 3)
    ledger_charges = max_charges(sigma, Q)
    base = {
        "sigma_calibrated": calibrated,
        "sigma": sigma,
        "ledger_max_charges": ledger_charges,
        "eps_at_ledger_max": eps_constant(ledger_charges, sigma, Q),
    }

    # R1: replaying one accepted upload r extra times. The inclusion coin is
    # fixed with the upload, so r+1 releases of z*x + N_j are equivalent to
    # one subsampled Gaussian release with noise sigma / sqrt(r+1).
    r1 = []
    for r in (1, 4, 19):
        eps = eps_mixed([(ledger_charges - 1, sigma, Q),
                         (1, sigma / math.sqrt(r + 1), Q)])
        r1.append({"replays": r, "eps": eps})

    # R2: noise hidden from the releasing party, calibrated to honest shares.
    # (a) known noise: the clean sum is released, epsilon is unbounded.
    # (b) noise calibrated to all m shares while f_p corrupt shares are known
    #     to the server: only h/m of the variance protects the client.
    sigma_eff = sigma * math.sqrt(COMMITTEE_H / COMMITTEE_M)
    r2 = {
        "known_noise_eps": "inf",
        "calibrated_to_all_members": {
            "m": COMMITTEE_M,
            "h_min": COMMITTEE_H,
            "sigma_effective": sigma_eff,
            "eps_at_ledger_max": eps_constant(ledger_charges, sigma_eff, Q),
        },
    }

    # R3: revealed participation. An included client pays an unamplified
    # Gaussian per inclusion; unselected clients pay nothing.
    eps_one_hidden = eps_constant(1, sigma, Q)
    eps_one_revealed = eps_constant(1, sigma, 1.0)
    revealed_max = max_charges(sigma, 1.0)
    quantiles = {}
    # Same client as R1, R2 and R4: eligible in the ledger's maximum number
    # of buffers, with a Binomial number of inclusions when sampling is revealed.
    for label, p in (("median", 0.5), ("p95", 0.95)):
        b = int(binom.ppf(p, ledger_charges, Q))
        quantiles[label] = {
            "inclusions": b,
            "eps_revealed": eps_constant(b, sigma, 1.0),
            "sigma_needed_revealed": find_sigma_for_target(b, 1.0, EPS_MAX, DELTA),
        }
    r3 = {
        "eps_one_charge_hidden": eps_one_hidden,
        "eps_one_inclusion_revealed": eps_one_revealed,
        "hidden_max_eligible_buffers": ledger_charges,
        "hidden_expected_contributions": ledger_charges * Q,
        "revealed_max_contributions": revealed_max,
        "eligible_buffers_ledger_max": quantiles,
    }

    # R4: charging after opening. A client at the ledger maximum is included
    # in w further releases opened before its charge is recorded.
    r4 = [{"extra_releases": w, "eps": eps_constant(ledger_charges + w, sigma, Q)}
          for w in (1, 3, 5)]

    result = {"operating_point": {"q": Q, "delta": DELTA, "eps_max": EPS_MAX,
                                  "population_horizon": POPULATION_HORIZON},
              "base": base, "R1_replay": r1, "R2_noise": r2,
              "R3_sampling": r3, "R4_charge_after_open": r4}
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
