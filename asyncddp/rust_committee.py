"""The Rust PACE committee as the secure aggregator of a training run.

With this aggregator a release no longer adds a simulated Gaussian to the
plain sum. Every buffered value is protected by the Rust client code (LWR and
hash masks, Shamir-shared seeds, signed envelopes), and the committee in
``native/pace`` runs admission, exact discrete-Gaussian noise, the
consistency check, commit-before-open and opening. The training loop only
sees the opened noisy sum.

Parameter mapping. The simulator's ledger charges ``rdp(sigma / s)`` with
``s = 1 + sqrt(d)/L`` (the L2 bound of a clipped, stochastically rounded
update in units of C = L levels). The committee works in integer units
instead: sensitivity ``Delta = ceil(L + sqrt(d))`` and multiplier
``ceil(1000 sigma / s) / 1000``. Its noise standard deviation is then at least
the simulator's ``sigma L``, and its charge is at most the simulator's, so
both ledgers retire the same clients for the fixed policies used here. The
audit in ``check_ledgers`` compares the two after every release.

Each of the ``m - dropped`` noise inputs carries variance
``(sigma Delta)^2 / h_min``, so the released variance is ``m / h_min`` times
the target when every member is online: the price of tolerating ``f_p``
members that may contribute nothing.
"""
from __future__ import annotations

import json
import math

import numpy as np

# Per-coordinate Gaussian tail multiple used to size the application modulus:
# P(|N| > 12 sigma) < 2^-100, so over every coordinate of every release an
# opened sum wraps modulo M with negligible probability.
TAIL = 12


def _native():
    try:
        import pace_native
    except ImportError as error:
        raise ImportError("build the bindings: cd native/pace && maturin build --release "
                          "&& pip install target/wheels/pace_native-*.whl") from error
    return pace_native


class RustCommittee:
    """Drives one ``pace_native.Committee`` per training run."""

    def __init__(self, *, n_clients: int, buffer_size: int, dimension: int, num_levels: int,
                 sampling_rate: float, epsilon: float, delta: float, alpha: int,
                 sigma_over_C: float, m: int = 8, f_p: int = 1, d_p: int = 0, kappa: int = 3,
                 profile: str = "pace128-ring", improved_conversion: bool = False,
                 recalibration_horizon: int | None = None, recalibration_warmup: int = 10,
                 recalibration_max_sigma_milli: int = 50_000, app_modulus: int | None = None):
        ratio = 1 + math.sqrt(dimension) / num_levels
        self.sensitivity = math.ceil(num_levels + math.sqrt(dimension))
        self.sigma_milli = math.ceil(1000 * sigma_over_C / ratio)
        self.h_min = m - f_p - d_p
        self.noise_sd_per_input = self.sigma_milli / 1000 * self.sensitivity / math.sqrt(self.h_min)
        policy = {}
        largest_sigma = self.sigma_milli
        if recalibration_horizon is not None:
            if not 0 <= recalibration_warmup < recalibration_horizon or not self.sigma_milli <= recalibration_max_sigma_milli <= 50_000:
                raise ValueError("invalid recalibration warmup, horizon or maximum multiplier")
            policy = dict(recalibration_horizon=recalibration_horizon, recalibration_warmup=recalibration_warmup,
                          recalibration_max_sigma_milli=recalibration_max_sigma_milli,
                          max_records=recalibration_horizon)
            largest_sigma = recalibration_max_sigma_milli
        # The codec is fixed for the whole run. Size for the largest permitted adaptive release.
        largest_noise_sd = largest_sigma / 1000 * self.sensitivity * math.sqrt(m / self.h_min)
        worst = buffer_size * num_levels + TAIL * largest_noise_sd
        if app_modulus is not None and app_modulus < 2 * worst + 1:
            raise ValueError("application modulus is too small for the clipping and noise bounds")
        self.app_modulus = app_modulus if app_modulus is not None else 1 << math.ceil(math.log2(2 * worst + 1))
        self.dimension, self.num_levels, self.m = dimension, num_levels, m
        self.core = _native().Committee(
            m=m, f_p=f_p, d_p=d_p, k=buffer_size, d=dimension, n_clients=n_clients,
            sampling_rate=sampling_rate, epsilon_max=epsilon, delta=delta, alpha=alpha,
            sigma_milli=self.sigma_milli, sensitivity=self.sensitivity,
            app_modulus=self.app_modulus, kappa=kappa, profile_name=profile,
            improved_conversion=improved_conversion, **policy)
        self.parameters = json.loads(self.core.parameters)
        self.metrics: list[dict] = []

    def release(self, clients, values: np.ndarray, model_versions) -> tuple[np.ndarray, dict]:
        """Opens sum(values) + noise; ``values`` already carries each client's sampling coin."""
        values = np.ascontiguousarray(values, dtype="<i8")
        if values.shape != (len(clients), self.dimension):
            raise ValueError("one row of d values per buffered client")
        if np.abs(values).max(initial=0) > self.num_levels:
            raise ValueError("a value lies outside the quantisation range the modulus was sized for")
        status, opened, metrics = self.core.release([int(c) for c in clients], values.tobytes(),
                                                    [int(v) for v in model_versions])
        metrics = json.loads(metrics)
        if status != "released":
            raise RuntimeError("the Rust committee did not release: " + status)
        aggregate = np.frombuffer(opened, dtype="<i8").copy()
        noise = aggregate - values.sum(0)
        sigma_milli = metrics.get("sigma_milli", self.sigma_milli)
        noise_sd = sigma_milli / 1000 * self.sensitivity * math.sqrt(metrics["noise_inputs"] / self.h_min)
        bound = TAIL * noise_sd
        if np.abs(noise).max() > bound:
            raise AssertionError("opened sum is off by more than the noise tail: a decoding fault")
        metrics["effective_sigma_over_C"] = noise_sd / self.num_levels
        metrics["empirical_noise_sd_over_C"] = float(noise.std() / self.num_levels)
        self.metrics.append(metrics)
        return aggregate, metrics

    def planning(self) -> tuple[int, list[int]]:
        """The committee's next multiplier floor (thousandths) and eligible client ids."""
        return self.core.planning()

    def check_ledgers(self, retired_in_simulator: set[int]) -> None:
        """Fails unless every member retired exactly the clients the simulator retired."""
        retired = set(self.core.retired())
        if retired != retired_in_simulator:
            raise AssertionError(f"Rust committee and simulator disagree on retirement: "
                                 f"only Rust {sorted(retired - retired_in_simulator)[:5]}, "
                                 f"only simulator {sorted(retired_in_simulator - retired)[:5]}")

    def epsilon(self, client: int) -> float:
        return self.core.epsilon(int(client))

    def summary(self) -> dict:
        keys = ("admission_ms", "noise_ms", "check_ms", "prepare_commit_ms", "open_ms",
                "reconstruct_ms", "total_ms")
        return {"parameters": self.parameters, "sensitivity": self.sensitivity,
                "sigma_milli": self.sigma_milli, "app_modulus": self.app_modulus,
                "releases": len(self.metrics),
                "median_ms": {k: float(np.median([x[k] for x in self.metrics])) for k in keys}
                if self.metrics else {},
                "upload_bytes": self.metrics[0]["upload_bytes"] if self.metrics else None,
                "dropped_clients": sum(len(x["dropped_clients"]) for x in self.metrics),
                "attempts": [x["attempts"] for x in self.metrics]}
