"""Training through the Rust PACE committee (skipped unless pace_native is installed)."""
import math
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from asyncddp.model import MnistCNN, get_model_params
from asyncddp.policy_suitability import PolicyStudyConfig, PublicHistoryBudget, audit_policy_study, run_policy_study
from asyncddp.simulator import SimulationTrace

try:
    import pace_native  # noqa: F401
    from asyncddp.rust_committee import RustCommittee
except ImportError:
    pace_native = None


@unittest.skipIf(pace_native is None, "pace_native bindings not built")
class RustCommitteeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        # Three charges per client and 16 buffered slots: clients retire within the horizon.
        self.cfg = PolicyStudyConfig(n_clients=4, buffer_size=2, horizon=8, num_classes=10)
        self.data = DataLoader(TensorDataset(torch.randn(8, 1, 28, 28), torch.arange(8) % 10), batch_size=8)
        durations = np.full((17, 4), 20.); durations[:, :2] = [1., 2.]
        self.trace = SimulationTrace(np.ones(4), durations, np.zeros_like(durations))
        self.dimension = get_model_params(MnistCNN(10)).numel()
        self.options = {"arm": "client_fixed_mean", "fixed_planned_charges": 3,
                        "fixed_noise_location": "committee"}

    def committee(self, **kwargs):
        budget = PublicHistoryBudget(self.cfg, self.dimension)
        sigma = budget.min_noise(budget.limit / self.options["fixed_planned_charges"])
        return RustCommittee(n_clients=4, buffer_size=2, dimension=self.dimension,
                             num_levels=self.cfg.num_levels, sampling_rate=self.cfg.q,
                             epsilon=self.cfg.epsilon, delta=self.cfg.delta, alpha=self.cfg.alpha,
                             sigma_over_C=sigma, **kwargs), sigma

    def run_study(self, **kwargs):
        torch.manual_seed(self.cfg.seed)
        return run_policy_study(self.cfg, loaders=[self.data]*4, validation=self.data, trace=self.trace,
                                model=MnistCNN(10), **self.options, **kwargs)

    def test_parameter_mapping_is_conservative(self):
        committee, sigma = self.committee()
        budget = PublicHistoryBudget(self.cfg, self.dimension)
        # Noise at least the simulator's, charge at most the simulator's.
        self.assertGreaterEqual(committee.sigma_milli / 1000 * committee.sensitivity, sigma * self.cfg.num_levels)
        self.assertLessEqual(committee.core.policy_charge * 1e-12, budget.cost(sigma))
        self.assertGreater(committee.app_modulus, 2 * 2 * self.cfg.num_levels)
        self.assertLess(committee.parameters["log2_p"], 128)

    def test_rust_releases_match_the_simulated_schedule_and_retirement(self):
        simulated = self.run_study()
        committee, sigma = self.committee()
        real = self.run_study(secure_aggregator=committee)
        self.assertTrue(audit_policy_study(real)["passed"])
        for field in ("per_client_charges", "retired_at_stop", "successful_releases", "attempts"):
            self.assertEqual(simulated[field], real[field], field)
        self.assertGreater(real["successful_releases"], 0)
        self.assertTrue(real["retired_at_stop"])
        h_min = 8 - 1
        for row in real["releases"]:
            secure = row["secure_aggregation"]
            self.assertEqual(secure["noise_inputs"], 8)
            self.assertEqual(secure["dropped_clients"], [])
            self.assertAlmostEqual(row["effective_sigma_over_C"] / sigma, math.sqrt(8 / h_min), delta=2e-3)
            # About 44k coordinates: the empirical sd is within 2% of the released scale.
            self.assertAlmostEqual(secure["empirical_noise_sd_over_C"] / row["effective_sigma_over_C"], 1, delta=.02)
        for client in range(4):
            self.assertLessEqual(committee.epsilon(client), self.cfg.epsilon)
        self.assertEqual(committee.summary()["releases"], real["successful_releases"])

    def test_values_outside_the_quantisation_range_are_refused(self):
        committee, _ = self.committee()
        values = np.zeros((2, self.dimension), dtype=np.int64)
        values[0, 0] = self.cfg.num_levels + 1
        with self.assertRaises(ValueError):
            committee.release([0, 1], values, [0, 0])

    def test_retired_clients_are_refused_by_the_committee(self):
        committee, _ = self.committee()
        values = np.zeros((2, self.dimension), dtype=np.int64)
        for _ in range(3):
            committee.release([0, 1], values, [0, 0])
        committee.check_ledgers({0, 1})
        with self.assertRaises(RuntimeError):
            committee.release([0, 1], values, [0, 0])


if __name__ == "__main__":
    unittest.main()
