"""Matched reference devices, aggregate variance and ledger invariants."""
import copy
import json
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from asyncddp.client import run_client
from asyncddp.model import MnistCNN, get_model_params
from asyncddp.policy_suitability import PolicyStudyConfig, run_policy_study, audit_policy_study
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from asyncddp.simulator import SimulationTrace, _evaluate


class ReferenceTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = MnistCNN(10)
        self.data = TensorDataset(torch.rand(7, 1, 28, 28), torch.arange(7) % 10)
        self.loader = DataLoader(self.data, batch_size=3, shuffle=True,
                                 generator=torch.Generator().manual_seed(17))

    def test_cpu_client_matches_existing_trainer_bitwise(self):
        options = dict(client_id=0, global_params=get_model_params(self.model),
                       dataloader=self.loader, epochs=1, lr=.2, clip_norm=.1,
                       num_levels=32768, sigma_local_sq=0., job_seed=97)
        old = run_client(model=copy.deepcopy(self.model), **options)
        new = DeviceClientRunner()(model=copy.deepcopy(self.model), **options)
        self.assertTrue(torch.equal(old.noisy_quantized, new.noisy_quantized))
        self.assertEqual(old.scale_factor, new.scale_factor)

    def test_cpu_evaluation_matches_existing_metrics(self):
        loader = DataLoader(self.data, batch_size=3)
        old = _evaluate(self.model, loader)
        new = DeviceEvaluator()(self.model, loader)
        self.assertEqual(old[:2], new[:2])
        np.testing.assert_equal(old[2], new[2])

    def run_study(self, location="client", inflation=1.):
        cfg = PolicyStudyConfig(n_clients=4, buffer_size=2, horizon=5, num_classes=10)
        draws = np.tile(np.array([.5, 1., 2., 4.]), (11, 1))
        trace = SimulationTrace(np.ones(4), draws, np.zeros_like(draws))
        return run_policy_study(cfg, "client_fixed_mean", [self.loader]*4,
            DataLoader(self.data, batch_size=7), trace, ema_decay=.9,
            fixed_planned_charges=3, fixed_noise_location=location,
            noise_variance_inflation=inflation,
            client_runner=DeviceClientRunner(), evaluator=DeviceEvaluator())

    def test_three_noise_locations_match_complete_release_and_model(self):
        outputs = [self.run_study(place) for place in ("client", "committee", "trusted_curator")]
        for p in outputs:
            self.assertTrue(audit_policy_study(p)["passed"])
            for key in ("releases", "per_client_charges", "per_client_rdp_spent",
                        "retired_at_stop", "final_model_sha256", "ema"):
                # Absent validation classes have NaN accuracy (NaN != NaN).
                self.assertEqual(json.dumps(outputs[0][key], sort_keys=True),
                                 json.dumps(p[key], sort_keys=True), key)

    def test_inflation_does_not_credit_secret_extra_noise_or_change_admission(self):
        base = self.run_study()
        inflated = self.run_study(inflation=4/3)
        self.assertEqual(base["per_client_rdp_spent"], inflated["per_client_rdp_spent"])
        self.assertEqual(base["per_client_charges"], inflated["per_client_charges"])
        self.assertEqual(base["attempts"], inflated["attempts"])
        self.assertNotEqual(base["final_model_sha256"], inflated["final_model_sha256"])
        for row in inflated["releases"]:
            self.assertAlmostEqual(row["effective_sigma_over_C"]**2,
                                   row["sigma_over_C"]**2*4/3)
        self.assertTrue(audit_policy_study(inflated)["passed"])
        inflated["releases"][0]["effective_sigma_over_C"] *= 2
        with self.assertRaises(AssertionError):
            audit_policy_study(inflated)

    def test_invalid_inflation_and_backend_are_refused(self):
        for value in (0., .9, True, float("inf"), float("nan"), "1"):
            with self.assertRaises(ValueError):
                self.run_study(inflation=value)
        with self.assertRaises(ValueError):
            DeviceClientRunner("invalid")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_path_returns_cpu_integer_update_and_finite_metrics(self):
        model = copy.deepcopy(self.model)
        out = DeviceClientRunner("mps")(client_id=0, model=model,
            global_params=get_model_params(self.model), dataloader=self.loader,
            epochs=1, lr=.2, clip_norm=.1, num_levels=32768,
            sigma_local_sq=0., job_seed=97)
        self.assertEqual(out.noisy_quantized.device.type, "cpu")
        self.assertEqual(out.noisy_quantized.dtype, torch.int64)
        accuracy, loss, per_class = DeviceEvaluator("mps")(model, DataLoader(self.data))
        self.assertTrue(0 <= accuracy <= 1)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(per_class), 10)


if __name__ == "__main__":
    unittest.main()
