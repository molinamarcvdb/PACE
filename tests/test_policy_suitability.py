"""Public planning, immutable upload noise, prefix caps and matched comparisons."""
from dataclasses import replace
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from asyncddp.model import MnistCNN
from asyncddp.policy_suitability import (
    ARMS, PolicyStudyConfig, PublicHistoryBudget, assignment_order,
    audit_policy_study, run_policy_study,
)
from asyncddp.simulator import SimulationTrace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "runners"))
from run_policy_suitability import experiment_protocol, settings, source_fingerprint
from asyncddp.server import apply_update


class PublicPolicyTests(unittest.TestCase):
    def test_forecast_changes_with_public_history_and_buffer_membership(self):
        cfg = PolicyStudyConfig(n_clients=4, buffer_size=2, horizon=100)
        ledger = PublicHistoryBudget(cfg, 10)
        self.assertAlmostEqual(ledger.plan([0, 1], 0), ledger.plan([2, 3], 0))
        sigma = ledger.plan([0, 1], 0)
        for _ in range(10):
            ledger.record([0, 1], sigma)
        self.assertGreater(ledger.plan([0, 1], 10), ledger.plan([2, 3], 10))
        self.assertEqual(ledger.plan(list(range(4)), 10), ledger.plan([0, 1], 10))

    def test_adaptive_charge_count_is_not_fixed_to_20(self):
        cfg = PolicyStudyConfig(horizon=100)
        ledger = PublicHistoryBudget(cfg, 45054)
        for release in range(100):
            sigma = ledger.plan([0], release)
            ledger.record([0], sigma)
            self.assertLessEqual(ledger.epsilons()[0], cfg.epsilon)
        self.assertEqual(ledger.counts[0], 100)
        self.assertFalse(ledger.alive(0))

    def test_fixed_mean_is_expected_count_not_scheduler_constraint(self):
        ledger = PublicHistoryBudget(PolicyStudyConfig(), 45054)
        sigma = ledger.min_noise(ledger.limit / 20)
        for _ in range(20):
            ledger.record([0], sigma)
        self.assertFalse(ledger.alive(0, sigma))
        before = ledger.spent.copy()
        with self.assertRaises(ValueError):
            ledger.record([0, 1], sigma)
        np.testing.assert_array_equal(ledger.spent, before)

    def test_calibration_is_outward_and_monotone(self):
        ledger = PublicHistoryBudget(PolicyStudyConfig(), 45054)
        values = [ledger.limit / count for count in (1, 20, 100, 1000)]
        sigmas = [ledger.min_noise(value) for value in values]
        self.assertTrue(all(a < b for a, b in zip(sigmas, sigmas[1:])))
        for allowance, sigma in zip(values, sigmas):
            self.assertLessEqual(ledger.cost(sigma), allowance)
        for clients in ([], [0, 0], [-1], [1000]):
            with self.assertRaises(ValueError):
                ledger.record(clients, sigmas[0])

    def test_assignments_preserve_writers_and_reverse_continuous_correlation(self):
        counts = np.ones((30, 62), dtype=int)
        counts[:, 0] = np.arange(30) * 10 + 1
        rates = np.exp(np.linspace(-2, 2, 30))[::-1]
        original = counts.copy()
        fast = assignment_order(counts, rates, "digits_fast", 1)
        slow = assignment_order(counts, rates, "digits_slow", 1)
        independent = assignment_order(counts, rates, "independent", 1)
        for order in (fast, slow, independent):
            self.assertEqual(sorted(order.tolist()), list(range(30)))
            np.testing.assert_array_equal(counts[order].sum(0), counts.sum(0))
        self.assertGreater(np.corrcoef(rates, counts[fast, 0])[0, 1], .8)
        self.assertLess(np.corrcoef(rates, counts[slow, 0])[0, 1], -.8)
        np.testing.assert_array_equal(counts, original)

    def test_predeclared_grid_and_source_hash(self):
        grid = settings([1, 2, 3])
        self.assertEqual(len(grid), 48)
        self.assertEqual(len(set(grid)), 48)
        self.assertEqual(sum(std == 0 for _, _, std, _ in grid), 12)
        self.assertEqual(source_fingerprint(), source_fingerprint())

    def test_two_arm_ema_protocol_keeps_same_seeds_and_privacy_settings(self):
        arms = ("client_fixed_mean", "committee_forecast")
        grid = settings([1, 2, 3], arms)
        self.assertEqual(len(grid), 24)
        self.assertEqual({setting[0] for setting in grid}, set(arms))
        protocol = experiment_protocol(arms, .9)
        self.assertEqual(protocol["config"], experiment_protocol()["config"])
        self.assertFalse(protocol["ema"]["feeds_training"])
        self.assertEqual(protocol["ema"]["decay"], .9)

    def test_model_ema_initializes_from_initial_model_and_accumulates_releases(self):
        initial = torch.tensor([0., 2.])
        delta = torch.tensor([2., -2.])
        params, velocity, ema = apply_update(initial, delta, ema_params=initial, alpha=.5)
        torch.testing.assert_close(params, torch.tensor([2., 0.]))
        torch.testing.assert_close(ema, torch.tensor([1., 1.]))
        params, _, ema = apply_update(params, delta, velocity, ema_params=ema, alpha=.5)
        torch.testing.assert_close(params, torch.tensor([4., -2.]))
        torch.testing.assert_close(ema, torch.tensor([2.5, -.5]))


class PolicyTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = PolicyStudyConfig(n_clients=4, buffer_size=2, horizon=8, num_classes=10)
        data = TensorDataset(torch.zeros(8, 1, 28, 28), torch.zeros(8, dtype=torch.long))
        self.loaders = [DataLoader(Subset(data, [2*i, 2*i+1]), batch_size=2,
                                  shuffle=True, generator=torch.Generator().manual_seed(i)) for i in range(4)]
        self.validation = DataLoader(data, batch_size=8)
        durations = np.full((17, 4), 100.)
        durations[:, :2] = [1., 2.]
        self.trace = SimulationTrace(np.ones(4), durations, np.zeros_like(durations))

    def run_arm(self, arm):
        torch.manual_seed(self.cfg.seed)
        return run_policy_study(self.cfg, arm, self.loaders, self.validation, self.trace,
                                model=MnistCNN(10))

    def test_all_arms_real_training_audit_and_noise_at_job_start(self):
        results = [self.run_arm(arm) for arm in ARMS]
        self.assertEqual(len({p["initial_model_sha256"] for p in results}), 1)
        for payload in results:
            audit = audit_policy_study(payload)
            self.assertTrue(audit["passed"])
            self.assertLessEqual(audit["max_reference_epsilon"], 10)
            self.assertGreater(payload["successful_releases"], 0)
            self.assertEqual(len(payload["releases"][0]["clients"]), 2)
            self.assertFalse(payload["dp_claim"])
        client = results[2]
        starts = {tuple(row["upload_id"]): row for row in client["job_noise_at_start"]}
        for attempt in client["attempts"]:
            for uid, sigma in zip(attempt["upload_ids"], attempt["job_start_sigmas_over_C"]):
                self.assertEqual(sigma, starts[tuple(uid)]["sigma_over_C"])
        # Slow source-version-0 jobs survive multiple releases unchanged.
        slow = [row for row in starts.values() if row["upload_id"][0] >= 2]
        self.assertTrue(slow)
        self.assertTrue(all(row["release_version"] == 0 for row in slow if row["upload_id"][1] == 0))

    def test_audit_rejects_changed_variance_replayed_upload_and_incorrect_counts(self):
        payload = self.run_arm("client_fixed_mean")
        for change in ("variance", "replay", "ledger"):
            changed = copy.deepcopy(payload)
            if change == "variance":
                changed["attempts"][0]["job_start_sigmas_over_C"][0] *= 2
            elif change == "replay":
                changed["attempts"][1]["upload_ids"][0] = changed["attempts"][0]["upload_ids"][0]
            else:
                changed["per_client_charges"][0] += 1
            with self.assertRaises(AssertionError):
                audit_policy_study(changed)

    def test_fixed_baseline_never_forces_completed_upload_waste(self):
        payload = self.run_arm("client_fixed_mean")
        self.assertEqual(audit_policy_study(payload)["completed_unused_uploads"], 0)
        self.assertEqual(max(payload["per_client_charges"]), 4)
        self.assertTrue(payload["retired_at_stop"])

    def test_unenforced_baseline_records_over_cap_charges_without_retirement(self):
        enforced = self.run_arm("client_fixed_mean")
        torch.manual_seed(self.cfg.seed)
        payload = run_policy_study(self.cfg, "client_fixed_mean", self.loaders, self.validation,
                                   self.trace, model=MnistCNN(10), enforce_caps=False)
        audit = audit_policy_study(payload)
        self.assertEqual(payload["successful_releases"], self.cfg.horizon)
        self.assertFalse(payload["retired_at_stop"])
        self.assertGreater(max(payload["per_client_charges"]), max(enforced["per_client_charges"]))
        self.assertGreater(audit["max_reference_epsilon"], self.cfg.epsilon)

    def test_noise_free_baseline_adds_no_noise_and_needs_a_fixed_policy(self):
        torch.manual_seed(self.cfg.seed)
        payload = run_policy_study(self.cfg, "client_fixed_mean", self.loaders, self.validation,
                                   self.trace, model=MnistCNN(10), enforce_caps=False, noise_free=True)
        self.assertTrue(audit_policy_study(payload)["passed"])
        self.assertTrue(all(row["effective_sigma_over_C"] == 0 for row in payload["releases"]))
        changed = copy.deepcopy(payload)
        changed["noise_free"] = False
        with self.assertRaises(AssertionError):
            audit_policy_study(changed)
        with self.assertRaises(ValueError):
            run_policy_study(self.cfg, "committee_forecast", self.loaders, self.validation,
                             self.trace, model=MnistCNN(10), enforce_caps=False)

    def test_model_ema_does_not_change_training_jobs_noise_privacy_or_retirement(self):
        for arm in ("client_fixed_mean", "committee_forecast"):
            plain = self.run_arm(arm)
            torch.manual_seed(self.cfg.seed)
            averaged = run_policy_study(self.cfg, arm, self.loaders, self.validation, self.trace,
                                       model=MnistCNN(10), ema_decay=.9)
            for field in ("initial_model_sha256", "final_model_sha256", "config", "attempts",
                          "per_client_charges", "per_client_rdp_spent", "retired_at_stop",
                          "job_noise_at_start", "successful_releases", "unfinished_upload_ids"):
                self.assertEqual(plain[field], averaged[field], (arm, field))
            for left, right in zip(plain["releases"], averaged["releases"]):
                np.testing.assert_equal(left["per_class_accuracy"], right["per_class_accuracy"])
                self.assertEqual({key: value for key, value in left.items()
                                  if key != "per_class_accuracy"},
                                 {key: value for key, value in right.items()
                                  if key != "per_class_accuracy" and not key.startswith("ema_")})
                self.assertTrue(0 <= right["ema_accuracy"] <= 1)
                self.assertEqual(len(right["ema_per_class_accuracy"]), 10)
            self.assertEqual(audit_policy_study(plain), audit_policy_study(averaged))
            self.assertFalse(averaged["ema"]["feeds_training"])
            self.assertNotEqual(averaged["ema"]["final_model_sha256"], averaged["final_model_sha256"])

    def test_invalid_ema_decays_are_rejected(self):
        for value in (-.1, 1., float("nan"), float("inf"), True, ".9"):
            with self.assertRaises(ValueError):
                run_policy_study(self.cfg, "client_fixed_mean", self.loaders,
                                 self.validation, self.trace, ema_decay=value)

    def test_insufficient_mixed_age_noise_aborts_without_spending_and_retries_new_ids(self):
        cfg = replace(self.cfg, n_clients=10)
        data = TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))
        loader = DataLoader(data)
        durations = np.full((17, 10), 100.)
        durations[:, 0] = .01
        durations[0, 1:] = np.arange(1, 10) * .1
        trace = SimulationTrace(np.ones(10), durations, np.full_like(durations, .99))
        payload = run_policy_study(cfg, "client_forecast", [loader]*10, loader, trace)
        audit = audit_policy_study(payload)
        rejected = [row for row in payload["attempts"] if not row["opened"]]
        self.assertTrue(rejected)
        self.assertEqual(audit["completed_unused_uploads"], 2 * len(rejected))
        self.assertEqual(sum(payload["per_client_charges"]), 2 * payload["successful_releases"])
        self.assertLessEqual(audit["max_reference_epsilon"], cfg.epsilon)


class PlateauRecalibrationTests(unittest.TestCase):
    """Re-planning may lower the capacity multiplier; a flat validation curve shortens the plan."""

    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = PolicyStudyConfig(n_clients=20, buffer_size=4, horizon=30, num_classes=10)
        data = TensorDataset(torch.zeros(40, 1, 28, 28), torch.zeros(40, dtype=torch.long))
        self.loaders = [DataLoader(Subset(data, [2*i, 2*i+1]), batch_size=2) for i in range(20)]
        self.validation = DataLoader(data, batch_size=40)
        durations = np.random.default_rng(3).uniform(1, 2, (61, 20))
        self.trace = SimulationTrace(np.ones(20), durations, np.zeros_like(durations))
        self.policy = {"start_planned_charges": 30, "warmup_releases": 5, "margin": 1.1,
                       "replan_every": 5, "plateau": {"window": 5, "gain": .001, "shrink": .5, "min_left": 3}}

    def study(self, curve, policy=None, **options):
        calls = []

        def evaluator(model, loader):
            calls.append(None)
            return curve(len(calls)), 0., np.zeros(10)

        torch.manual_seed(self.cfg.seed)
        return run_policy_study(self.cfg, "committee_capacity", self.loaders, self.validation, self.trace,
                                model=MnistCNN(10), capacity_policy=policy or self.policy,
                                evaluator=evaluator, **options)

    def test_flat_curve_shortens_the_plan_lowers_noise_and_keeps_caps(self):
        payload = self.study(lambda n: .5)
        plateaus = payload["capacity_plateaus"]
        self.assertTrue(plateaus)
        self.assertEqual(plateaus[0]["release"], 10)
        self.assertLess(plateaus[0]["to"], plateaus[0]["from"])
        self.assertTrue(any(change["to"] < change["from"] for change in payload["capacity_changes"][1:]))
        audit = audit_policy_study(payload)
        self.assertTrue(audit["passed"])
        self.assertLessEqual(audit["max_reference_epsilon"], self.cfg.epsilon + 1e-9)

    def test_rising_curve_keeps_the_full_horizon(self):
        payload = self.study(lambda n: n / 100)
        self.assertEqual(payload["capacity_plateaus"], [])
        self.assertEqual(payload["successful_releases"], self.cfg.horizon)

    def test_plateau_needs_replanning_and_training(self):
        policy = {key: value for key, value in self.policy.items() if key != "replan_every"}
        with self.assertRaises(ValueError):
            self.study(lambda n: .5, policy)
        with self.assertRaises(ValueError):
            run_policy_study(self.cfg, "committee_capacity", [None] * 20, None, self.trace,
                             capacity_policy=self.policy, schedule_only=True)


if __name__ == "__main__":
    unittest.main()
