"""Regression tests for accountant/enforcement separation."""

from __future__ import annotations

import math
import copy
import unittest

from asyncddp.privacy import (
    DistributedGDPBudget,
    clt_gdp_epsilon,
    find_clt_gdp_sigma,
)


def _pld_budget(*, enforce: bool) -> DistributedGDPBudget:
    return DistributedGDPBudget(
        n_clients=1_000,
        n_rounds=100,
        n_selected=100,
        buffer_size=200,
        clip_norm=1.0,
        target_epsilon=10.0,
        target_delta=1e-5,
        policy="fixed",
        retirement_threshold_frac=0.0,
        subsampling_rate=0.5,
        subsample_mode="poisson",
        use_pld_safety=True,
        enforce_privacy_cap=enforce,
    )


class AccountantEnforcementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.population = _pld_budget(enforce=False)
        cls.ledger = _pld_budget(enforce=True)

    def test_pld_calibration_is_independent_of_cap_enforcement(self) -> None:
        population, ledger = self.population, self.ledger
        self.assertAlmostEqual(population._fixed_mu_sq, ledger._fixed_mu_sq, places=12)
        sigma_population = population.subsampling_rate / math.sqrt(population._fixed_mu_sq)
        sigma_ledger = ledger.subsampling_rate / math.sqrt(ledger._fixed_mu_sq)
        self.assertAlmostEqual(sigma_population, sigma_ledger, places=12)
        self.assertAlmostEqual(population._get_fixed_pld_epsilon(20), 10.0, delta=2e-2)

    def test_only_enforced_ledger_rejects_charge_after_budget(self) -> None:
        population = copy.deepcopy(self.population)
        ledger = copy.deepcopy(self.ledger)
        for round_index in range(20):
            for budget in (population, ledger):
                mu_sq, _sigma_sq, active, _retired = budget.get_round_params(
                    [0], round_index
                )
                self.assertEqual(active, [0])
                budget.record_round(active, mu_sq, round_index)

        self.assertAlmostEqual(population.get_client_epsilon_pld(0), 10.0, delta=2e-2)
        self.assertAlmostEqual(ledger.get_client_epsilon_pld(0), 10.0, delta=2e-2)

        mu_sq, _sigma_sq, active, retired = population.get_round_params([0], 20)
        self.assertGreater(mu_sq, 0)
        self.assertEqual(active, [0])
        self.assertEqual(retired, [])

        _mu_sq, _sigma_sq, active, retired = ledger.get_round_params([0], 20)
        self.assertEqual(active, [])
        self.assertEqual(retired, [0])

    def test_legacy_policy_mapping_remains_backward_compatible(self) -> None:
        unsafe = DistributedGDPBudget(
            n_clients=10,
            n_rounds=10,
            n_selected=2,
            clip_norm=1.0,
            target_epsilon=10.0,
            target_delta=1e-5,
            policy="unsafe_fixed",
        )
        fixed = DistributedGDPBudget(
            n_clients=10,
            n_rounds=10,
            n_selected=2,
            clip_norm=1.0,
            target_epsilon=10.0,
            target_delta=1e-5,
            policy="fixed",
        )
        self.assertFalse(unsafe.enforce_privacy_cap)
        self.assertTrue(fixed.enforce_privacy_cap)


class FixedRDPRetirementTest(unittest.TestCase):
    def test_zero_margin_retires_before_unaffordable_fixed_rdp_charge(self) -> None:
        budget = DistributedGDPBudget(
            n_clients=1_000, n_rounds=100, n_selected=100,
            buffer_size=200, clip_norm=1.0,
            target_epsilon=10.0, target_delta=1e-5,
            policy="fixed", retirement_threshold_frac=0.0,
            subsampling_rate=0.5, subsample_mode="poisson",
            use_rdp_safety=True, enforce_privacy_cap=True,
        )
        for round_index in range(20):
            self.assertFalse(budget.is_retired(0))
            mu_sq, _sigma_sq, active, _retired = budget.get_round_params(
                [0], round_index
            )
            self.assertEqual(active, [0])
            budget.record_round(active, mu_sq, round_index)
        self.assertLess(budget.get_client_epsilon_rdp(0), 10.0)
        self.assertTrue(budget.is_retired(0))
        _mu_sq, _sigma_sq, active, retired = budget.get_round_params([0], 20)
        self.assertEqual(active, [])
        self.assertEqual(retired, [0])


class CLTCalibrationTest(unittest.TestCase):
    def test_expands_bracket_for_short_small_q_schedule(self) -> None:
        sigma = find_clt_gdp_sigma(5, 0.1, 10.0, 1e-5)
        self.assertLess(sigma, 0.5)
        self.assertAlmostEqual(clt_gdp_epsilon(sigma, 0.1, 5, 1e-5), 10.0, places=7)


if __name__ == "__main__":
    unittest.main()
