"""Hand-worked event traces and stale-source training integration."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from asyncddp.inflight import InFlightScheduler
from asyncddp.client import run_client as actual_run_client
from asyncddp.model import MnistCNN, get_model_params
from asyncddp.simulator import FLConfig, SimulationTrace, make_simulation_trace, run_simulation


class InFlightSchedulerTests(unittest.TestCase):
    def make_scheduler(self):
        durations = np.full((8, 4), 10.0)
        durations[0] = [1, 2, 5, 6]
        return InFlightScheduler(torch.tensor([0.0]), 2, durations, np.zeros_like(durations))

    def test_slow_jobs_keep_their_original_model_and_completion_time(self):
        scheduler = self.make_scheduler()
        first = scheduler.next_buffer()
        self.assertEqual([job.upload_id for job in first.jobs], [(0, 0), (1, 0)])
        self.assertEqual((first.elapsed, first.completed_at), (2, 2))
        scheduler.finish_buffer(torch.tensor([10.0]), 1)
        second = scheduler.next_buffer()
        self.assertEqual([job.upload_id for job in second.jobs], [(2, 0), (3, 0)])
        self.assertEqual((second.elapsed, second.completed_at), (4, 6))
        self.assertEqual([job.model_version for job in second.jobs], [0, 0])
        self.assertTrue(all(torch.equal(job.model_params, torch.tensor([0.0]))
                            for job in second.jobs))
        scheduler.finish_buffer(torch.tensor([20.0]), 2)
        third = scheduler.next_buffer()
        self.assertEqual([job.upload_id for job in third.jobs], [(0, 1), (1, 1)])
        self.assertEqual((third.elapsed, third.completed_at), (6, 12))
        self.assertEqual([job.model_version for job in third.jobs], [1, 1])
        self.assertTrue(all(torch.equal(job.model_params, torch.tensor([10.0]))
                            for job in third.jobs))

    def test_each_buffer_has_distinct_clients_and_no_upload_is_consumed_twice(self):
        scheduler = self.make_scheduler()
        ids = []
        for version in range(5):
            buffer = scheduler.next_buffer()
            self.assertEqual(len({job.client_id for job in buffer.jobs}), len(buffer.jobs))
            ids.extend(job.upload_id for job in buffer.jobs)
            scheduler.finish_buffer(torch.tensor([float(version + 1)]), version + 1)
        self.assertEqual(len(set(ids)), len(ids))

    def test_retirement_cancels_unfinished_jobs_and_prevents_restarts(self):
        scheduler = self.make_scheduler()
        scheduler.next_buffer()
        alive = lambda cid: cid not in (0, 2)
        scheduler.finish_buffer(torch.tensor([1.0]), 1, alive)
        buffer = scheduler.next_buffer(alive)
        self.assertEqual([job.client_id for job in buffer.jobs], [3, 1])
        self.assertEqual([job.model_version for job in buffer.jobs], [0, 1])
        self.assertEqual(scheduler.jobs_cancelled, 1)
        self.assertEqual(scheduler.jobs_started, 5)

    def test_deadline_does_not_open_a_partially_filled_buffer(self):
        scheduler = self.make_scheduler()
        buffer = scheduler.next_buffer(deadline=1.5)
        self.assertTrue(buffer.deadline_reached)
        self.assertEqual(len(buffer.jobs), 1)
        self.assertEqual(buffer.completed_at, 1.5)
        scheduler.finish_buffer(torch.tensor([0.0]), 0, restart=False)

    def test_job_coin_persists_across_other_releases(self):
        durations = np.full((3, 2), 10.0)
        durations[0] = [1, 5]
        scheduler = InFlightScheduler(torch.tensor([0.0]), 1, durations,
                                      np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]]))
        scheduler.next_buffer()
        scheduler.finish_buffer(torch.tensor([1.0]), 1)
        buffer = scheduler.next_buffer()
        self.assertEqual((buffer.jobs[0].client_id, buffer.jobs[0].inclusion_uniform), (1, 0.9))

    def test_processing_order_and_invalid_traces_fail_explicitly(self):
        scheduler = self.make_scheduler()
        with self.assertRaises(RuntimeError):
            scheduler.finish_buffer(torch.tensor([0.0]), 0)
        scheduler.next_buffer()
        with self.assertRaises(RuntimeError):
            scheduler.next_buffer()
        with self.assertRaises(ValueError):
            scheduler.finish_buffer(torch.tensor([4.0]), 4)
        for durations, coins in (([[0, 1]], [[0, 0]]), ([[1, np.inf]], [[0, 0]]),
                                 ([[1, 1]], [[0, 1]]), ([[1, 1]], [[0]])):
            with self.assertRaises(ValueError):
                InFlightScheduler(torch.tensor([0.0]), 1, durations, coins)


class InFlightTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.data = TensorDataset(torch.zeros(8, 1, 28, 28), torch.zeros(8, dtype=torch.long))
        self.loaders = [DataLoader(Subset(self.data, [2*i, 2*i+1]), batch_size=2,
                                   shuffle=True, generator=torch.Generator().manual_seed(77+i))
                        for i in range(4)]
        self.external = (self.loaders, DataLoader(self.data, batch_size=8), "mnist", 10)

    def config(self, **overrides):
        common = dict(
            n_clients=4, n_selected=1, buffer_size=2, n_rounds=100,
            mode="distributed_adaptive", dataset="mnist", seed=7,
            buffering_mode="in_flight", spending_policy="fixed", retirement_threshold=0,
            target_epsilon=10, noise_share_source="trusted_curator", exact_noise=True,
            use_rdp_safety=True, enforce_privacy_cap=True,
            experimental_noiseless_control=True, record_model_deltas=True,
        )
        return FLConfig(**(common | overrides))

    def trace(self):
        durations = np.full((101, 4), 10.0)
        durations[0] = [1, 2, 5, 6]
        return SimulationTrace(np.ones(4), durations, np.zeros_like(durations))

    def test_real_training_uses_fetched_weights_and_records_staleness(self):
        with patch("asyncddp.simulator.run_client", wraps=actual_run_client) as client:
            result = run_simulation(self.config(), external_loaders=self.external,
                                    trace=self.trace(), attempt_limit=3)
        self.assertEqual(result.participants_per_round, [[0, 1], [2, 3], [0, 1]])
        self.assertEqual(result.release_time_per_round, [2, 6, 12])
        self.assertEqual(result.source_model_versions_per_round, [[0, 0], [0, 0], [1, 1]])
        self.assertEqual(result.update_staleness_per_round, [[0, 0], [1, 1], [1, 1]])
        self.assertEqual(result.job_start_times_per_round, [[0, 0], [0, 0], [2, 2]])
        self.assertEqual(result.upload_ids_per_round,
                         [[(0, 0), (1, 0)], [(2, 0), (3, 0)], [(0, 1), (1, 1)]])
        calls = client.call_args_list
        torch.testing.assert_close(calls[2].kwargs["global_params"], calls[0].kwargs["global_params"])
        torch.testing.assert_close(calls[4].kwargs["global_params"],
                                   calls[0].kwargs["global_params"] + result.model_deltas[0])
        self.assertFalse(torch.equal(calls[4].kwargs["global_params"], calls[0].kwargs["global_params"]))
        self.assertLessEqual(max(result.active_accountant_epsilon.values()), 10)
        self.assertEqual(result.jobs_completed, 6)

    def test_deadline_charges_nobody_for_an_incomplete_buffer(self):
        result = run_simulation(self.config(time_budget=1.5), external_loaders=self.external,
                                trace=self.trace(), attempt_limit=3)
        self.assertEqual(result.release_attempt_indices, [])
        self.assertEqual(result.per_client_participation, [0, 0, 0, 0])
        self.assertEqual(result.per_round_time, [1.5])
        self.assertEqual(result.jobs_completed, 1)

    def test_private_curator_and_committee_paths_keep_caps_with_stale_jobs(self):
        for source in ("trusted_curator", "committee"):
            with self.subTest(source=source):
                result = run_simulation(
                    self.config(noise_share_source=source, experimental_noiseless_control=False),
                    external_loaders=self.external, trace=self.trace(), attempt_limit=2)
                self.assertEqual(result.update_staleness_per_round, [[0, 0], [1, 1]])
                self.assertEqual(result.per_client_participation, [1, 1, 1, 1])
                self.assertTrue(all(scale > 0 for scale in result.noise_multiplier_per_round))
                self.assertTrue(torch.isfinite(result.final_model_params).all())
                self.assertLessEqual(max(result.active_accountant_epsilon.values()), 10)

    def test_empty_secret_sample_still_releases_and_charges_eligible_clients(self):
        trace = self.trace()
        trace = SimulationTrace(trace.latency_rates, trace.latency_draws,
                                np.full_like(trace.inclusion_uniforms, 0.9))
        with patch("asyncddp.simulator.run_client", wraps=actual_run_client) as client:
            result = run_simulation(
                self.config(experimental_noiseless_control=False), external_loaders=self.external,
                trace=trace, attempt_limit=1)
        client.assert_not_called()
        self.assertEqual(result.release_attempt_indices, [1])
        self.assertEqual(result.participants_per_round, [[0, 1]])
        self.assertEqual(result.contributors_per_round, [[]])
        self.assertEqual(result.per_client_participation, [1, 1, 0, 0])
        self.assertGreater(result.noise_multiplier_per_round[0], 0)

    def test_discarded_buffers_restart_without_reusing_upload_ids_or_charging(self):
        result = run_simulation(self.config(min_eligible=3), external_loaders=self.external,
                                trace=self.trace(), attempt_limit=3)
        ids = [upload_id for batch in result.completed_uploads_per_attempt for upload_id in batch]
        self.assertEqual(len(ids), 6)
        self.assertEqual(len(set(ids)), 6)
        self.assertEqual(result.per_client_participation, [0, 0, 0, 0])
        self.assertEqual(result.source_model_versions_per_round, [])

    def test_traces_are_job_indexed_and_old_noise_path_cannot_be_used(self):
        trace = make_simulation_trace(self.config())
        self.assertEqual(trace.latency_draws.shape, (101, 4))
        with self.assertRaisesRegex(ValueError, "upload-time client-share"):
            self.config(noise_share_source="clients", experimental_noiseless_control=False)
        with self.assertRaisesRegex(ValueError, "simulation trace"):
            run_simulation(self.config(), external_loaders=self.external,
                           trace=SimulationTrace(np.ones(4), np.ones((100, 4)), np.zeros((100, 4))))

    def test_deferred_training_randomness_is_keyed_by_job_and_restores_loader_state(self):
        model = MnistCNN()
        initial = get_model_params(model)
        loader = self.loaders[0]
        before = loader.generator.get_state()
        args = dict(client_id=0, model=model, global_params=initial, dataloader=loader,
                    epochs=1, lr=.01, clip_norm=1, num_levels=32768, sigma_local_sq=0, job_seed=123)
        torch_before = torch.random.get_rng_state()
        first = actual_run_client(**args)
        self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(before, loader.generator.get_state()))
        torch.rand(17)
        second = actual_run_client(**args)
        self.assertTrue(torch.equal(first.noisy_quantized, second.noisy_quantized))

    def test_fixed_k_shares_are_fixed_before_jobs_and_every_hidden_zero_gets_noise(self):
        trace = self.trace()
        trace = SimulationTrace(trace.latency_rates, trace.latency_draws,
                                np.full_like(trace.inclusion_uniforms, 0.9))
        cfg = self.config(noise_share_source="client_fixed_k", min_eligible=2,
                          experimental_noiseless_control=False)
        with patch("asyncddp.client.sample_discrete_gaussian",
                   side_effect=lambda scale, shape: torch.ones(shape, dtype=torch.long)) as sample, \
             patch("asyncddp.simulator.sample_committee_share_sum") as committee, \
             patch("asyncddp.simulator.sample_discrete_gaussian") as central:
            result = run_simulation(cfg, external_loaders=self.external, trace=trace, attempt_limit=2)
        committee.assert_not_called()
        central.assert_not_called()
        self.assertEqual(sample.call_count, 4)
        scales = [call.args[0] for call in sample.call_args_list]
        self.assertGreater(scales[0], 0)
        self.assertEqual(scales, [scales[0]] * 4)
        self.assertEqual(result.contributors_per_round, [[], []])
        self.assertEqual(result.per_client_participation, [1, 1, 1, 1])
        torch.testing.assert_close(result.released_aggregate_deltas[0],
                                   torch.full_like(result.final_model_params,
                                                   2 * cfg.clip_norm / cfg.num_levels))

    def test_fixed_k_real_updates_and_excluded_uploads_use_the_same_share(self):
        cfg = self.config(noise_share_source="client_fixed_k", min_eligible=2,
                          experimental_noiseless_control=False, excluded_clients={1})
        with patch("asyncddp.client.sample_discrete_gaussian",
                   side_effect=lambda scale, shape: torch.zeros(shape, dtype=torch.long)) as sample, \
             patch("asyncddp.simulator.run_client", wraps=actual_run_client) as train:
            result = run_simulation(cfg, external_loaders=self.external,
                                    trace=self.trace(), attempt_limit=2)
        self.assertEqual(sample.call_count, 4)
        self.assertEqual(train.call_count, 3)
        share = sample.call_args_list[0].args[0]
        self.assertTrue(all(call.args[0] == share for call in sample.call_args_list))
        self.assertTrue(all(call.kwargs["sigma_local_sq"] == share for call in train.call_args_list))
        self.assertLessEqual(max(result.active_accountant_epsilon.values()), 10)

    def test_fixed_k_rejects_undersized_uncapped_or_changing_noise_configuration(self):
        base = dict(noise_share_source="client_fixed_k", min_eligible=2,
                    experimental_noiseless_control=False)
        for change in ({"min_eligible": 1}, {"spending_policy": "minimum"},
                       {"exact_noise": False}, {"noise_overhead": 1.1},
                       {"enforce_privacy_cap": False}, {"use_rdp_safety": False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.config(**(base | change))

    def test_gaussian_reference_bypasses_all_exact_samplers_and_preserves_ledger(self):
        trace = self.trace()
        trace = SimulationTrace(trace.latency_rates, trace.latency_draws,
                                np.full_like(trace.inclusion_uniforms, .9))
        arms = []
        for source in ("committee", "client_fixed_k"):
            cfg = self.config(noise_share_source=source, min_eligible=2,
                              experimental_noiseless_control=False,
                              experimental_gaussian_reference=True)
            with patch("asyncddp.client.sample_discrete_gaussian") as client, \
                 patch("asyncddp.simulator.sample_discrete_gaussian") as central, \
                 patch("asyncddp.simulator.sample_committee_share_sum") as shares:
                result = run_simulation(cfg, external_loaders=self.external,
                                        trace=trace, attempt_limit=2)
            client.assert_not_called()
            central.assert_not_called()
            shares.assert_not_called()
            self.assertEqual(result.per_client_participation, [1, 1, 1, 1])
            self.assertEqual(result.update_staleness_per_round, [[0, 0], [1, 1]])
            self.assertLessEqual(max(result.active_accountant_epsilon.values()), 10)
            self.assertTrue(torch.isfinite(result.final_model_params).all())
            arms.append(result)
        # With zero data signal, normalizing by each arm's reference scale
        # recovers the same standard normals, independently of noise placement.
        for release in range(2):
            normalized = [arm.released_aggregate_deltas[release] /
                          (cfg.clip_norm * arm.noise_multiplier_per_round[release])
                          for arm in arms]
            torch.testing.assert_close(*normalized, rtol=1e-5, atol=1e-6)
        self.assertEqual(arms[0].upload_ids_per_round, arms[1].upload_ids_per_round)

    def test_gaussian_reference_is_separate_from_noiseless_or_legacy_sources(self):
        for change in ({"noise_share_source": "trusted_curator"},
                       {"noise_share_source": "clients", "buffering_mode": "round_selection"},
                       {"experimental_noiseless_control": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.config(**({"experimental_noiseless_control": False,
                                "experimental_gaussian_reference": True} | change))

    def test_equal_noise_real_training_matches_aggregates_and_final_model(self):
        arms = []
        for source in ("committee", "client_fixed_k"):
            cfg = self.config(noise_share_source=source, min_eligible=2,
                              experimental_noiseless_control=False,
                              experimental_gaussian_reference=True,
                              committee_size=8, live_privatisers=8, honest_live_floor=8)
            arms.append(run_simulation(cfg, external_loaders=self.external,
                                       trace=self.trace(), attempt_limit=3))
        first, second = arms
        self.assertEqual(first.noise_multiplier_per_round, second.noise_multiplier_per_round)
        self.assertEqual(first.per_client_participation, second.per_client_participation)
        self.assertEqual(first.upload_ids_per_round, second.upload_ids_per_round)
        self.assertEqual(first.source_model_versions_per_round, second.source_model_versions_per_round)
        self.assertEqual(first.release_accuracies, second.release_accuracies)
        self.assertEqual(first.round_losses, second.round_losses)
        for a, b in zip(first.released_aggregate_deltas, second.released_aggregate_deltas):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(first.final_model_params, second.final_model_params))


if __name__ == "__main__":
    unittest.main()
