"""Writer identities, preprocessing, pilot matching, and explicit no-DP control."""
from __future__ import annotations

import copy
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from asyncddp.federated_emnist import FILES, WriterSplit, load_pilot, split_writers, writer_ids
from asyncddp.model import MnistCNN, count_params
from asyncddp.simulator import FLConfig, make_simulation_trace, run_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "runners"))
from run_federated_emnist_pilot import GRID, PROTOCOL, compare, make_config


class PilotTests(unittest.TestCase):
    def test_compact_end_to_end_model_has_62_outputs(self):
        model = MnistCNN(num_classes=62)
        self.assertEqual(count_params(model), 45054)
        self.assertEqual(tuple(model(torch.zeros(2, 1, 28, 28)).shape), (2, 62))
        self.assertEqual(MnistCNN()(torch.zeros(2, 1, 28, 28)).shape[1], 10)

    def test_writer_split_is_disjoint_reproducible_and_order_independent(self):
        writers = [f"writer-{i}" for i in range(20)]
        split = split_writers(writers, 10, 4)
        self.assertEqual(split, split_writers(writers[::-1], 10, 4))
        self.assertEqual(len(set(split.train + split.validation + split.test)), 20)
        self.assertNotEqual(split.fingerprint(), split_writers(writers, 10, 4, 2).fingerprint())
        for args in ((writers, 20, 1), (writers + writers[:1], 10, 4), (writers, 0, 4)):
            with self.assertRaises(ValueError):
                split_writers(*args)

    def test_protocol_grid_uses_shared_fixed_exact_accounting(self):
        self.assertEqual(len(GRID), 4)
        self.assertEqual(PROTOCOL["horizon"], 100)
        for lr, clip in GRID:
            a, b, c = [make_config(method, lr, clip) for method in
                       ("trusted_curator", "committee", "noiseless_control")]
            for cfg in (a, b, c):
                self.assertEqual(cfg.n_rounds, 100)
                self.assertEqual(cfg.partition, "natural")
                self.assertEqual(cfg.buffering_mode, "in_flight")
                self.assertTrue(cfg.exact_noise and cfg.use_rdp_safety and cfg.enforce_privacy_cap)
                self.assertEqual(cfg.retirement_threshold, 0)
            self.assertTrue(c.experimental_noiseless_control)
            self.assertFalse(a.experimental_noiseless_control or b.experimental_noiseless_control)
            self.assertEqual(a.local_lr, b.local_lr)
        with self.assertRaises(ValueError):
            make_config("committee", .7, .1)

    def test_noiseless_control_cannot_be_selected_as_a_generic_noise_source(self):
        with self.assertRaises(ValueError):
            FLConfig(experimental_noiseless_control=True)
        with self.assertRaises(ValueError):
            FLConfig(mode="distributed_adaptive", noise_share_source="committee",
                     use_rdp_safety=True, exact_noise=True, enforce_privacy_cap=True,
                     spending_policy="fixed", experimental_noiseless_control=True)

    def test_noiseless_simulation_never_calls_aggregate_sampler(self):
        data = TensorDataset(torch.zeros(8, 1, 28, 28), torch.zeros(8, dtype=torch.long))
        loaders = [DataLoader(Subset(data, [2*i, 2*i+1]), batch_size=2) for i in range(4)]
        cfg = FLConfig(n_clients=4, n_selected=1, buffer_size=2, n_rounds=2,
                       mode="distributed_adaptive", dataset="federated_emnist",
                       spending_policy="fixed", retirement_threshold=0,
                       noise_share_source="trusted_curator", use_rdp_safety=True,
                       exact_noise=True, enforce_privacy_cap=True,
                       experimental_noiseless_control=True)
        with patch("asyncddp.simulator.sample_discrete_gaussian") as single, patch(
                "asyncddp.simulator.sample_committee_share_sum") as shares:
            result = run_simulation(cfg, external_loaders=(loaders, DataLoader(data),
                                    "federated_emnist", 62), trace=make_simulation_trace(cfg),
                                    attempt_limit=1)
        single.assert_not_called()
        shares.assert_not_called()
        self.assertEqual(result.noise_multiplier_per_round, [0.0])
        self.assertEqual(result.model_dimension, 45054)

    def test_comparison_rejects_unmatched_data_and_flags_changed_schedules(self):
        def arm(method):
            cfg = make_config(method, .05, .1)
            return {"method": method, "config": asdict(cfg),
                    **{key: "same" for key in ("source_sha256", "data_sha256", "writer_split_sha256",
                       "trace_sha256", "initial_model_sha256", "partition_sha256")},
                    "model_dimension": 45054, "mean_validation_accuracy_last_10": .5,
                    "final_validation_accuracy": .5, "successful_releases": 1,
                    "runtime_seconds": 1, "dp_claim": method != "noiseless_control",
                    "max_accounted_epsilon": None if method == "noiseless_control" else 9.99,
                    "release_attempt_indices": [1], "charged_clients_per_release": [[0]],
                    "contributors_per_release": [[0]], "retired_clients_per_release": [[]],
                    "upload_ids_per_release": [[[0, 0]]],
                    "source_model_versions_per_release": [[0]], "simulated_release_times": [1.0]}
        a, b, c = [arm(m) for m in ("trusted_curator", "committee", "noiseless_control")]
        self.assertTrue(compare(a, b, c)["identical_realised_schedules"])
        bad = copy.deepcopy(b)
        bad["writer_split_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare(a, bad, c)
        b["charged_clients_per_release"] = [[1]]
        self.assertFalse(compare(a, b, c)["noise_only_interpretation_allowed"])
        b = arm("committee")
        b["source_model_versions_per_release"] = [[1]]
        self.assertFalse(compare(a, b, c)["noise_only_interpretation_allowed"])


@unittest.skipUnless(importlib.util.find_spec("h5py"), "requires optional federated-data dependency")
class WriterDataTests(unittest.TestCase):
    def setUp(self):
        import h5py
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        for name in FILES:
            with h5py.File(self.directory / name, "w") as file:
                examples = file.create_group("examples")
                for i in range(6):
                    writer = examples.create_group(f"writer-{i}")
                    pixels = np.ones((2, 28, 28), dtype=np.float32)
                    pixels[:, 3, 7] = i / 10
                    writer["pixels"] = pixels
                    writer["label"] = np.array([i, 61], dtype=np.int32)

    def tearDown(self):
        self.temporary.cleanup()

    def test_real_writer_partition_preserves_polarity_orientation_and_labels(self):
        split = split_writers(writer_ids(self.directory), 3, 1)
        external, meta = load_pilot(self.directory, split, batch_size=2)
        loaders, validation, name, classes = external
        self.assertEqual((name, classes), ("federated_emnist", 62))
        self.assertEqual((meta["train_examples"], meta["validation_examples"]), (6, 2))
        dataset = loaders[0].dataset.dataset
        image, label = dataset[0]
        writer_number = int(split.train[0].split("-")[-1])
        self.assertEqual(int(label), writer_number)
        self.assertAlmostEqual(float(image[0, 3, 7]), writer_number / 10)
        self.assertEqual(float(image[0, 7, 3]), 1.0)
        self.assertEqual(set(dataset.tensors[1].tolist()),
                         {int(w.split("-")[-1]) for w in split.train} | {61})
        self.assertEqual(set(validation.dataset.tensors[1].tolist()),
                         {int(split.validation[0].split("-")[-1]), 61})
        # Explicit local shuffle generators reproduce the first epoch across arms.
        again, _ = load_pilot(self.directory, split, batch_size=2)
        self.assertTrue(torch.equal(next(iter(loaders[0]))[1], next(iter(again[0][0]))[1]))

    def test_overlapping_writer_split_fails_closed(self):
        split = WriterSplit(("writer-0",), ("writer-0",), ("writer-1",), 1)
        with self.assertRaises(ValueError):
            load_pilot(self.directory, split)

    def test_missing_official_test_data_has_no_training_fallback(self):
        (self.directory / FILES[1]).unlink()
        with self.assertRaises(FileNotFoundError):
            writer_ids(self.directory)

    def test_invalid_label_and_pixels_are_rejected(self):
        import h5py
        split = split_writers(writer_ids(self.directory), 3, 1)
        with h5py.File(self.directory / FILES[0], "r+") as file:
            file["examples"][split.train[0]]["label"][0] = 62
        with self.assertRaisesRegex(ValueError, "invalid EMNIST"):
            load_pilot(self.directory, split)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
