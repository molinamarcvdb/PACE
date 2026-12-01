import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "plotting"))
from plot_two_dataset_roc import conditions_for_layout, load_conditions


class SavedRocSourceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.pooled = {
            "unsafe": {"config": {"dataset": "example"}, "seeds": [1],
                       "slow": [-.1], "medium": [.1], "fast": [.9],
                       "shadow_cosines": [-.2, .2]},
            "clt_gdp": {"fast": [.3]},
            "rdp_certified": {"fast": [.2]},
            "pld_fixed": {"fast": [.25]},
        }
        self.controlled = {
            "accountant_mode": "pld", "enforce_privacy_cap": False,
            "config": {"dataset": "example"}, "seeds": [1],
            "canary_records": [
                {"latency_group": "slow", "final_score": -.05},
                {"latency_group": "medium", "final_score": .05},
                {"latency_group": "fast", "final_score": .5},
            ],
        }
        self.save()

    def save(self):
        (self.root / "accountant_canary_pooled_eps10_n1k_example.json").write_text(
            json.dumps(self.pooled))
        (self.root / "intermediate_canary_eps10_n1k_example.json").write_text(
            json.dumps({"pld_population": self.controlled}))

    def test_controlled_population_uses_correct_saved_scores(self):
        pooled, conditions = load_conditions(self.root, "n1k", "example", "controlled")
        self.assertEqual(conditions[0], ("pld_population", "PLD-population"))
        self.assertEqual(pooled["pld_population"]["fast"], [.5])
        self.assertEqual(pooled["pld_population"]["shadow_cosines"], [-.2, .2])
        for key in ("clt_gdp", "rdp_certified", "pld_fixed"):
            self.assertEqual(pooled[key], self.pooled[key])

    def test_original_population_is_not_labelled_as_controlled_pld(self):
        pooled, conditions = load_conditions(self.root, "n1k", "example", "legacy")
        self.assertEqual(pooled, self.pooled)
        self.assertEqual(conditions[0], ("unsafe", "Population"))

    def test_main_layout_selects_only_the_matched_pld_pair(self):
        pooled, conditions = load_conditions(self.root, "n1k", "example", "controlled")
        selected = conditions_for_layout(conditions, "enforcement")
        self.assertEqual(selected, [("pld_population", "Without enforcement"),
                                    ("pld_fixed", "Per-client enforcement")])
        self.assertEqual(pooled[selected[0][0]]["fast"], [.5])
        self.assertEqual(pooled[selected[1][0]]["fast"], [.25])

    def test_main_layout_refuses_the_legacy_uncapped_scores(self):
        _, conditions = load_conditions(self.root, "n1k", "example", "legacy")
        with self.assertRaises(ValueError):
            conditions_for_layout(conditions, "enforcement")

    def test_appendix_layout_preserves_all_four_conditions(self):
        _, conditions = load_conditions(self.root, "n1k", "example", "controlled")
        self.assertEqual(conditions_for_layout(conditions, "accountants"), conditions)
        self.assertEqual(len(conditions), 4)

    def test_changed_setup_or_seeds_are_refused(self):
        for field, value in (("config", {"dataset": "other"}), ("seeds", [2]),
                             ("accountant_mode", "rdp"), ("enforce_privacy_cap", True)):
            with self.subTest(field=field):
                original = self.controlled[field]
                self.controlled[field] = value
                self.save()
                with self.assertRaises(ValueError):
                    load_conditions(self.root, "n1k", "example", "controlled")
                self.controlled[field] = original


if __name__ == "__main__":
    unittest.main()
