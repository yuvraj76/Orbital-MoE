"""Reject invalid event horizons and preserve every planned finite configuration."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "core"))
from fedmoe import config as config_module


class FiniteHorizonTests(unittest.TestCase):
    def fixture(self):
        return copy.deepcopy(config_module.load_config(ROOT / "tests/fixtures/four_node_two_provider.json").raw)

    def test_reject_nonfinite_nonpositive_and_boolean_horizons(self):
        for field in ("arrival_horizon_s", "deadline_s"):
            for value in (float("inf"), float("-inf"), float("nan"), 0, -1, True, False, None, "invalid"):
                with self.subTest(field=field, value=value):
                    raw = self.fixture()
                    raw["experiment"][field] = value
                    with self.assertRaises(RuntimeError):
                        config_module.validate_config(config_module.StudyConfig(raw))

    def test_reject_sum_overflow(self):
        raw = self.fixture()
        raw["experiment"].update(arrival_horizon_s=1e308, deadline_s=1e308)
        with self.assertRaisesRegex(RuntimeError, "Combined experiment horizon"):
            config_module.validate_config(config_module.StudyConfig(raw))

    def test_preserve_all_frozen_finite_inputs(self):
        paths = sorted((ROOT / "design/reference_inputs").glob("*/config.json"))
        self.assertEqual(len(paths), 119)
        for path in paths:
            with self.subTest(input=path.parent.name):
                raw = json.loads(path.read_text())
                frozen = copy.deepcopy(raw)
                configured = config_module.StudyConfig(raw)
                config_module.validate_config(configured)
                self.assertEqual(raw, frozen)
                self.assertEqual(configured.arrival_horizon_s, float(frozen["experiment"]["arrival_horizon_s"]))
                self.assertEqual(configured.deadline_s, float(frozen["experiment"]["deadline_s"]))
                self.assertEqual(configured.safety_horizon_s, configured.arrival_horizon_s + configured.deadline_s)
                self.assertEqual(configured.raw, frozen)


if __name__ == "__main__":
    unittest.main(verbosity=2)
