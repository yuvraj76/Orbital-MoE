import importlib.util
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paper_replay_figure2", PAPER / "replay_figure2.py")
replay = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = replay
spec.loader.exec_module(replay)


class ReplayInputTests(unittest.TestCase):
    def test_exact_recorded_grid_and_all_input_files_are_bound(self):
        plan, manifest, _ = replay.load_plan_and_inputs()
        self.assertEqual(len(plan["tasks"]), 126)
        self.assertEqual(len(manifest["inputs"]), 21)
        expected = {(case, seed, arm) for case in ("B45", "B60", "B75")
                    for seed in range(104, 111) for arm in replay.paper.ARMS}
        self.assertEqual({(t["case"], t["seed"], t["arm"]) for t in plan["tasks"]}, expected)
        self.assertEqual([t["index"] for t in plan["tasks"]], list(range(126)))

    def test_changed_input_is_rejected_before_replay(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_input_test_", dir=replay.ROOT.parent) as tmp:
            root = Path(tmp)
            path = root / "config.json"
            path.write_text('{"seed":104}\n')
            entry = {"path": "config.json", "bytes": path.stat().st_size, "sha256": replay.common.sha(path)}
            self.assertEqual(replay.checked_input(root, entry), path)
            path.write_text('{"seed":105}\n')
            with self.assertRaisesRegex(ValueError, "input bytes changed"):
                replay.checked_input(root, entry)

    def test_recorded_protection_quota_is_accepted_without_changing_it(self):
        plan, _, _ = replay.load_plan_and_inputs()
        tasks = plan["tasks"][:6]
        for task in tasks:
            replay.validate_recorded_treatment(task)
        protected = next(t for t in tasks if t["arm"] == "mpo_route_demand_4q")
        self.assertEqual(protected["quota_fraction"], 0.01)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            replay.validate_recorded_treatment(dict(protected, quota_fraction=None))

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_input_test_", dir=replay.ROOT.parent) as tmp:
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                replay.checked_input(Path(tmp), {"path": "../config.json", "bytes": 1, "sha256": "0" * 64})

    def test_managed_output_symlinks_are_rejected_before_execution(self):
        plan, manifest, tables = replay.load_plan_and_inputs()
        with tempfile.TemporaryDirectory(prefix="orbital_moe_replay_paths_", dir=replay.ROOT.parent) as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            for name in ("attempts", "cells", "probes", "locks"):
                with self.subTest(component=name):
                    output = root / name
                    output.mkdir()
                    (output / name).symlink_to(source, target_is_directory=True)
                    with self.assertRaisesRegex(ValueError, "output symlink"):
                        replay.replay(output, plan["tasks"][0], plan, manifest, tables, {}, prefix=3)
                    self.assertEqual(list(source.iterdir()), [])

    def test_nested_target_and_lock_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_replay_targets_", dir=replay.ROOT.parent) as tmp:
            root = Path(tmp)
            source = root / "source.py"
            source.write_text("VALUE = 'unchanged'\n")
            (root / "locks").mkdir()
            (root / "locks/task.lock").symlink_to(source)
            with self.assertRaisesRegex(ValueError, "output symlink"):
                replay.safe_run_path(root, "locks", "task.lock")
            self.assertEqual(source.read_text(), "VALUE = 'unchanged'\n")

    def test_reused_receipt_must_preserve_full_and_probe_scope(self):
        plan, _, _ = replay.load_plan_and_inputs()
        task = plan["tasks"][0]
        identity = {"test_identity": "fixed"}
        full = {"schema": "orbital_moe_figure2_cell_replay_v1", "status": "passed", "task_id": task["id"],
                "source": identity, "prefix_requests": None, "evidence_mode": "compact", "complete_arrival_stream": True,
                "input_binding": deepcopy(task["expected_input_binding"]),
                "request_identity_sha256": task["expected_request_identity_sha256"],
                "observed_requests": task["expected_input_binding"]["matched_inputs"]["request_count"],
                "reference_comparison": {"status": "passed", "reference_task_id": task["id"],
                                         "reference_cohort": "federation", "service_and_cost_fields_compared": 51}}
        replay.validate_receipt_scope(full, task, identity, prefix=None, mode="compact")
        for key, value in (("complete_arrival_stream", False), ("input_binding", {}),
                           ("request_identity_sha256", "0" * 64), ("reference_comparison", None)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                replay.validate_receipt_scope(dict(full, **{key: value}), task, identity, prefix=None, mode="compact")
        missing_prefix = dict(full)
        del missing_prefix["prefix_requests"]
        with self.assertRaisesRegex(ValueError, "receipt identity"):
            replay.validate_receipt_scope(missing_prefix, task, identity, prefix=None, mode="compact")
        matched = deepcopy(task["expected_input_binding"]["matched_inputs"])
        matched.update(request_count=3, max_requests=3, arrival_stream_digest="1" * 64)
        probe = dict(full, prefix_requests=3, complete_arrival_stream=False, observed_requests=3,
                     request_identity_sha256="2" * 64, reference_comparison=None,
                     input_binding={"matched_inputs": matched, "matched_input_sha256": replay.common.digest(matched)})
        replay.validate_receipt_scope(probe, task, identity, prefix=3, mode="compact")
        for key, value in (("complete_arrival_stream", True), ("reference_comparison", full["reference_comparison"])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                replay.validate_receipt_scope(dict(probe, **{key: value}), task, identity, prefix=3, mode="compact")


if __name__ == "__main__":
    unittest.main()
