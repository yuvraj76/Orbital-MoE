"""Regression checks for the read-only, full-cell evidence comparator."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_fresh as compare


class FreshComparisonTests(unittest.TestCase):
    def test_current_plans_join_to_retained_evidence(self):
        for kind, size, files in (("simulator", 825, 4), ("study", 301, 7), ("figure2", 126, 7)):
            with self.subTest(kind=kind):
                plan, _, tables, _, _ = compare.load_evidence(kind)
                self.assertEqual(len(plan["tasks"]), size)
                found = list(compare.retained_cells(tables, plan["tasks"], {0, 2}))
                self.assertEqual([t["index"] for t, _ in found], [0, 2])
                for task, reference in found:
                    self.assertEqual(len(reference), files)
                    for name, rows in reference.items():
                        self.assertTrue(all(row["task_id"] == task["id"] for row in rows))
                        if name == "request_records.csv.gz":
                            self.assertEqual(compare.common.identity_digest(rows),
                                             task["expected_request_identity_sha256"])

    def test_discrete_mismatch_fails_even_for_one_in_a_billion(self):
        for field in ("counter_value", "completed", "stages_completed", "analytical_control_bytes"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare.compare_field(field, 10000000001, "10000000000", "example")

    def test_continuous_rules_and_nonfinite_values(self):
        compare.compare_field("compute_energy_wh", 0.00000005, 0, "example")
        compare.compare_field("serialized_byte_hops", 10000000001, "10000000000", "example")
        for a, b in [(0.0000002, 0), (5, 4), ("", 0), (float("nan"), 1), (1, "inf")]:
            with self.subTest(actual=a, expected=b), self.assertRaises(ValueError):
                compare.compare_field("latency_s", a, b, "example")

    def test_request_identity_outcomes_and_coverage(self):
        task = {"id": "example", "seed": 105}
        meta = {k: compare.csv_value(v) for k, v in compare.report.metadata(task).items()}
        rows = [{"request_id": "0", "status": "completed", "latency_s": "50.1"},
                {"request_id": "1", "status": "failed", "latency_s": "250.0"}]
        reference = [{**meta, **r} for r in rows]
        name = "request_records.csv.gz"
        self.assertEqual(compare.compare_table(name, rows[::-1], reference, task), (2, 4))
        for bad in ([rows[0]], [rows[1], rows[1]], [dict(rows[0], status="failed"), rows[1]],
                    [dict(rows[0], latency_s="50.5"), rows[1]], [dict(rows[0], unexpected=3), rows[1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare.compare_table(name, bad, reference, task)
        with self.assertRaisesRegex(ValueError, "seed"):
            compare.compare_table(name, rows, reference, dict(task, seed=104))

    def test_prefix_incomplete_or_wrong_input_is_not_a_full_cell(self):
        task = compare.common.read_plan()["tasks"][0]
        binding = deepcopy(task["expected_input_binding"])
        record = {"task_id": task["id"], "status": "passed", "complete_arrival_stream": True,
                  "input_binding": binding, "observed_requests": binding["matched_inputs"]["request_count"],
                  "request_identity_sha256": task["expected_request_identity_sha256"]}
        compare.validate_receipt(record, task)
        for key, value in (("task_id", "other"), ("status", "failed"), ("complete_arrival_stream", False),
                           ("observed_requests", 1), ("request_identity_sha256", "0" * 64),
                           ("input_binding", dict(binding, matched_input_sha256="0" * 64))):
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare.validate_receipt(dict(record, **{key: value}), task)

    def test_missing_or_redirected_cell_is_never_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = {"id": "example"}
            with self.assertRaisesRegex(ValueError, "Missing"):
                compare.checked_directory(root, task)
            self.assertFalse(list(root.iterdir()))
            (root / "probes").mkdir()
            (root / "cells").symlink_to(root / "probes", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                compare.checked_directory(root, task)

    def test_evidence_must_match_requested_task(self):
        rows = [{"task_id": "A"}, {"task_id": "C"}]
        tasks = [{"id": "A", "index": 0}, {"id": "B", "index": 1}]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            list(compare.retained_cells({"service.csv": rows}, tasks, {1}))


if __name__ == "__main__":
    unittest.main()
