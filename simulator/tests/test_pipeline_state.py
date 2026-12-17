"""Failure and resume checks for metadata status and release integrity."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common
import run


class PipelineState(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.task = {"id": "test", "index": 0, "expected_input_binding": {"matched_inputs": {}}}
        self.plan = {"plan_sha256": "plan", "tasks": [self.task]}
        self.cell = self.root / "cells/test"
        common.write(self.cell / "TASK.json", self.task)
        self.receipt = {"status": "passed", "task_id": "test", "release_sha256": "release",
                        "plan_sha256": "plan", "complete_arrival_stream": True,
                        "input_binding": self.task["expected_input_binding"]}
        common.write(self.cell / "RUN_PASSED.json", self.receipt)

    def tearDown(self):
        self.temp.cleanup()

    def test_runs_outside_the_entire_repository(self):
        for path in (ROOT, ROOT.parent, ROOT.parent / "paper" / "run", ROOT.parent / "results"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "separate"):
                run.safe_run_root(path)

    def test_prefix_and_stale_receipts_never_appear_complete(self):
        for field, value in (("complete_arrival_stream", False), ("release_sha256", "old"),
                             ("plan_sha256", "old"), ("status", "failed")):
            with self.subTest(field=field):
                common.write(self.cell / "RUN_PASSED.json", {**self.receipt, field: value})
                status = run.metadata_status(self.root, self.plan, "release")
                self.assertEqual(status["unverified_indices"], [0])

    def test_full_report_rejection_persists_until_new_receipt(self):
        old_sha = common.sha(self.cell / "RUN_PASSED.json")
        common.write(self.root / "STATUS.json", {"release_sha256": "release", "plan_sha256": "plan",
            "unverified_indices": [0], "receipt_sha256_by_task": {"test": old_sha}})
        self.assertEqual(run.metadata_status(self.root, self.plan, "release")["unverified_indices"], [0])
        common.write(self.cell / "RUN_PASSED.json", {**self.receipt, "attempt_id": "new"})
        self.assertEqual(run.metadata_status(self.root, self.plan, "release")["verified_indices"], [0])

    def test_absent_receipt_never_appears_verified(self):
        (self.cell / "RUN_PASSED.json").unlink()
        self.assertEqual(run.metadata_status(self.root, self.plan, "release")["verified_indices"], [])

    def test_malformed_aggregate_status_cannot_trigger_cell_replacement(self):
        for data in ('{"status":', '[]', '{"unverified_indices": "all"}'):
            with self.subTest(status=data):
                (self.root / "STATUS.json").write_text(data)
                with self.assertRaises(ValueError):
                    run.metadata_status(self.root, self.plan, "release")
                with patch.object(run, "qualified"), patch.object(run, "execute_one") as execute:
                    with self.assertRaises(ValueError):
                        run.cell(self.root, self.plan, "release", 0)
                    execute.assert_not_called()
                self.assertTrue((self.cell / "RUN_PASSED.json").is_file())
                self.assertFalse((self.root / "attempts/rejected").exists())

    def test_unsealed_full_stream_cannot_create_production_receipt(self):
        out = self.root / "unsealed"
        with self.assertRaisesRegex(ValueError, "Unsealed execution"):
            run.execute_one(self.task, out, "unverified", "plan", verify_source=False)
        self.assertFalse(out.exists())

    def test_retry_replaces_report_rejected_receipt_instead_of_skipping(self):
        common.write(self.root / "STATUS.json", {"release_sha256": "release", "plan_sha256": "plan",
            "unverified_indices": [0], "receipt_sha256_by_task": {
                "test": common.sha(self.cell / "RUN_PASSED.json")}})
        executed = []
        def execute(task, target, release, plan):
            target.mkdir(parents=True)
            common.write(target / "TASK.json", task)
            common.write(target / "RUN_PASSED.json", {**self.receipt, "attempt_id": "rerun"})
            executed.append(task["index"])
        with patch.object(run, "qualified"), patch.object(run, "execute_one", side_effect=execute), \
                patch.object(common, "verify_cell", return_value=self.receipt):
            run.cell(self.root, self.plan, "release", 0)
            self.assertEqual(executed, [0])
            self.assertEqual(len(list((self.root / "attempts/rejected").iterdir())), 1)
            run.cell(self.root, self.plan, "release", 0)
            self.assertEqual(executed, [0])

    def test_manifest_rejects_mutated_or_unbound_source(self):
        root = self.root / "release"
        root.mkdir()
        code = root / "engine.py"
        code.write_text("VALUE = 1\n")
        files = {"engine.py": {"sha256": common.sha(code), "bytes": code.stat().st_size}}
        manifest = {"schema": "mpo_final_release_v1", "release": "1.24.0", "files": files,
                    "files_sha256": common.digest(files)}
        common.write(root / "RELEASE_MANIFEST.json", manifest)
        self.assertEqual(common.verify_release(root), common.digest(files))
        code.write_text("VALUE = 2\n")
        with self.assertRaises(ValueError):
            common.verify_release(root)
        code.write_text("VALUE = 1\n")
        (root / "unbound.py").write_text("VALUE = 3\n")
        with self.assertRaises(ValueError):
            common.verify_release(root)


if __name__ == "__main__":
    unittest.main()
