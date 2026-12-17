"""Regression and rejection tests for the retained Figure 2 evidence."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

PAPER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_figure2_data", PAPER / "check_figure2_records.py")
records = importlib.util.module_from_spec(spec)
spec.loader.exec_module(records)


class Figure2RecordTests(unittest.TestCase):
    def test_full_record_reconciliation(self):
        result = records.check_records()
        self.assertEqual(result["record_level_cells_recomputed"], 126)
        self.assertEqual(result["matched_condition_seed_groups"], 21)
        self.assertEqual(result["record_rows"]["request_records.csv.gz"], 74286)
        self.assertEqual(result["simulations_executed"], 0)

    def test_altered_member_rejected_even_with_new_local_catalog(self):
        with tempfile.TemporaryDirectory(dir=PAPER.parent.parent) as tmp:
            data = shutil.copytree(records.DATA, Path(tmp) / "records")
            path = data / "request_records.csv.gz"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "file differs"):
                records.verify_catalog(data)
            catalog = records.study.read(data / "CATALOG.json")
            info = catalog["files"][path.name]
            info["bytes"] = path.stat().st_size
            info["sha256"] = info["source_member_sha256"] = records.paper.file_sha256(path)
            del catalog["catalog_sha256"]
            catalog["catalog_sha256"] = records.study.digest(catalog)
            (data / "CATALOG.json").write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, "catalog identity"):
                records.verify_catalog(data)

    def test_numerical_check_rejects_incorrect_terminal_record(self):
        read_rows = records.study.rows

        def altered(path):
            rows = read_rows(path)
            if path.name == "request_records.csv.gz":
                rows[0]["kv_released"] = "0"
            return rows

        with patch.object(records.study, "rows", side_effect=altered):
            with self.assertRaisesRegex(ValueError, "Invalid terminal request"):
                records.check_records()


if __name__ == "__main__":
    unittest.main()
