import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paper_study_test", PAPER / "reproduce_study.py")
study = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = study
spec.loader.exec_module(study)


class StudyEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"seed": seed, "completion_pct": seed / 10, "input_identity_sha256": str(seed), "offered": 50}
                     for seed in range(101, 111)]

    def test_missing_or_duplicate_seed_is_rejected(self):
        for values in (self.rows[:-1], self.rows[:-1] + [self.rows[0]]):
            with self.assertRaisesRegex(ValueError, "exactly seeds"):
                study.exact_seed_group(values)

    def test_pairing_uses_seed_and_actual_request_identity(self):
        candidate = [dict(row, completion_pct=row["completion_pct"] + 7) for row in reversed(self.rows)]
        for value in study.paired_values(candidate, self.rows, "completion_pct"):
            self.assertAlmostEqual(value, 7)
        candidate[0]["input_identity_sha256"] = "different-request-inputs"
        with self.assertRaisesRegex(ValueError, "different request inputs"):
            study.paired_values(candidate, self.rows, "completion_pct")

    def test_changed_catalog_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_study_catalog_", dir=study.ROOT.parent) as tmp:
            catalog = study.read(study.DATA / "CATALOG.json")
            catalog["scope"]["record_level_cells"] = 300
            (Path(tmp) / "CATALOG.json").write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, "catalog identity"):
                study.verify_catalog(tmp)

    def test_changed_source_member_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_study_member_", dir=study.ROOT.parent) as tmp:
            target = Path(tmp)
            (target / "CATALOG.json").write_bytes((study.DATA / "CATALOG.json").read_bytes())
            (target / "PLAN.json").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "file differs: PLAN.json"):
                study.verify_catalog(target)

    def test_complete_record_recomputation_and_artifact_scope(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_study_output_", dir=study.ROOT.parent) as tmp:
            result = study.generate(Path(tmp) / "results")
            self.assertEqual(result["record_level_cells_recomputed"], 301)
            self.assertEqual(result["source_bound_export_cells"], 580)
            self.assertEqual(result["ten_seed_metric_summaries"], 232)
            self.assertEqual(result["paired_contrasts"], 160)
            self.assertEqual(result["simulations_executed"], 0)
            self.assertFalse(result["native_cell_event_histories_revalidated"])
            table = study.rows(Path(tmp) / "results/ten_seed_summary.csv")
            lookup = {(r["phase"], r["case"], r["arm"], r["metric"]): r for r in table if r["delay_s"] == "0.0"}
            self.assertAlmostEqual(float(lookup[("core", "A0.5", "random", "completion_pct")]["mean"]), 99.54838709677419)
            self.assertAlmostEqual(float(lookup[("core", "D0.25", "eager", "completion_pct")]["mean"]), 56.480066396304615)
            self.assertAlmostEqual(float(lookup[("core", "D1.00", "eager", "completion_pct")]["mean"]), 53.75608095751718)
            for name, info in result["output_files"].items():
                self.assertEqual(study.paper.file_sha256(Path(tmp) / "results" / name), info["sha256"])

    def test_output_symlinks_cannot_modify_a_source_file(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_study_symlink_", dir=study.ROOT.parent) as tmp:
            root = Path(tmp)
            source = root / "source.py"
            original = b"VALUE = 'preserve this source'\n"
            source.write_bytes(original)
            for name in ("seed_metrics.csv", "PROVENANCE.json"):
                with self.subTest(artifact=name):
                    output = root / name.replace(".", "_")
                    output.mkdir()
                    (output / name).symlink_to(source)
                    with self.assertRaisesRegex(ValueError, "output symlink"):
                        study.generate(output)
                    self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
