"""Negative tests also modify validly hashed results to exercise the numerical checks."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PAPER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_claims", PAPER / "check_claims.py")
claims = importlib.util.module_from_spec(spec)
spec.loader.exec_module(claims)


class ClaimChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="orbital_claims_", dir=PAPER.parent.parent)
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for script, folder, flags in (("reproduce.py", "paper", ["--tables-only"]),
                                      ("reproduce_study.py", "study", [])):
            subprocess.run([sys.executable, "-B", str(PAPER / script), "--output",
                            str(cls.root / folder), *flags], capture_output=True, check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(tmp.cleanup)
        self.paper = shutil.copytree(self.root / "paper", Path(tmp.name) / "paper")
        self.study = shutil.copytree(self.root / "study", Path(tmp.name) / "study")

    def update_hash(self, path):
        receipt = path.parent / "PROVENANCE.json"
        data = claims.load(receipt)
        section = "outputs" if path.parent == self.paper else "output_files"
        data[section][path.name] = {"sha256": claims.sha(path), "bytes": path.stat().st_size}
        receipt.write_text(json.dumps(data), encoding="utf8")

    def change_csv(self, path, field, value, **match):
        with path.open(newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        row = next(r for r in rows if all(r[k] == v for k, v in match.items()))
        self.assertNotEqual(row[field], value)
        row[field] = value
        with path.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.update_hash(path)

    def test_complete_tables_only(self):
        result = claims.check(self.paper, self.study)
        self.assertFalse(result["plot_file_hashes_checked"])
        self.assertEqual(result["status"], "passed")

    def test_edited_output_detected(self):
        with (self.study / "paired_contrasts.csv").open("a", encoding="utf8") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "paired_contrasts.csv SHA-256"):
            claims.check(self.paper, self.study)

    def test_changed_tex_value(self):
        path = self.paper / "table_iii.tex"
        path.write_text(path.read_text(encoding="utf8").replace("53.0", "52.9"), encoding="utf8")
        self.update_hash(path)
        with self.assertRaisesRegex(ValueError, "LaTeX Random"):
            claims.check(self.paper, self.study)

    def test_changed_table_cost(self):
        self.change_csv(self.paper / "table_iii.csv", "dynamic_energy_Wh_per_completion", "3.13", arm="random")
        with self.assertRaisesRegex(ValueError, "Table III Random dynamic_energy"):
            claims.check(self.paper, self.study)

    def test_nonfinite_figure_gain(self):
        self.change_csv(self.paper / "figure_2.csv", "mean_gain_pp", "nan", arm="lf", case="B45")
        with self.assertRaisesRegex(ValueError, "Figure 2 .*mean_gain"):
            claims.check(self.paper, self.study)

    def test_changed_provider_interval(self):
        self.change_csv(self.paper / "figure_3.csv", "ci95_high_pct", "99.9", arm="lf", provider="P1")
        with self.assertRaisesRegex(ValueError, "Figure 3 .*CI high"):
            claims.check(self.paper, self.study)

    def test_changed_control_cost(self):
        path = self.paper / "supported_text_metrics.json"
        data = claims.load(path)
        data["estimated_query_and_admission_MiB_per_completion"]["Random"] = 26.7
        path.write_text(json.dumps(data), encoding="utf8")
        self.update_hash(path)
        with self.assertRaisesRegex(ValueError, "random control"):
            claims.check(self.paper, self.study)

    def test_wrong_low_load_aggregation(self):
        self.change_csv(self.study / "ten_seed_summary.csv", "mean", str(100 * 1505 / 1512),
                        case="A0.5", arm="random", metric="completion_pct", phase="core")
        with self.assertRaisesRegex(ValueError, "A0.5 random completion"):
            claims.check(self.paper, self.study)


if __name__ == "__main__":
    unittest.main()
