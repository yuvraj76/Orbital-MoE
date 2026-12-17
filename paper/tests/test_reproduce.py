from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paper_reproduce", PAPER / "reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reproduce
spec.loader.exec_module(reproduce)


def cell(seed, completed, *, offered=100, arm="local", energy=10, latency=10, p95=20):
    service = {"all": {"offered": str(offered), "completed": str(completed),
                       "success_latency_mean_s": str(latency), "success_latency_p95_s": str(p95)}}
    costs = {"completed": str(completed), "dynamic_service_energy_wh": str(energy),
             "boundary_data_bytes": str(2**20), "analytical_control_bytes": "0"}
    return reproduce.Cell("test", seed, arm, f"test_{seed}_{arm}", "fixture", f"requests_{seed}",
                          f"resources_{seed}", service, costs, {})


class NumericalTests(unittest.TestCase):
    def test_paired_intervals_use_same_seed_even_when_rows_are_reordered(self):
        baseline = [cell(seed, 20 + seed - 101) for seed in reproduce.SEEDS]
        candidate = [cell(seed, 30 + seed - 101, arm="eager") for seed in reversed(reproduce.SEEDS)]
        gains = [gain for _, _, gain in reproduce.paired_gains(candidate, baseline)]
        result = reproduce.mean_interval(gains)
        self.assertAlmostEqual(result["mean"], 10)
        self.assertAlmostEqual(result["ci95_half"], 0)

    def test_equal_counts_do_not_establish_matched_inputs(self):
        baseline = [cell(seed, 40) for seed in reproduce.SEEDS]
        candidate = [cell(seed, 50, arm="eager") for seed in reproduce.SEEDS]
        candidate[4] = replace(candidate[4], request_identity="different_realization")
        with self.assertRaisesRegex(reproduce.EvidenceError, "different realized inputs"):
            reproduce.paired_gains(candidate, baseline)

    def test_missing_seed_is_not_silently_dropped(self):
        values = [cell(seed, 40) for seed in reproduce.SEEDS[:-1]]
        cells = {(c.case, c.seed, c.arm): c for c in values}
        with self.assertRaisesRegex(reproduce.EvidenceError, "exactly seeds"):
            reproduce.cohort(cells, "test", "local")

    def test_resource_costs_use_pooled_totals_and_latency_uses_seed_means(self):
        selected = [cell(101, 1, energy=10, latency=10, p95=15),
                    cell(102, 9, energy=18, latency=30, p95=45)]
        result = reproduce.aggregate_costs(selected)
        self.assertAlmostEqual(result["dynamic_energy_Wh_per_completion"], 2.8)
        self.assertNotAlmostEqual(result["dynamic_energy_Wh_per_completion"], 6.0)
        self.assertAlmostEqual(result["mean_latency_s"], 20)
        self.assertAlmostEqual(result["p95_latency_s"], 30)
        self.assertAlmostEqual(result["boundary_data_MiB_per_completion"], .2)

    def test_outputs_must_be_outside_the_source(self):
        with self.assertRaisesRegex(reproduce.EvidenceError, "outside the repository"):
            reproduce.output_directory(reproduce.REPOSITORY / "generated_results")


class ArtifactTests(unittest.TestCase):
    def test_tables_only_matches_paper_values_and_evidence_scope(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_paper_test_", dir=reproduce.REPOSITORY.parent) as tmp:
            out = Path(tmp) / "data"
            provenance = reproduce.reproduce(out, data_only=True)
            rows = {r["policy"]: r for r in reproduce.read_rows(out / "table_iii.csv")}
            self.assertEqual(len(rows), 6)
            self.assertEqual(round(float(rows["Random"]["balanced_2_completion_pct"]), 1), 53.0)
            self.assertEqual(round(float(rows["Protected MPO"]["mean_latency_s"]), 1), 98.3)
            self.assertEqual(round(float(rows["MPO-NoProtection"]["dynamic_energy_Wh_per_completion"]), 2), 2.94)
            self.assertEqual(len(reproduce.read_rows(out / "figure_2.csv")), 30)
            self.assertEqual(len(reproduce.read_rows(out / "figure_3.csv")), 18)
            self.assertEqual(provenance["unique_scientific_cells"], 480)
            self.assertEqual(provenance["cell_counts_by_source_cohort"], {"reference": 354, "federation": 126})
            self.assertFalse(provenance["simulations_executed"])
            self.assertFalse(provenance["raw_records_recomputed"])
            self.assertNotIn("figure_2.pdf", provenance["outputs"])
            text = (out / "table_iii.tex").read_text()
            self.assertIn("MPO-NoProtection", text)
            self.assertNotIn("MPO-NoProtection-Wait", text)
            metrics = json.loads((out / "supported_text_metrics.json").read_text())
            self.assertEqual(round(metrics["Protected_MPO_assisting_energy_increase_over_Local_first_pct"], 1), 47.8)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Plotting dependency is not installed")
    def test_cli_writes_headless_pdf_png_and_output_hashes(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_paper_test_", dir=reproduce.REPOSITORY.parent) as tmp:
            out = Path(tmp) / "figures"
            process = subprocess.run([sys.executable, "-B", str(PAPER / "reproduce.py"), "--output", str(out)],
                                     text=True, capture_output=True, check=False)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            provenance = json.loads((out / "PROVENANCE.json").read_text())
            for stem in ("figure_2", "figure_3"):
                self.assertTrue((out / f"{stem}.pdf").read_bytes().startswith(b"%PDF"))
                self.assertTrue((out / f"{stem}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            for name, record in provenance["outputs"].items():
                self.assertEqual(reproduce.file_sha256(out / name), record["sha256"])


if __name__ == "__main__":
    unittest.main()
