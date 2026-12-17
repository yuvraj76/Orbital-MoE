"""Exercise the claim index and reporting arithmetic without launching production cells."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_claims", PAPER / "run_claims.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


class ClaimIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = runner.index_jobs()

    def test_exact_source_counts(self):
        expected = {"table3": (300, 0, 0), "figure2": (174, 0, 126), "figure3": (60, 0, 0),
                    "paper": (354, 0, 126), "random": (3, 7, 0), "bandwidth": (108, 210, 42),
                    "all": (465, 217, 126)}
        for label, counts in expected.items():
            selected = runner.select(self.jobs, label)
            by_plan = Counter(j.plan for j in selected)
            self.assertEqual(tuple(by_plan[p] for p in ("simulator", "study", "figure2")), counts)
            self.assertEqual(len({j.task_id for j in selected}), len(selected))

    def test_source_plan_and_nominal_bandwidth_mapping(self):
        selected = runner.select(self.jobs, "bandwidth", case="D1.00", arm="eager")
        self.assertEqual(sorted(j.seed for j in selected), list(range(101, 111)))
        self.assertTrue(all(j.case == ("D1.00" if j.seed < 104 else "B60") for j in selected))
        self.assertEqual(len(runner.select(self.jobs, "figure2", case="B60", arm="eager")), 10)
        self.assertEqual(len(runner.select(self.jobs, "table3", case="D+0.10")), 60)
        self.assertEqual(runner.select(self.jobs, "random", seed=105)[0].index, 219)

    def test_disjoint_shards_recover_every_task(self):
        shards = [runner.select(self.jobs, "paper", arm="eager", shard=f"{i}/7") for i in range(1, 8)]
        self.assertCountEqual([j for shard in shards for j in shard],
                              runner.select(self.jobs, "paper", arm="eager"))
        for invalid in ("0/1", "1/0", "11/11", "1", "-1/5", "1/2/3"):
            with self.assertRaises(ValueError):
                runner.select(self.jobs, "random", shard=invalid)
        with self.assertRaises(ValueError):
            runner.select(self.jobs, "random", arm="local")

    def test_separate_qualification_execution_and_batched_comparison(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_claims_", dir=runner.ROOT.parent) as tmp:
            output = Path(tmp) / "new result"
            q = list(runner.commands(self.jobs, output, "qualify"))
            self.assertEqual([k for k, _, _ in q], ["verify"] + ["qualify"] * 3)
            self.assertIn("--check-inputs", q[-1][1])
            check = list(runner.commands(self.jobs, output, "check"))
            self.assertEqual([len(batch) for _, _, batch in check], [0, 465, 217, 126])
            for job in self.jobs:
                calls = list(runner.commands([job], output, "execute"))
                self.assertEqual([step for step, _, _ in calls], ["verify", "cell", "compare"])
                for _, argv, _ in calls[1:]:
                    self.assertEqual(argv[argv.index("--index") + 1], str(job.index))
                    self.assertNotIn("--prefix-requests", argv)
                    self.assertIn(str(output / runner.PLANS[job.plan][2]), argv)
            self.assertFalse(output.exists())

    def test_no_implicit_execution_and_no_output_for_dry_run(self):
        with tempfile.TemporaryDirectory(prefix="orbital_moe_claims_", dir=runner.ROOT.parent) as tmp, patch.object(runner.subprocess, "run") as run:
            output = Path(tmp) / "never written"
            args = ["--output", str(output), "--seed", "105"]
            with redirect_stderr(io.StringIO()):
                for flags in ([], ["--execute"], ["--execute", "--claim", "random"]):
                    with self.assertRaises(SystemExit):
                        runner.main(args + flags)
            with redirect_stdout(io.StringIO()) as commands:
                runner.main(args + ["--claim", "random", "--dry-run"])
            self.assertIn("--index 219", commands.getvalue())
            self.assertFalse(output.exists())
            run.assert_not_called()

    def test_outputs_are_external(self):
        with self.assertRaises(ValueError):
            runner.output_root(PAPER / "results", self.jobs)
        with tempfile.TemporaryDirectory(prefix="orbital_moe_claims_", dir=runner.ROOT.parent) as tmp:
            (Path(tmp) / "study").symlink_to(PAPER, target_is_directory=True)
            with self.assertRaises(ValueError):
                runner.output_root(Path(tmp), self.jobs)

    def test_aggregation_on_table_fixtures(self):
        # Use the retained tables strictly as test fixtures for the report formulas.
        jobs = runner.select(self.jobs, "paper")
        source = runner.paper.cells_from_tables(*runner.paper.load_verified_tables())
        results = {}
        for j in jobs:
            c = source[j.case, j.seed, j.arm]
            self.assertEqual(c.task_id, j.task_id)
            results[j.task_id] = {"receipt_sha256": "fixture", "completed": c.service["all"]["completed"],
                                  "service": c.service, "costs": c.costs, "resources": c.resources}
        with tempfile.TemporaryDirectory(dir=runner.ROOT.parent) as tmp:
            out = Path(tmp) / "paper"
            with self.assertRaisesRegex(ValueError, "480"):
                runner.write_full_paper(out, jobs[:-1], results)
            self.assertFalse(out.exists())
            with patch.object(runner.paper, "load_verified_tables", side_effect=AssertionError("retained input")):
                self.assertEqual(runner.write_full_paper(out, jobs, results)["targets"], "passed")
            self.assertIn("full-stream simulations", (out / "table_iii.tex").read_text())
            self.assertEqual(len(runner.paper.read_rows(out / "figure_3.csv")), 18)
        _, report = runner.summary(jobs, results)
        self.assertTrue(report["coverage"]["paper"]["complete"])
        self.assertFalse(report["coverage"]["all"]["complete"])
        groups = {(g["case"], g["arm"]): g for g in report["ten_seed_groups"]}
        self.assertEqual(len(groups), 48)
        hotspot = groups["B90", "mpo_route_demand_4q"]
        self.assertEqual(round(hotspot["gain_over_local_pp"]["mean"], 1), 14.7)
        self.assertEqual(round(hotspot["origin_completion_pct"]["P0"]["mean"], 1), 33.9)
        self.assertEqual(round(hotspot["costs"]["p95_latency_s"], 1), 190.8)
        self.assertEqual(round(report["B90_protected_vs_lf_assisting_increase_pct"], 1), 47.8)
        _, subset = runner.summary([j for j in jobs if j.seed != 105], results)
        self.assertEqual(subset["ten_seed_groups"], [])

    def test_failed_or_incomplete_comparisons_never_count(self):
        j = self.jobs[0]
        response = {"schema": "orbital_moe_fresh_comparison_v1", "status": "passed", "plan": j.plan,
                    "compared_cells": 1, "comparator_sha256": runner.paper.file_sha256(PAPER / "compare_fresh.py"),
                    "cells": [dict(runner.asdict(j), offered=j.requests)]}
        results = {}
        runner.collect(results, [j], response)
        self.assertEqual(list(results), [j.task_id])
        for change in ({"status": "failed"}, {"cells": []}, {"cells": [dict(response["cells"][0], seed=90)]}):
            with self.assertRaises(ValueError):
                runner.collect({}, [j], dict(response, **change))


if __name__ == "__main__":
    unittest.main()
