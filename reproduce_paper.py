#!/usr/bin/env python3
"""Recompute the paper results, check published values and optionally run six short simulations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def destination(path):
    path = path.expanduser()
    require(not path.is_symlink(), "Choose a new output directory, outside the checkout")
    path = path.resolve()
    require(path != ROOT and ROOT not in path.parents and path not in ROOT.parents,
            "Output directory must be separate from the checkout")
    require(not path.exists(), f"{path} already exists. Choose a new output directory for a new run")
    return path


def one_row(path, **criteria):
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in criteria.items())]
    require(len(rows) == 1, f"Expected one {criteria} record in {path.name}")
    return rows[0]


def compute(output, plots=False, smoke=False):
    require(sys.version_info >= (3, 10) and not sys.flags.optimize, "Use Python 3.10+ without -O")
    require(sys.platform.startswith("linux"), "Use a Linux system for the reference workflow")
    output = destination(output)
    start = time.monotonic()
    package = ROOT / "MANIFEST_SHA256.json"
    identity = digest(package)
    output.mkdir(parents=True, exist_ok=False)
    paper, study = output / "paper", output / "study"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    runs = []

    def step(label, script, *arguments, json_output=True):
        print(f"  {label}", flush=True)
        cmd = [sys.executable, "-B", str(ROOT / script), *map(str, arguments)]
        t = time.monotonic()
        result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, encoding="utf8",
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        require(result.returncode == 0, f"{script} exited with code {result.returncode}. {result.stdout[-500:]}")
        data = json.loads(result.stdout) if json_output else result.stdout.splitlines()
        if json_output and "status" in data:
            require(data["status"] == "passed", f"{script} did not report success")
        runs.append({"script": script, "arguments": [str(a).replace(str(output), ".") for a in arguments],
                     "seconds": round(time.monotonic() - t, 3),
                     "result": data if script != "paper/reproduce.py" else
                     {k: v for k, v in data.items() if k != "output"}})
        return data

    with tempfile.TemporaryDirectory(prefix="work-", dir=output) as work:
        env.update(TMPDIR=work, MPLCONFIGDIR=work)
        step("Check package and input identities", "verify_package.py", json_output=False)
        artifacts = step("Calculate Table III and Figures 2–3", "paper/reproduce.py", "--output", paper,
                         *([] if plots else ["--tables-only"]))
        require(artifacts["scientific_cells"] == 480 and artifacts["simulations_executed"] is False,
                "Unexpected paper cohort")
        figure = step("Recompute the 126 additional Figure 2 cells", "paper/check_figure2_records.py")
        require(figure["record_level_cells_recomputed"] == 126 and
                figure["record_rows"]["request_records.csv.gz"] == 74286, "Figure 2 record coverage differs")
        evidence = step("Recompute 301 study cells and check 580 matched observations",
                        "paper/reproduce_study.py", "--output", study)
        require(evidence["ten_seed_metric_summaries"] == 232 and evidence["paired_contrasts"] == 160,
                "Incomplete study statistics")
        values = step("Compare numerical results with the paper targets", "paper/check_claims.py",
                      "--paper", paper, "--study", study)
        require(bool(values["plot_file_hashes_checked"]) == plots, "Plot output scope differs")
        if smoke:
            res = step("Run six isolated policy prefixes and match the recorded requests",
                       "paper/check_replay.py", "--output", output / "replay")
            require(res["policy_prefixes"] == 6 and res["full_stream_cells_executed"] == 0, "Replay scope differs")
        step("Recheck the package", "verify_package.py", json_output=False)
    require(digest(package) == identity, "Package changed during reproduction")
    low = one_row(study / "ten_seed_summary.csv", case="A0.5", arm="random", metric="completion_pct", phase="core")
    hotspot = one_row(paper / "table_iii.csv", arm="mpo_route_demand_4q")
    record = {"schema": "orbital_moe_paper_check_v1", "status": "passed", "manifest_sha256": identity,
              "python": platform.python_version(), "platform": platform.platform(), "plots": plots,
              "recomputed_from_retained_evidence": True, "full_stream_cells_executed": 0,
              "policy_prefixes_executed": 6 if smoke else 0, "steps": runs,
              "provenance_sha256": {d.name: digest(d / "PROVENANCE.json") for d in (paper, study)},
              "elapsed_seconds": round(time.monotonic() - start, 3)}
    with (output / "VERIFICATION.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"PASS  Table III (84 values), Figure 2 (30 points), Figure 3 (18 bars), study and text checks")
    print(f"      Random, 0.5 requests/min: {float(low['mean']):.10f}% over ten seeds")
    print(f"      Protected MPO, 90% hotspot: {float(hotspot['hotspot_90_completion_pct']):.1f}%")
    print(f"      Retained results. {record['policy_prefixes_executed']} policy prefixes. 0 full-stream cells run.")
    print(f"      {output / 'VERIFICATION.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, help="New output directory outside the checkout")
    parser.add_argument("--plots", action="store_true", help="Also draw both plots with Matplotlib")
    parser.add_argument("--smoke", action="store_true", help="Also simulate an isolated request under all six policies")
    args = parser.parse_args()
    try:
        compute(args.output, args.plots, args.smoke)
    except (KeyError, ValueError, OSError, TypeError, RuntimeError, csv.Error) as exc:
        parser.exit(2, f"Reproduction failed. {exc}\n")


if __name__ == "__main__":
    main()
