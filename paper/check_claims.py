#!/usr/bin/env python3
"""Check regenerated numerical results against the paper and fixed scientific targets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected"
SEEDS = range(101, 111)
PAPER_FILES = {"table_iii.csv", "table_iii.tex", "table_iii_seed_data.csv",
               "figure_2.csv", "figure_2_seed_data.csv", "figure_3.csv",
               "figure_3_seed_data.csv", "supported_text_metrics.json"}
PLOTS = {f"figure_{n}.{extension}" for n in (2, 3) for extension in ("pdf", "png")}
STUDY_FILES = {"record_cells.csv", "seed_metrics.csv", "ten_seed_summary.csv", "paired_contrasts.csv"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    require(actual == expected, f"{label} expected {expected!r}, found {actual!r}")


def close(actual, expected, label):
    require(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-8),
            f"{label} expected {expected}, found {actual}")


def display(actual, expected, label):
    digits = len(expected.split(".")[1])
    equal(f"{float(actual):.{digits}f}", expected, label)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(path, *keys, count):
    result = {}
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Missing or duplicate headers in {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed row in {path.name}")
            key = tuple(row[k] for k in keys)
            require(key not in result, f"Duplicate {path.name} row {key}")
            result[key] = row
    equal(len(result), count, f"{path.name} row count")
    return result


def check_provenance(paper, study):
    p, s = (load(folder / "PROVENANCE.json") for folder in (paper, study))
    equal(p["schema"], "orbital_moe_paper_artifacts_v1", "paper provenance")
    equal(s["schema"], "orbital_moe_study_reproduction_v1", "study provenance")
    equal(p["seeds"], list(SEEDS), "paper seeds")
    equal(s["statistics"]["seeds"], list(SEEDS), "study seeds")
    equal(p["unique_scientific_cells"], 480, "paper cell count")
    equal(s["record_level_cells_recomputed"], 301, "record-backed study cell count")
    equal(s["source_bound_export_cells"], 580, "study export cell count")
    equal((p["simulations_executed"], s["simulations_executed"]), (False, 0), "evidence scope")
    equal(p["reproducer_sha256"], sha(HERE / "reproduce.py"), "paper generator")
    for name in ("paper/reproduce.py", "paper/reproduce_study.py", "study/reference_catalog.py"):
        equal(s["code_files"][name], sha(HERE.parent / name), name)
    ref = load(HERE.parent / "study/reference_results/CATALOG.json")["catalog_sha256"]
    equal(p["reference_catalog_sha256"], ref, "paper reference catalog")
    equal(s["baseline_catalog_sha256"], ref, "study reference catalog")
    equal(s["retained_record_catalog_sha256"], load(HERE / "study_results/CATALOG.json")["catalog_sha256"],
          "study record catalog")
    has_plots = p["runtime"]["matplotlib"] is not None
    for folder, outputs, names in ((paper, p["outputs"], PAPER_FILES | (PLOTS if has_plots else set())),
                                   (study, s["output_files"], STUDY_FILES)):
        equal(sorted(outputs), sorted(names), f"{folder} output list")
        for name in sorted(names):
            path = folder / name
            require(path.is_file() and not path.is_symlink(), f"Missing file or symlink {path}")
            equal(sha(path), outputs[name]["sha256"], f"{name} SHA-256")
            equal(path.stat().st_size, outputs[name]["bytes"], f"{name} size")
    return has_plots


def check_table(directory):
    targets = indexed(EXPECTED / "table_iii.csv", "arm", count=6)
    table = indexed(directory / "table_iii.csv", "arm", count=6)
    tex = (directory / "table_iii.tex").read_text(encoding="utf8")
    lines = [line.split("&") for line in tex.splitlines() if r"\pm" in line and "&" in line]
    equal(len(lines), 6, "Table III LaTeX rows")
    tex_by_policy = {parts[0].strip(): parts[1:] for parts in lines}
    for key, target in targets.items():
        row = table[key]
        label = target["policy"]
        equal(row["policy"], label, f"Table III {key} label")
        fields = [k for k in target if k not in ("arm", "policy")]
        equal(len(fields), 14, "Table III target fields per policy")
        for field in fields:
            display(row[field], target[field], f"Table III {label} {field}")
        numbers = [target[k] for k in fields]
        tex_rows = [numbers[i:i+2] for i in range(0, 10, 2)] + [[v] for v in numbers[10:]]
        actual = [re.findall(r"[-+]?\d+(?:\.\d+)?", field) for field in tex_by_policy[label]]
        equal(actual, tex_rows, f"Table III LaTeX {label}")
    return {arm: row for (arm,), row in table.items()}


def check_figure(directory, table, number):
    if number == 2:
        group, value, unit, count = "case", "mean_gain_pp", "pp", 30
    else:
        group, value, unit, count = "provider", "mean_completion_pct", "pct", 18
    name = f"figure_{number}.csv"
    targets = indexed(EXPECTED / name, group, "arm", count=count)
    data = indexed(directory / name, group, "arm", count=count)
    for key, target in targets.items():
        row = data[key]
        tag = f"Figure {number} {key}"
        equal(row["policy"], table[target["arm"]]["policy"], f"{tag} label")
        equal(row["n_seeds"], "10", f"{tag} seed count")
        if number == 2:
            close(row["P0_request_share_pct"], target["P0_request_share_pct"], f"{tag} share")
        close(row[value], target[value], f"{tag} {value}")
        close(row["ci95_half_pp"], target["ci95_half_pp"], f"{tag} CI half-width")
        for side, sign in (("low", -1), ("high", 1)):
            bound = float(target[value]) + sign * float(target["ci95_half_pp"])
            close(row[f"ci95_{side}_{unit}"], bound, f"{tag} CI {side}")
    return data


def check_hotspot(directory, table, gains, origins):
    protected, unprotected = "mpo_route_demand_4q", "mpo_no_protection_wait"
    for arm, target in ((protected, "14.7"), (unprotected, "42.8")):
        display(gains["B90", arm]["mean_gain_pp"], target, f"B90 gain {arm}")
    for provider, arm, target in (("P0", "local", "17.5"), ("P0", protected, "33.9"),
                                  ("P0", unprotected, "66.9"), ("P1", unprotected, "86.2"),
                                  ("P2", unprotected, "84.6")):
        display(origins[provider, arm]["mean_completion_pct"], target, f"{provider} {arm}")
    per_seed = indexed(directory / "figure_3_seed_data.csv", "provider", "arm", "seed", count=180)
    for provider in ("P1", "P2"):
        for seed in SEEDS:
            row = per_seed[provider, protected, str(seed)]
            require(int(row["offered"]) == int(row["completed"]) > 0,
                    f"Protected MPO did not complete all {provider} requests at seed {seed}")
    metrics = load(directory / "supported_text_metrics.json")
    equal(metrics["control_message_bytes"], 128, "control message size")
    control = metrics["estimated_query_and_admission_MiB_per_completion"]
    for arm, target in ((protected, "2.0"), ("random", "26.6")):
        value = control[table[arm]["policy"]]
        display(value, target, f"{arm} control MiB/completion")
        close(value, table[arm]["estimated_control_MiB_per_completion"], f"{arm} control CSV")
    equal(metrics["assisting_providers"], ["P1", "P2"], "assisting providers")
    energy = metrics["assisting_provider_dynamic_energy_Wh_across_seeds"]
    increase = metrics["Protected_MPO_assisting_energy_increase_over_Local_first_pct"]
    close(increase, 100 * (energy["Protected MPO"] / energy["Local-first"] - 1), "energy increase")
    display(increase, "47.8", "assisting-provider energy increase (%)")


def check_study(directory):
    targets = indexed(EXPECTED / "study.csv", "case", "arm", count=42)
    seeds = indexed(directory / "seed_metrics.csv", "phase", "case", "arm", "delay_s", "seed", count=580)
    summaries = indexed(directory / "ten_seed_summary.csv", "phase", "case", "arm", "delay_s", "metric", count=232)
    for (case, arm), target in targets.items():
        key = ("core", case, arm, "0.0")
        group = [seeds[key + (str(s),)] for s in SEEDS]
        for field in ("offered", "completed", "foreign_branches"):
            equal(sum(int(r[field]) for r in group), int(target[field]), f"{case} {arm} {field}")
        expected = target["mean_completion_pct"]
        actual = 10 * sum(int(r["completed"]) / int(r["offered"]) for r in group)
        close(actual, expected, f"{case} {arm} seed mean (%)")
        summary = summaries[key + ("completion_pct",)]
        equal(summary["n"], "10", f"{case} {arm} seed count")
        close(summary["mean"], expected, f"{case} {arm} completion (%)")
        close(summaries[key + ("foreign_branches",)]["mean"], int(target["foreign_branches"]) / 10,
              f"{case} {arm} mean foreign branches")
    for case, arm, expected in (("D0.25", "eager", "56.5"), ("D1.00", "eager", "53.8"),
                                ("A0.5", "random", "99.5")):
        display(summaries["core", case, arm, "0.0", "completion_pct"]["mean"], expected, f"{case} {arm}")
    for seed in SEEDS:
        r = seeds["core", "A0.5", "random", "0.0", str(seed)]
        if seed == 105:
            equal((int(r["completed"]), int(r["offered"])), (148, 155), "low-load Random seed 105")
        else:
            equal(r["completed"], r["offered"], f"low-load Random seed {seed}")


def check(paper, study):
    plots = check_provenance(paper, study)
    table = check_table(paper)
    gains = check_figure(paper, table, 2)
    origins = check_figure(paper, table, 3)
    check_hotspot(paper, table, gains, origins)
    check_study(study)
    return {"status": "passed", "table_iii_display_values": 84,
            "figure_2_points_with_intervals": len(gains), "figure_3_bars_with_intervals": len(origins),
            "low_load_and_bandwidth_groups": 42, "hotspot_text_metrics": "passed",
            "plot_file_hashes_checked": plots, "simulations_executed": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", required=True, type=Path, help="Output directory of paper/reproduce.py")
    parser.add_argument("--study", required=True, type=Path, help="Output directory of paper/reproduce_study.py")
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.paper, args.study), indent=2))
    except (KeyError, OSError, ValueError, TypeError, ArithmeticError, csv.Error) as exc:
        parser.exit(2, f"Paper claim check failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
