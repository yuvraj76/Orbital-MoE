#!/usr/bin/env python3
"""Check the 126 additional Figure 2 cells against retained request and resource records."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DATA = HERE / "figure2_records"
CATALOG_SHA256 = "7bbec2f35fbc49fcf21c1ab9f758e45dff0ec61958447e213cb24776ec6bd45b"
ROWS = {"request_records.csv.gz": 74286, "node_resources.csv.gz": 8316, "link_resources.csv.gz": 16632}

# Use the same record-level accounting as the 301-cell study.
spec = importlib.util.spec_from_file_location("figure2_record_accounting", HERE / "reproduce_study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
paper, require = study.paper, study.require


def verify_catalog(directory=DATA):
    """Check the exact data inventory and each original compressed file before parsing."""
    root = Path(directory)
    names = set(ROWS)
    require(not root.is_symlink() and root.is_dir() and
            {p.name for p in root.iterdir()} == names | {"CATALOG.json"} and
            all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
            "Unexpected Figure 2 record inventory or symlink")
    catalog = study.read(root / "CATALOG.json")
    require(study.digest({k: v for k, v in catalog.items() if k != "catalog_sha256"}) ==
            catalog["catalog_sha256"] == CATALOG_SHA256 and set(catalog["files"]) == names,
            "Figure 2 record catalog identity differs")
    for name, info in catalog["files"].items():
        path = root / name
        require(path.stat().st_size == info["bytes"] and
                paper.file_sha256(path) == info["sha256"] == info["source_member_sha256"] and
                info["source_member"] == "analysis/" + name and info["transformations"] == [],
                "Figure 2 record file differs: " + name)
    return catalog


def check_records():
    catalog = verify_catalog()
    reference, raw = paper.load_verified_tables()
    cohort = reference["cohorts"]["federation"]
    require(catalog["reference_catalog_sha256"] == reference["catalog_sha256"] and
            catalog["source_extraction_sha256"] == cohort["recorded_artifacts"]["extraction"]["sha256"] and
            catalog["source_plan_sha256"] == cohort["recorded_plan_sha256"] and
            catalog["source_sha256"] == cohort["recorded_source_sha256"],
            "Figure 2 record provenance differs")
    tasks = study.unique(cohort["tasks"], "id", "Figure 2 task")
    require(len(tasks) == 126 == catalog["record_level_cells"] == cohort["verified_tasks"] and
            {(t["case"], t["seed"], t["arm"]) for t in tasks.values()} ==
            {(case, seed, arm) for case in catalog["cases"] for seed in catalog["seeds"] for arm in paper.ARMS},
            "Figure 2 condition, seed or policy coverage differs")

    tables = {name: study.grouped(rows) for name, rows in raw["federation"].items()}
    for name, count in ROWS.items():
        info = catalog["files"][name]
        rows = study.rows(DATA / name)
        require(len(rows) == count == info["rows"], "Recorded row count differs: " + name)
        tables[name] = study.grouped(rows)
    require(all(set(rows) == set(tasks) for rows in tables.values()), "Figure 2 record task set differs")

    matched = defaultdict(set)
    for tid, task in tasks.items():
        for name in ROWS:
            require(all(row["input_id"] == task["input_id"] and row["case"] == task["case"] and
                        row["arm"] == task["arm"] and row["seed"] == str(task["seed"]) and
                        row["phase"] == task["phase"] and float(row["stage_overhead_s"]) == task["stage_overhead_s"]
                        for row in tables[name][tid]), "Figure 2 row metadata differs: " + tid)
        _, static, _ = study.recompute_record_cell(task, tables)
        matched[task["case"], task["seed"]].add(study.digest(static))
    require(len(matched) == 21 and all(len(values) == 1 for values in matched.values()),
            "Figure 2 request or resource inputs differ across policies")
    return {"status": "passed", "record_level_cells_recomputed": len(tasks),
            "matched_condition_seed_groups": len(matched), "record_rows": ROWS,
            "catalog_sha256": catalog["catalog_sha256"], "simulations_executed": 0}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        print(json.dumps(check_records(), sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Figure 2 record check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
