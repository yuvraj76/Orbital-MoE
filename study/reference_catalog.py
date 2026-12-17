"""Validate the reference tables, scientific task descriptors and input mappings.

The catalog has its own content identity. Recorded source, plan and receipt
hashes identify the evidence from which these reference tables were obtained.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

HERE = Path(__file__).resolve().parent
REFERENCE_ROOT = HERE / "reference_results"
CATALOG_SHA256 = "012168214a1c7441c834353e0ca073f1228de16b067263383ce73a0a9aea6735"
REFERENCE_SOURCE_SHA256 = "ad90a42869eeccbb1a3bea02ff9ffd118af195ea6a0055e39bc2abb8c2fb48b9"
REFERENCE_PLAN_SHA256 = "575239f0fa49b57a2c9f2c571376a685d14d748631ea535b7a6b215d39e248cc"
FEDERATION_SOURCE_SHA256 = "4ddaed20e4427c789df87ba35fecd254a827b2f12d7e5dcad8abecce83c8fb3e"
FEDERATION_PLAN_SHA256 = "112fede5daa575e4d744cfffe363f85fc4e72d730ce6daca83af6f22e383091a"
TRACE_SHA256 = "ce1909e812873ac3f0de87dae1c0bbf196add945b8fa298696123aa0a4c41513"
TABLES = ("service.csv", "system_costs.csv", "provider_resources.csv", "policy_counters.csv")
ROW_KEYS = {"service.csv": ("home_provider",), "system_costs.csv": (),
            "provider_resources.csv": ("provider",), "policy_counters.csv": ("counter",)}
INPUT_FILES = ("arrivals.csv.gz", "config.json", "metadata.json", "resource_tables.json",
               "static_memory.json", "trace_audit.json")
TASK_KEYS = (
    "arm", "base_policy", "cache_refresh_s", "case", "config_file", "evidence_mode",
    "expected_input_binding", "expected_request_identity_sha256", "experiment", "id",
    "index", "input_id", "max_requests", "phase", "policy_label", "purpose",
    "quota_fraction", "rate_rpm", "seed", "setting_id", "stage_overhead_s", "value",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def task_key(task):
    return (task["phase"], task["case"], int(task["seed"]), task["arm"], float(task["stage_overhead_s"]))


def checked_path(root, relative):
    path = PurePosixPath(relative)
    require(relative and str(path) == relative and not path.is_absolute() and ".." not in path.parts,
            "Unsafe reference catalog path")
    result = root.joinpath(*path.parts)
    require(root in result.resolve().parents and result.is_file() and
            not any(root.joinpath(*path.parts[:index]).is_symlink() for index in range(1, len(path.parts) + 1)),
            "Unsafe reference catalog file")
    return result


def verify_artifact(root, relative, info, description):
    require(valid_digest(info["sha256"]) and type(info["bytes"]) is int and info["bytes"] > 0,
            "Invalid reference artifact descriptor")
    path = checked_path(root, relative)
    require(path.stat().st_size == info["bytes"] and file_sha256(path) == info["sha256"],
            description + " bytes differ")
    return path


def validate_table(path, table, tasks, expected_rows):
    by_id = {task["id"]: task for task in tasks}
    keys, cells = set(), set()
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                "Invalid reference table header")
        count = 0
        for row in reader:
            require(None not in row and None not in row.values(), "Malformed reference table row")
            task = by_id[row["task_id"]]
            cell = task_key(row)
            require(cell == task_key(task) and row["input_id"] == task["input_id"],
                    "Reference row/task metadata differs")
            if "rate_rpm" in row:
                require(float(row["rate_rpm"]) == float(task["rate_rpm"]), "Reference rate differs")
            key = (cell, tuple(row[name] for name in ROW_KEYS[table]))
            require(key not in keys, "Duplicate reference evidence row")
            keys.add(key)
            cells.add(cell)
            count += 1
    require(count == expected_rows and cells == {task_key(task) for task in tasks},
            "Reference table coverage differs")


def load_catalog(root=REFERENCE_ROOT):
    """Return the checked catalog without treating projected tasks as a full plan."""
    root = Path(root).resolve()
    catalog_path = checked_path(root, "CATALOG.json")
    catalog = json.loads(catalog_path.read_text())
    require(catalog["schema"] == "orbital_moe_reference_catalog_v1" and
            digest({k: v for k, v in catalog.items() if k != "catalog_sha256"}) ==
            catalog["catalog_sha256"] == CATALOG_SHA256, "Reference catalog identity differs")
    require(set(catalog["cohorts"]) == {"reference", "federation"}, "Reference cohorts differ")
    expected_files = {"CATALOG.json"}
    for name, count, source_sha, plan_sha in (
        ("reference", 825, REFERENCE_SOURCE_SHA256, REFERENCE_PLAN_SHA256),
        ("federation", 126, FEDERATION_SOURCE_SHA256, FEDERATION_PLAN_SHA256),
    ):
        cohort = catalog["cohorts"][name]
        require(cohort["recorded_source_sha256"] == source_sha and cohort["recorded_plan_sha256"] == plan_sha and
                cohort["recorded_status"] == "COMPLETE" and
                cohort["expected_tasks"] == cohort["verified_tasks"] == count, "Reference cohort identity differs")
        tasks = cohort["tasks"]
        require(cohort["scientific_task_fields"] == list(TASK_KEYS) and len(tasks) == count and
                all(set(task) == set(TASK_KEYS) for task in tasks) and
                [task["index"] for task in tasks] == list(range(count)) and
                len({task["id"] for task in tasks}) == len({task_key(task) for task in tasks}) == count and
                digest(tasks) == cohort["scientific_tasks_sha256"], "Reference scientific tasks differ")
        receipts = cohort["recorded_receipt_sha256_by_task"]
        require(set(receipts) == {task["id"] for task in tasks} and all(valid_digest(v) for v in receipts.values()),
                "Reference receipt coverage differs")
        roles = {"plan", "status", "extraction"} | ({"source_manifest"} if name == "federation" else set())
        require(set(cohort["recorded_artifacts"]) == roles and
                all(valid_digest(v["sha256"]) and type(v["bytes"]) is int and v["bytes"] > 0
                    for v in cohort["recorded_artifacts"].values()), "Recorded evidence identities differ")
        for task in tasks:
            binding = task["expected_input_binding"]
            matched = binding["matched_inputs"]
            require(digest(matched) == binding["matched_input_sha256"] and
                    task["max_requests"] is None and matched["max_requests"] is None and
                    matched["seed"] == task["seed"] and matched["rate_rpm"] == task["rate_rpm"] and
                    type(matched["request_count"]) is int and matched["request_count"] > 0 and
                    matched["trace_sha256"] == TRACE_SHA256 and
                    valid_digest(task["expected_request_identity_sha256"]), "Reference scientific input differs")
        require(set(cohort["tables"]) == set(TABLES), "Reference table set differs")
        for table in TABLES:
            info = cohort["tables"][table]
            relative = name + "_" + table
            require(info["path"] == relative, "Reference table path differs")
            path = verify_artifact(root, relative, info, "Reference table")
            validate_table(path, table, tasks, info["rows"])
            expected_files.add(relative)
    require(catalog["cohorts"]["federation"]["recorded_simulator_source_sha256"] == REFERENCE_SOURCE_SHA256,
            "Reference simulator identity differs")
    by_key = {task_key(task): task for task in catalog["cohorts"]["federation"]["tasks"]}
    inputs = catalog["input_references"]
    require(set(inputs) == {f"B60_s{seed}" for seed in range(104, 111)}, "Reference input set differs")
    for input_id, record in inputs.items():
        seed = record["seed"]
        task = by_key[("core", "B60", seed, "mpo_route_demand_4q", 0.0)]
        require(record["input_id"] == input_id == task["input_id"] and record["case"] == "B60" and
                record["expected_input_binding"] == task["expected_input_binding"] and
                record["expected_request_identity_sha256"] == task["expected_request_identity_sha256"] and
                set(record["files"]) == set(INPUT_FILES), "Reference input descriptor differs")
        require(valid_digest(record["recorded_descriptor"]["sha256"]) and
                record["recorded_descriptor"]["bytes"] > 0, "Recorded input identity differs")
        for name in INPUT_FILES:
            info = record["files"][name]
            relative = str(PurePosixPath("inputs") / input_id / name)
            require(info["path"] == relative, "Reference input path differs")
            verify_artifact(root, relative, info, "Reference input")
            expected_files.add(relative)
    mapping = catalog["nominal_bandwidth_mapping"]
    require(mapping["source_case"] == "B60" and mapping["analysis_case"] == "D1.00" and
            mapping["seeds"] == list(range(104, 111)) and mapping["overlap_seeds"] == [101, 102, 103] and
            mapping["overlap_cell_count"] == len(mapping["overlap_cells"]) == 18 and
            len(mapping["inputs"]) == 7 and {row["seed"] for row in mapping["inputs"]} == set(range(104, 111)),
            "Nominal bandwidth mapping differs")
    for row in mapping["inputs"]:
        source = row["source_input_binding"]
        analysis = row["analysis_input_binding"]
        record = inputs[row["input_id"]]
        require(row["input_id"] == f"B60_s{row['seed']}" and row["source_case"] == "B60" and
                row["analysis_case"] == "D1.00" and source == record["expected_input_binding"] and
                row["request_identity_sha256"] == record["expected_request_identity_sha256"] and
                digest(analysis["matched_inputs"]) == analysis["matched_input_sha256"] and
                {k: v for k, v in source["matched_inputs"].items() if k != "physical_config_sha256"} ==
                {k: v for k, v in analysis["matched_inputs"].items() if k != "physical_config_sha256"},
                "Nominal bandwidth input equivalence differs")
    actual_files = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    require(actual_files == expected_files, "Reference file coverage differs")
    return catalog


def reference_plans(root=REFERENCE_ROOT):
    """Return reference and federation task descriptors with recorded identities."""
    catalog = load_catalog(root)
    return catalog["cohorts"]["reference"], catalog["cohorts"]["federation"]
