#!/usr/bin/env python3
"""Compare completed full-stream cells to the frozen evidence, without running simulations.

Use the native runners for qualification and execution. This read-only check does
not qualify a machine or certify a campaign. The run directory is the directory
passed to --run (or --output for replay_figure2.py), not an individual cell.
"""
from __future__ import annotations

import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "study"), str(ROOT / "simulator")]

import check_figure2_records as records
import study_common as study
import study_prepare
import preparation
import report
import replay_figure2 as figure2
import reproduce as paper
import reproduce_study as retained
from fedmoe.common import gzip_csv_stream_sha256
from token_observer import verify_token_outputs

common = study.parent
read, require = common.read, common.require
FIGURE2_RECORDS = records.CATALOG_SHA256
STUDY_CATALOG = "03dbe2425186740ff6762315e83d69a286ef2d611c2013eab46d4e87e7815332"

# These match the native report and paper arithmetic checks. Relative tolerance
# absorbs summation order in long floating-point accumulations. Absolute tolerance
# is in the field's own units near zero. Counts and logical control bytes are exact.
REL_TOL = 1e-9
ABS_TOL = 1e-7
CONTINUOUS = set("""
    completion_ratio success_latency_mean_s success_latency_p50_s success_latency_p95_s
    dynamic_service_energy_wh dynamic_wh_per_completion boundary_data_bytes
    serialized_byte_hops boundary_data_bytes_per_completion serialized_byte_hops_per_completion
    analytical_control_bytes_per_completion compute_wait_mean_s link_wait_mean_s
    minimum_active_battery_margin_wh minimum_battery_margin_wh
    compute_capacity_time_utilization compute_capacity_time_idle_fraction
    compute_energy_wh tx_energy_wh rx_energy_wh completion_s latency_s
    compute_busy_s compute_utilization queue_time_weighted_mean final_energy_wh
    minimum_energy_wh minimum_reserve_margin_wh minimum_active_reserve_margin_wh
    background_energy_wh solar_energy_wh busy_s utilization serialized_bytes wait_mean_s
""".split())
KEYS = {"service.csv": "home_provider", "system_costs.csv": None,
        "provider_resources.csv": "provider", "policy_counters.csv": "counter",
        "request_records.csv.gz": "request_id", "node_resources.csv.gz": "node",
        "link_resources.csv.gz": "link_id"}


def csv_value(value):
    return "" if value is None else str(value)


def compare_field(field, actual, expected, context):
    a, b = csv_value(actual), csv_value(expected)
    label = f"{context}/{field}"
    if field in CONTINUOUS and a and b:
        x, y = report.finite(a, label), report.finite(b, label)
        equal = math.isclose(x, y, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    else:
        equal = a == b
    require(equal, f"{label}: fresh={a!r}, retained={b!r}")


def compare_table(name, rows, reference, task):
    """Require the same record keys and columns, then compare every measurement."""
    key = KEYS[name]
    label = f"{task['id']}/{name}"

    def keyed(records):
        result = {}
        for row in records:
            ident = str(row[key]) if key else "system"
            require(ident not in result, f"{label}: duplicate {ident}")
            result[ident] = row
        require(result, f"{label}: no records")
        return result

    observed, expected = keyed(rows), keyed(reference)
    require(observed.keys() == expected.keys(), f"{label}: record IDs differ")
    fields = 0
    metadata = report.metadata(task)
    for ident, row in observed.items():
        ref = expected[ident]
        require(set(ref) == set(metadata) | set(row), f"{label}/{ident}: columns differ")
        for field, value in metadata.items():
            require(csv_value(value) == ref[field], f"{label}/{ident}: wrong retained {field}")
        for field, value in row.items():
            if field != key:
                compare_field(field, value, ref[field], f"{label}/{ident}")
                fields += 1
    return len(observed), fields


def load_evidence(kind):
    """Bind the current plan to the scientific descriptors of the recorded study."""
    study_sha = study.verify_release()
    if kind == "study":
        plan = study.read_plan()
        catalog = retained.verify_catalog()
        original = read(retained.DATA / "PLAN.json")
        require(catalog["catalog_sha256"] == STUDY_CATALOG and
                original["plan_sha256"] == catalog["source_plan_sha256"] ==
                common.digest({k: v for k, v in original.items() if k != "plan_sha256"}),
                "Unexpected retained study catalog or plan")
        # The original runs used a different sealed distribution. These two
        # parent identities are tracked separately from the scientific design.
        def scientific(tasks):
            return [{k: v for k, v in t.items() if k not in ("parent_plan_sha256", "parent_source_sha256")}
                    for t in tasks]
        require(scientific(plan["tasks"]) == scientific(original["tasks"]), "Study tasks differ")
        tables = {name: report.csv_rows(retained.DATA / "analysis" / name) for name in retained.ANALYSIS}
        return plan, study_sha, tables, catalog["catalog_sha256"], original["plan_sha256"]
    if kind == "figure2":
        plan, manifest, tables = figure2.load_plan_and_inputs()
        catalog = records.verify_catalog()
        require(catalog["catalog_sha256"] == FIGURE2_RECORDS and
                catalog["source_plan_sha256"] == plan["recorded_plan_sha256"] and
                catalog["reference_catalog_sha256"] == plan["catalog_sha256"],
                "Unexpected Figure 2 record catalog or plan")
        for name in ("request_records.csv.gz", "node_resources.csv.gz", "link_resources.csv.gz"):
            tables["federation"][name] = report.csv_rows(records.DATA / name)
        return (plan, figure2.source_identity(plan, manifest), tables["federation"],
                plan["catalog_sha256"], plan["recorded_plan_sha256"])
    require(kind == "simulator", "Unsupported plan")
    plan = common.read_plan()
    catalog, tables = paper.load_verified_tables()
    cohort = catalog["cohorts"]["reference"]
    projected = [{k: t[k] for k in cohort["scientific_task_fields"]} for t in plan["tasks"]]
    require(projected == cohort["tasks"], "Simulator and reference tasks differ")
    return plan, study.PARENT_SHA, tables["reference"], catalog["catalog_sha256"], cohort["recorded_plan_sha256"]


def retained_cells(tables, tasks, indices):
    """Read the sealed task-ordered exports one cell at a time, including for --all."""
    streams = {name: groupby(rows, key=lambda r: r["task_id"]) for name, rows in tables.items()}
    last = max(indices)
    for task in tasks:
        if task["index"] > last:
            break
        selected = {}
        for name, stream in streams.items():
            tid, group = next(stream, (None, None))
            require(tid == task["id"], f"{name}: missing or out-of-order evidence for {task['id']}")
            if task["index"] in indices:
                selected[name] = list(group)
        if selected:
            yield task, selected


def validate_receipt(receipt, task):
    require(receipt["status"] == "passed" and receipt["task_id"] == task["id"] and
            receipt["complete_arrival_stream"] is True and
            receipt["input_binding"] == task["expected_input_binding"] and
            receipt["input_binding"]["matched_inputs"]["max_requests"] is None and
            type(receipt["observed_requests"]) is int and
            receipt["observed_requests"] == task["expected_input_binding"]["matched_inputs"]["request_count"] and
            receipt["request_identity_sha256"] == task["expected_request_identity_sha256"],
            "Expected a passed, complete cell with the exact planned input and request identities")


def check_inputs(kind, task, directory, receipt):
    condition = directory / "condition"
    meta = read(condition / "metadata.json")
    expected = task["expected_input_binding"]["matched_inputs"]
    for field, value in expected.items():
        if field != "physical_config_sha256":
            require(meta[field] == value, f"Realized input differs: {field}")
    require(meta["fixed_input_id"] == task["input_id"] and
            meta["scientific_variant"] == meta["diagnostic_arm"] == task["arm"] and
            meta["policies"] == [task["base_policy"]] and meta["evidence_mode"] == receipt["evidence_mode"],
            "Realized policy or input ID differs")
    if kind == "figure2":
        source = figure2.INPUTS / task["input_id"]
        config = read(source / "config.json")
        config["experiment"]["policies"] = [task["base_policy"]]
        require(meta["complete_arrival_stream"] is True and meta["replay_source"] == receipt["source"],
                "Figure 2 metadata differs")
    else:
        source = ROOT / kind / "design" / "reference_inputs" / task["input_id"]
        module = study_prepare if kind == "study" else preparation
        _, config = module.realized_config(task)
        require(receipt["realized_config_sha256"] == meta["config_digest"] and
                receipt["release_sha256"] == meta["release_sha256"] and
                receipt["plan_sha256"] == meta["plan_sha256"], "Cell metadata differs from its receipt")
        for filename in ("resource_tables.json", "static_memory.json", "trace_audit.json"):
            require(read(source / filename) == read(condition / filename), f"Fixed input differs: {filename}")
    require(read(condition / "config.json") == config and common.digest(config) == meta["config_digest"],
            "Realized configuration differs from the planned treatment")
    arrivals = condition / "arrivals.csv.gz"
    require(gzip_csv_stream_sha256(arrivals) == expected["arrival_stream_digest"] and
            common.rows(arrivals) == common.rows(source / "arrivals.csv.gz"), "Arrival stream differs")


def check_figure2(directory, task, receipt, source):
    mode = receipt["evidence_mode"]
    require(mode in ("compact", "full"), "Unrecognized replay evidence mode")
    # Permit comparison on another interpreter without weakening the source bindings.
    identity = dict(source)
    for key in ("python", "implementation"):
        require(isinstance(receipt["source"][key], str) and receipt["source"][key], "Missing replay runtime")
        identity[key] = receipt["source"][key]
    figure2.validate_receipt_scope(receipt, task, identity, prefix=None, mode=mode)
    require(read(directory / "TASK.json") == dict(task, replay_prefix_requests=None, replay_evidence_mode=mode)
            and common.files_hash(directory, ("REPLAY_PASSED.json",)) == receipt["artifact_hashes"]
            and read(directory / "REFERENCE_COMPARISON.json") == receipt["reference_comparison"],
            "Figure 2 replay artifacts differ")
    for name, status in (("VALIDATION", "passed"), ("POLICY_AUDIT", "passed"),
                         ("FINAL_CLOCK_AUDIT", "passed"), ("DEADLINE_AUDIT", "PASS")):
        require(read(directory / (name + ".json"))["status"] == status, f"{name} failed")
    verify_token_outputs(directory / "token_timing")
    summary = read(directory / "condition" / task["base_policy"] / "summary.json")
    signature = {"stream_digests": {k: summary["stream_digests"][k] for k in ("requests", "battery")},
                 "aggregate_stream_digests": summary["aggregate_stream_digests"],
                 "paper_summary_sha256": summary["paper_summary_sha256"],
                 "timing_files": {k: common.sha(directory / "token_timing" / k)
                                  for k in ("requests.csv.gz", "decode_groups.csv.gz")}}
    require(signature == receipt["scientific_signature"], "Figure 2 replay signature differs")


def checked_directory(run, task):
    path = figure2.safe_run_path(run, "cells", task["id"])
    require(path.is_dir() and not any(p.is_symlink() for p in path.rglob("*")),
            f"Missing or unsafe full cell {task['id']}. Prefix probes and partial attempts cannot be compared")
    return path


def compare_cell(kind, run, task, plan, source, reference):
    directory = checked_directory(run, task)
    receipt_path = directory / ("REPLAY_PASSED.json" if kind == "figure2" else "RUN_PASSED.json")
    receipt_sha = common.sha(receipt_path)
    receipt = read(receipt_path)
    validate_receipt(receipt, task)
    if kind == "figure2":
        check_figure2(directory, task, receipt, source)
    else:
        verifier = study if kind == "study" else common
        require(receipt["qualification_prefix"] is None and
                (kind == "study" or receipt["schema"] == "mpo_final_cell_v1"), "Unexpected cell scope or schema")
        verifier.verify_cell(directory, task, source, plan["plan_sha256"])
    check_inputs(kind, task, directory, receipt)
    cell = report.read_cell(directory, task)
    service = list(report.service_rows(cell))
    tables = {"service.csv": service, "system_costs.csv": [cell.costs],
              "provider_resources.csv": cell.providers,
              "policy_counters.csv": [{"counter": k, "counter_value": v}
                                      for k, v in cell.diagnostics["counters"].items()]}
    if kind in ("study", "figure2"):
        tables.update({"request_records.csv.gz": cell.requests.values(),
                       "node_resources.csv.gz": cell.nodes, "link_resources.csv.gz": cell.links})
    require(tables.keys() == reference.keys(), "Incomplete retained table set")
    counts = {name: compare_table(name, rows, reference[name], task) for name, rows in tables.items()}
    require(common.sha(receipt_path) == receipt_sha, "Cell receipt changed during comparison")

    def as_csv(row):
        return {k: csv_value(v) for k, v in row.items()}

    return {"task_id": task["id"], "index": task["index"], "case": task["case"],
            "arm": task["arm"], "seed": task["seed"], "stage_overhead_s": task["stage_overhead_s"],
            "offered": cell.costs["offered"], "completed": cell.costs["completed"],
            "completion_pct": 100 * cell.costs["completed"] / cell.costs["offered"],
            "service": {row["home_provider"]: as_csv(row) for row in service},
            "costs": as_csv(cell.costs), "resources": {row["provider"]: as_csv(row) for row in cell.providers},
            "rows_compared": {name: n for name, (n, _) in counts.items()},
            "fields_compared": sum(n for _, n in counts.values()), "receipt_sha256": receipt_sha,
            "matched_inputs": receipt["input_binding"]["matched_input_sha256"],
            "request_identity": receipt["request_identity_sha256"]}


def compare(kind, run, indices=None):
    run = Path(run).resolve()
    require(sys.version_info >= (3, 10) and not sys.flags.optimize, "Use Python 3.10+ without optimization")
    require(run.is_dir() and run != ROOT and ROOT not in run.parents and run not in ROOT.parents,
            "Provide an existing run directory separate from the repository")
    plan, source, tables, catalog_sha, original_sha = load_evidence(kind)
    tasks = plan["tasks"]
    indices = list(range(len(tasks))) if indices is None else list(indices)
    require(indices and len(set(indices)) == len(indices) and
            all(type(i) is int and 0 <= i < len(tasks) for i in indices),
            f"Choose distinct {kind} indices in 0–{len(tasks) - 1}")
    for i in indices:
        checked_directory(run, tasks[i])
    cells = []
    for task, reference in retained_cells(tables, tasks, set(indices)):
        try:
            cells.append(compare_cell(kind, run, task, plan, source, reference))
        except (KeyError, TypeError, ValueError, RuntimeError, OSError, EOFError) as exc:
            raise ValueError(f"{task['id']}: {exc}") from exc
    require([c["index"] for c in cells] == sorted(indices), "Missing comparisons")
    return {"schema": "orbital_moe_fresh_comparison_v1", "status": "passed", "plan": kind,
            "plan_sha256": plan["plan_sha256"], "recorded_plan_sha256": original_sha,
            "source_sha256": source if kind != "figure2" else source["simulator_release_sha256"],
            "retained_catalog_sha256": catalog_sha, "comparator_sha256": common.sha(__file__),
            "compared_cells": len(cells), "planned_cells": len(tasks),
            "record_level_comparison": kind in ("study", "figure2"),
            "record_catalog_sha256": {"study": STUDY_CATALOG, "figure2": FIGURE2_RECORDS}.get(kind),
            "relative_tolerance": REL_TOL,
            "absolute_tolerance": ABS_TOL, "cells": cells}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, choices=("study", "simulator", "figure2"))
    parser.add_argument("--run", type=Path, required=True, help="External directory holding cells/")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--index", type=int, nargs="+", help="One or more complete native cell indices")
    selection.add_argument("--all", action="store_true", help="Require every cell in the selected plan")
    args = parser.parse_args(argv)
    try:
        result = compare(args.plan, args.run, args.index)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, EOFError) as exc:
        parser.exit(2, f"Fresh comparison failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
