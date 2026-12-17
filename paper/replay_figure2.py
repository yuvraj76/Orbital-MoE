#!/usr/bin/env python3
"""Replay one of the 126 additional Figure 2 cells with the shared simulator."""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import sys
import tempfile
import time
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIMULATOR = ROOT / "simulator"
INPUTS = HERE / "figure2_inputs"


def module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = module_from_path("figure2_simulator_common", SIMULATOR / "common.py")
paper = module_from_path("figure2_paper_reproduce", HERE / "reproduce.py")


def checked_input(root, entry):
    rel = PurePosixPath(entry["path"])
    common.require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe Figure 2 input path")
    path = Path(root).joinpath(*rel.parts)
    common.require(Path(root).resolve() in path.resolve().parents and not path.is_symlink() and
                   path.is_file() and path.stat().st_size == entry["bytes"] and common.sha(path) == entry["sha256"],
                   "Figure 2 input bytes changed: " + entry["path"])
    return path


def validate_recorded_treatment(task):
    quota = 0.01 if task["arm"] == "mpo_route_demand_4q" else None
    common.require(task["arm"] in paper.ARMS and task["quota_fraction"] == quota and
                   task["stage_overhead_s"] == 0 and task["cache_refresh_s"] == 0,
                   "Unexpected Figure 2 treatment")


def safe_run_path(output, *parts):
    """Keep every managed output component inside the external run directory."""
    output = Path(output).resolve()
    path = output
    for part in parts:
        common.require(part not in ("", ".", "..") and Path(part).name == part, "Unsafe replay output component")
        path = path / part
        common.require(not path.is_symlink(), "Refusing a replay output symlink: " + str(path))
    common.require(output in path.resolve().parents, "Replay output escapes its run directory")
    return path


def validate_run_directory(output):
    for name in ("attempts", "cells", "probes", "locks"):
        path = safe_run_path(output, name)
        common.require(not path.exists() or path.is_dir(), "Replay output component is not a directory: " + name)


def load_plan_and_inputs():
    catalog, tables = paper.load_verified_tables()
    plan = common.read(HERE / "figure2_plan.json")
    common.require(plan["schema"] == "orbital_moe_figure2_replay_plan_v1" and
                   common.digest({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"],
                   "Figure 2 replay plan identity differs")
    cohort = catalog["cohorts"]["federation"]
    common.require(plan["catalog_sha256"] == catalog["catalog_sha256"] and
                   plan["recorded_plan_sha256"] == cohort["recorded_plan_sha256"] and
                   plan["scientific_tasks_sha256"] == cohort["scientific_tasks_sha256"] and
                   plan["tasks"] == cohort["tasks"] and
                   plan["task_count"] == len(plan["tasks"]) == 126 and plan["input_count"] == 21,
                   "Figure 2 task cohort differs from the verified reference catalog")
    manifest = common.read(INPUTS / "INPUTS.json")
    common.require(manifest["schema"] == "orbital_moe_figure2_replay_inputs_v1" and
                   manifest["plan_sha256"] == plan["plan_sha256"] and
                   common.digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}) == manifest["manifest_sha256"],
                   "Figure 2 input manifest identity differs")
    common.require(set(manifest["inputs"]) == {t["input_id"] for t in plan["tasks"]}, "Figure 2 input coverage differs")
    expected_paths = {"INPUTS.json"}
    for task in plan["tasks"]:
        validate_recorded_treatment(task)
        info = manifest["inputs"][task["input_id"]]
        common.require(info["case"] == task["case"] and info["seed"] == task["seed"] and
                       info["expected_input_binding"] == task["expected_input_binding"] and
                       info["expected_request_identity_sha256"] == task["expected_request_identity_sha256"] and
                       set(info["files"]) == {"config.json", "arrivals.csv.gz"}, "Figure 2 input descriptor differs")
        for entry in info["files"].values():
            if entry["path"] not in expected_paths:
                checked_input(INPUTS, entry)
                expected_paths.add(entry["path"])
    common.require({p.relative_to(INPUTS).as_posix() for p in INPUTS.rglob("*") if p.is_file()} == expected_paths,
                   "Unexpected Figure 2 input files")
    return plan, manifest, tables


def source_identity(plan, manifest):
    dependencies = [Path(__file__), HERE / "reproduce.py", HERE / "figure2_plan.json", INPUTS / "INPUTS.json",
                    ROOT / "study/reference_catalog.py", ROOT / "study/reference_results/CATALOG.json"]
    dependencies += [ROOT / "study/reference_results" / f"{cohort}_{table}"
                     for cohort in ("reference", "federation") for table in paper.TABLES]
    dependencies += [INPUTS / entry["path"] for info in manifest["inputs"].values() for entry in info["files"].values()]
    return {"simulator_release_sha256": common.verify_release(),
            "replay_dependencies_sha256": {path.relative_to(ROOT).as_posix(): common.sha(path) for path in dependencies},
            "plan_sha256": plan["plan_sha256"], "input_manifest_sha256": manifest["manifest_sha256"],
            "catalog_sha256": plan["catalog_sha256"],
            "python": platform.python_version(), "implementation": platform.python_implementation()}


def request_identity(cfg, env, templates, arrivals):
    records = []
    for rid, arrival in enumerate(arrivals):
        template = templates[arrival.template_index]
        values = {"request_id": rid, "arrival_s": arrival.arrival_s, "deadline_s": arrival.arrival_s + cfg.deadline_s,
                  "source_node": arrival.source_node, "home_provider": env.node(arrival.source_node).provider,
                  "template_id": template.template_id, "trace_id": template.trace_id,
                  "stages_total": len(template.stages),
                  "kv_bytes": (template.prompt_tokens + template.decode_tokens) * int(cfg.raw["memory"]["kv_bytes_per_context_token"])}
        records.append({key: str(value) for key, value in values.items()})
    return records, common.digest(records)


def prepare(task, manifest, output, *, prefix=None, mode="compact"):
    from mpo_diag.experiment import prepare_condition
    common.require(prefix is None or type(prefix) is int and prefix > 0, "Probe request count must be positive")
    common.require(mode in ("full", "compact"), "Unknown evidence mode")
    info = manifest["inputs"][task["input_id"]]
    original = common.read(checked_input(INPUTS, info["files"]["config.json"]))
    config = deepcopy(original)
    config["experiment"]["policies"] = [task["base_policy"]]
    validate_recorded_treatment(task)
    spec = dict(task, config_file="config.json", max_requests=prefix, evidence_mode=mode)
    with tempfile.TemporaryDirectory(prefix="figure2_input_", dir=Path(output).parent) as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        (tmp / "data/mixtral_traces.jsonl").symlink_to(SIMULATOR / "data/mixtral_traces.jsonl")
        common.write(tmp / "config.json", config)
        cfg, env, templates, arrivals, metadata, binding = prepare_condition(tmp, spec, output)
    expected = task["expected_input_binding"]["matched_inputs"]
    observed = binding["matched_inputs"]
    varying = {"arrival_stream_digest", "max_requests", "request_count"} if prefix is not None else set()
    common.require(set(observed) == set(expected) and all(observed[k] == expected[k] for k in set(expected) - varying),
                   "Regenerated Figure 2 physical/workload input differs: " + task["input_id"])
    reference = common.rows(checked_input(INPUTS, info["files"]["arrivals.csv.gz"]))
    common.require(common.rows(Path(output) / "arrivals.csv.gz") == (reference if prefix is None else reference[:prefix]),
                   "Regenerated Figure 2 arrival stream differs")
    identities, identity_hash = request_identity(cfg, env, templates, arrivals)
    if prefix is None:
        common.require(binding == task["expected_input_binding"] and identity_hash == task["expected_request_identity_sha256"],
                       "Full-stream Figure 2 input identity differs")
    metadata.update(replay_scope="figure2_extension", scientific_variant=task["arm"], fixed_input_id=task["input_id"],
                    evidence_architecture=("incremental_gzip_semantic_hash_bounded_live_state" if mode == "full" else
                                           "compact_sufficient_statistics_count_only_high_volume_streams"))
    common.write(Path(output) / "metadata.json", metadata)
    return cfg, env, templates, arrivals, metadata, binding, identities, identity_hash


def validate_inputs(output, plan, manifest, identity):
    seen = {}
    for task in plan["tasks"]:
        if task["input_id"] in seen:
            continue
        with tempfile.TemporaryDirectory(prefix="check_input_", dir=output) as tmp:
            result = prepare(task, manifest, Path(tmp) / "condition")
            seen[task["input_id"]] = {"input_binding": result[5], "request_identity_sha256": result[7], "requests": len(result[3])}
    common.require(len(seen) == 21 and source_identity(plan, manifest) == identity, "Source changed during input validation")
    receipt = {"schema": "orbital_moe_figure2_input_check_v1", "status": "passed", "source": identity,
               "verified_input_sets": len(seen), "simulations_executed": 0, "inputs": seen}
    common.write(safe_run_path(output, "INPUTS_VALIDATED.json"), receipt)
    return receipt


def compare_reference(cell, task, tables, native_report):
    expected_service = {r["home_provider"]: r for r in tables["federation"]["service.csv"] if r["task_id"] == task["id"]}
    expected_cost = next(r for r in tables["federation"]["system_costs.csv"] if r["task_id"] == task["id"])
    comparisons = 0
    for row in native_report.service_rows(cell):
        expected = expected_service[str(row["home_provider"])]
        for key, value in row.items():
            if key == "home_provider":
                continue
            if value is None:
                common.require(expected[key] == "", "Reference missingness differs: " + key)
            else:
                paper.close(expected[key], value, "replayed service: " + key)
            comparisons += 1
    for key, value in cell.costs.items():
        if value is None:
            common.require(expected_cost[key] == "", "Reference missingness differs: " + key)
        else:
            paper.close(expected_cost[key], value, "replayed cost: " + key)
        comparisons += 1
    return {"status": "passed", "service_and_cost_fields_compared": comparisons,
            "reference_task_id": task["id"], "reference_cohort": "federation"}


def execute(task, stage, plan, manifest, tables, identity, *, prefix=None, mode="compact"):
    from fedmoe.engine import Simulator
    from fedmoe.validation import validate_condition
    from mpo_diag.deadline_audit import audit_requests
    import policies
    from token_observer import install_token_observer, verify_token_outputs
    native_report = module_from_path("figure2_native_report", SIMULATOR / "report.py")
    stage.mkdir(parents=True, exist_ok=False)
    common.write(stage / "TASK.json", {**task, "replay_prefix_requests": prefix, "replay_evidence_mode": mode})
    sim = observer = timing = None
    started = time.perf_counter()
    try:
        condition = stage / "condition"
        cfg, env, templates, arrivals, metadata, binding, identities, identity_hash = prepare(task, manifest, condition, prefix=prefix, mode=mode)
        metadata.update(replay_source=identity, complete_arrival_stream=prefix is None)
        common.write(condition / "metadata.json", metadata)
        policy_dir = condition / task["base_policy"]
        sim = Simulator(cfg, env, templates, arrivals, task["base_policy"], policy_dir, evidence_mode=mode)
        observer = policies.install(sim, task, stage / "diagnostics")
        timing = install_token_observer(sim, stage / "token_timing")
        sim.run()
        sim.write_outputs(policy_dir, metadata)
        observer.finalize()
        timing.finalize()
        verify_token_outputs(stage / "token_timing")
        audit = observer.audit()
        common.write(stage / "POLICY_AUDIT.json", audit)
        policies.label_outputs(policy_dir, task, audit)
        common.write(condition / "condition_summary.json", {task["base_policy"]: common.read(policy_dir / "summary.json")})
        (condition / "SIMULATION_COMPLETE").write_text("complete\n")
        validation = validate_condition(condition, stage / "VALIDATION.json", trace_override=SIMULATOR / "data/mixtral_traces.jsonl")
        common.require(validation["status"] == "passed", "Native validation failed")
        deadline = audit_requests(policy_dir / "requests.csv.gz")
        common.write(stage / "DEADLINE_AUDIT.json", deadline)
        common.require(deadline["status"] == "PASS", "Deadline audit failed")
        actual = common.rows(policy_dir / "requests.csv.gz")
        actual_identity = [{key: row[key] for key in common.IDENTITY} for row in sorted(actual, key=lambda r: int(r["request_id"]))]
        common.require(actual_identity == identities, "Executed request identities differ from regenerated inputs")
        expected_clock = cfg.arrival_horizon_s + cfg.deadline_s + 1e-10
        common.require(sim.now == expected_clock, "Final clock differs from the drain horizon")
        common.write(stage / "FINAL_CLOCK_AUDIT.json", {"status": "passed", "observed": sim.now, "expected": expected_clock})
        reference = None
        if prefix is None:
            reference = compare_reference(native_report.read_cell(stage, task), task, tables, native_report)
            common.write(stage / "REFERENCE_COMPARISON.json", reference)
        common.require(source_identity(plan, manifest) == identity, "Source changed during replay")
        summary = common.read(policy_dir / "summary.json")
        signature = {"stream_digests": {k: summary["stream_digests"][k] for k in ("requests", "battery")},
                     "aggregate_stream_digests": summary["aggregate_stream_digests"],
                     "paper_summary_sha256": summary["paper_summary_sha256"],
                     "timing_files": {name: common.sha(stage / "token_timing" / name) for name in ("requests.csv.gz", "decode_groups.csv.gz")}}
        receipt = {"schema": "orbital_moe_figure2_cell_replay_v1", "status": "passed", "task_id": task["id"],
                   "source": identity, "complete_arrival_stream": prefix is None, "prefix_requests": prefix,
                   "evidence_mode": mode, "observed_requests": len(arrivals), "input_binding": binding,
                   "request_identity_sha256": identity_hash, "scientific_signature": signature,
                   "reference_comparison": reference, "elapsed_wall_s": time.perf_counter() - started,
                   "artifact_hashes": common.files_hash(stage)}
        common.write(stage / receipt_name(prefix), receipt)
        return receipt
    except BaseException as exc:
        common.write(stage / "REPLAY_FAILED.json", {"status": "failed", "task_id": task["id"], "error": str(exc),
                                                    "error_type": type(exc).__name__, "prefix_requests": prefix})
        if sim is not None and not sim.evidence.closed:
            sim.evidence.abort_close()
        if timing is not None and not timing.closed:
            timing.abort_close()
        if observer is not None:
            observer.abort_close()
        raise


def receipt_name(prefix):
    return "REPLAY_PASSED.json" if prefix is None else "PROBE_PASSED.json"


def validate_receipt_scope(record, task, identity, *, prefix, mode):
    required = {"schema", "status", "source", "task_id", "prefix_requests", "evidence_mode", "complete_arrival_stream",
                "input_binding", "observed_requests", "request_identity_sha256", "reference_comparison"}
    common.require(required <= set(record) and type(record.get("observed_requests")) is int and
                   record.get("schema") == "orbital_moe_figure2_cell_replay_v1" and record.get("status") == "passed" and
                   record.get("source") == identity and record.get("task_id") == task["id"] and
                   record.get("prefix_requests") == prefix and record.get("evidence_mode") == mode,
                   "Existing replay receipt identity differs")
    binding = record.get("input_binding")
    expected = task["expected_input_binding"]
    common.require(isinstance(binding, dict) and set(binding) == {"matched_inputs", "matched_input_sha256"} and
                   isinstance(binding["matched_inputs"], dict) and
                   common.digest(binding["matched_inputs"]) == binding["matched_input_sha256"],
                   "Existing replay input binding differs")
    observed = binding["matched_inputs"]
    reference = record.get("reference_comparison")
    if prefix is None:
        common.require(record.get("complete_arrival_stream") is True and binding == expected and
                       record.get("observed_requests") == expected["matched_inputs"]["request_count"] and
                       record.get("request_identity_sha256") == task["expected_request_identity_sha256"],
                       "Existing full-stream replay scope/input identity differs")
        common.require(isinstance(reference, dict) and reference.get("status") == "passed" and
                       reference.get("reference_task_id") == task["id"] and reference.get("reference_cohort") == "federation" and
                       type(reference.get("service_and_cost_fields_compared")) is int and reference["service_and_cost_fields_compared"] > 0,
                       "Existing full-stream replay reference comparison differs")
    else:
        varying = {"arrival_stream_digest", "max_requests", "request_count"}
        common.require(record.get("complete_arrival_stream") is False and reference is None and
                       record.get("observed_requests") == prefix == observed.get("request_count") == observed.get("max_requests") and
                       set(observed) == set(expected["matched_inputs"]) and
                       all(observed[k] == expected["matched_inputs"][k] for k in set(observed) - varying),
                       "Existing prefix-probe scope/input identity differs")


def replay(output, task, plan, manifest, tables, identity, *, prefix=None, mode="compact"):
    validate_run_directory(output)
    key = task["id"] if prefix is None else f"{task['id']}_{mode}_n{prefix}"
    category = "cells" if prefix is None else "probes"
    target = safe_run_path(output, category, key)
    with common.lock(safe_run_path(output, "locks", f"{key}.lock")):
        if target.exists():
            record = common.read(target / receipt_name(prefix))
            validate_receipt_scope(record, task, identity, prefix=prefix, mode=mode)
            common.require(not any(path.is_symlink() for path in target.rglob("*")) and
                           common.files_hash(target, exclude=(receipt_name(prefix),)) == record["artifact_hashes"],
                           "Existing replay output differs; choose a new output directory")
            policy = target / "condition" / task["base_policy"]
            requests = common.rows(policy / "requests.csv.gz")
            common.require(len(requests) == record["observed_requests"] and
                           common.identity_digest(requests) == record["request_identity_sha256"],
                           "Existing replay request identity differs from its records")
            from fedmoe.common import gzip_csv_stream_sha256
            common.require(gzip_csv_stream_sha256(target / "condition/arrivals.csv.gz") ==
                           record["input_binding"]["matched_inputs"]["arrival_stream_digest"],
                           "Existing replay arrival stream differs from its input binding")
            summary = common.read(policy / "summary.json")
            expected_signature = {"stream_digests": {k: summary["stream_digests"][k] for k in ("requests", "battery")},
                                  "aggregate_stream_digests": summary["aggregate_stream_digests"],
                                  "paper_summary_sha256": summary["paper_summary_sha256"],
                                  "timing_files": {name: common.sha(target / "token_timing" / name)
                                                   for name in ("requests.csv.gz", "decode_groups.csv.gz")}}
            common.require(record.get("scientific_signature") == expected_signature,
                           "Existing replay scientific signature differs from its records")
            if prefix is None:
                common.require(record["reference_comparison"] == common.read(target / "REFERENCE_COMPARISON.json"),
                               "Existing replay reference receipt differs from its records")
            return record
        stage = safe_run_path(output, "attempts", f"{key}_{uuid.uuid4().hex}")
        record = execute(task, stage, plan, manifest, tables, identity, prefix=prefix, mode=mode)
        safe_run_path(output, category, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(target)
        return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List the 126 exact task indices")
    action.add_argument("--check-inputs", action="store_true", help="Regenerate and verify all 21 input sets without simulating")
    action.add_argument("--index", type=int, help="Replay this exact task index (0–125)")
    parser.add_argument("--output", type=Path, help="Run directory outside the repository")
    parser.add_argument("--prefix-requests", type=int, help="Run only this positive request prefix as a labeled installation probe")
    parser.add_argument("--evidence-mode", choices=("compact", "full"), default="compact")
    args = parser.parse_args(argv)
    try:
        common.require(sys.version_info >= (3, 10) and not sys.flags.optimize, "Use Python 3.10+ without optimization")
        plan, manifest, tables = load_plan_and_inputs()
        if args.list:
            common.require(args.prefix_requests is None, "A request prefix applies only to replay")
            print("index,task_id,case,seed,policy")
            for task in plan["tasks"]:
                print(f"{task['index']},{task['id']},{task['case']},{task['seed']},{paper.LABELS[task['arm']]}")
            return 0
        common.require(args.output is not None, "Provide --output outside the repository")
        output = paper.output_directory(args.output)
        common.require(output not in ROOT.parents, "The run directory must not contain the repository")
        output.mkdir(parents=True, exist_ok=True)
        validate_run_directory(output)
        identity = source_identity(plan, manifest)
        if args.check_inputs:
            common.require(args.prefix_requests is None, "An input check always uses full arrival streams")
            record = validate_inputs(output, plan, manifest, identity)
            result = {"status": "passed", "verified_input_sets": record["verified_input_sets"], "simulations_executed": 0}
        else:
            common.require(0 <= args.index < 126, "Task index must be 0–125")
            common.require(args.prefix_requests is None or args.prefix_requests > 0, "Probe request count must be positive")
            task = plan["tasks"][args.index]
            record = replay(output, task, plan, manifest, tables, identity, prefix=args.prefix_requests, mode=args.evidence_mode)
            result = {"status": "passed", "task_id": record["task_id"], "complete_arrival_stream": record["complete_arrival_stream"],
                      "observed_requests": record["observed_requests"], "reference_compared": record["reference_comparison"] is not None}
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"Figure 2 replay failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
