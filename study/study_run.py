#!/usr/bin/env python3
"""Qualify the release and execute isolated, atomic, source-bound experiment cells."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

sys.dont_write_bytecode = True
import study_common as common
import study_prepare as preparation
import scope

HERE = common.HERE


def safe_run_root(path):
    path = Path(path).resolve()
    common.require(path != common.SOURCE_ROOT and common.SOURCE_ROOT not in path.parents and
                   path not in common.SOURCE_ROOT.parents,
                   "Run directory must be separate from the immutable release")
    path.mkdir(parents=True, exist_ok=True)
    return path


def runtime_fingerprint():
    return {"python": platform.python_version(), "executable": str(Path(sys.executable).resolve()),
            "platform": platform.system(), "machine": platform.machine()}


def qualified(run, release_sha, plan):
    q = common.read(run / "QUALIFIED.json")
    common.require(q["status"] == "passed" and q["release_sha256"] == release_sha and
                   q.get("schema") == "orbital_moe_paper10_extension_qualification_v1" and
                   q.get("campaign") == common.CAMPAIGN and q.get("parent_source_sha256") == common.PARENT_SHA and
                   q.get("verified_inputs") == scope.INPUT_COUNT and q.get("verified_profiles") == scope.PROFILES and q.get("expected_tasks") == scope.COUNT and
                   q["plan_sha256"] == plan["plan_sha256"] and
                   q["runtime"] == runtime_fingerprint(), "Missing, stale or different-runtime qualification")
    for name, expected in q["qualification_artifacts"].items():
        p = run / name
        common.require(run in p.resolve().parents and common.sha(p) == expected,
                       "Qualification evidence changed: " + name)
    return q


def execute_one(task, out, release_sha, plan_sha, *, limit=None, mode="compact", verify_source=True):
    common.require(verify_source or limit is not None,
                   "Unsealed execution is permitted only for explicitly labeled prefix probes")
    from fedmoe.engine import Simulator
    from fedmoe.validation import validate_condition
    from mpo_diag.deadline_audit import audit_requests
    import policies
    from token_observer import install_token_observer, verify_token_outputs

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    spec = deepcopy(task)
    if limit is not None:
        spec.update(qualification_prefix=limit, qualification_evidence_mode=mode)
    common.write(out / "TASK.json", spec)
    started = time.perf_counter()
    sim = None
    timing = None
    observer = None
    try:
        condition = out / "condition"
        policy_dir = condition / task["base_policy"]
        cfg, env, templates, arrivals, metadata, binding = preparation.prepare(task, condition, limit=limit, mode=mode)
        metadata.update(release_sha256=release_sha, plan_sha256=plan_sha,
                        parent_source_sha256=common.PARENT_SHA, extension_campaign=common.CAMPAIGN)
        common.write(condition / "metadata.json", metadata)
        sim = Simulator(cfg, env, templates, arrivals, task["base_policy"], policy_dir, evidence_mode=mode)
        observer = policies.install(sim, task, out / "diagnostics")
        timing = install_token_observer(sim, out / "token_timing")
        sim.run()
        sim.write_outputs(policy_dir, metadata)
        observer.finalize()
        timing.finalize()
        verify_token_outputs(out / "token_timing")
        policy_audit = observer.audit()
        common.write(out / "POLICY_AUDIT.json", policy_audit)
        policies.label_outputs(policy_dir, task, policy_audit)
        common.write(condition / "condition_summary.json",
                     {task["base_policy"]: common.read(policy_dir / "summary.json")})
        (condition / "SIMULATION_COMPLETE").write_text("complete\n")
        validation = validate_condition(condition, out / "VALIDATION.json",
                                        trace_override=common.FROZEN / "data/mixtral_traces.jsonl")
        architecture = ("stream_to_temporary_sqlite_indexed_bounded_memory" if mode == "full" else
                        "compact_no_sqlite_sufficient_statistics_validation")
        common.require(validation["status"] == "passed" and
                       validation["validation_architecture"] == architecture, "Native validation failed")
        deadline = audit_requests(policy_dir / "requests.csv.gz")
        common.write(out / "DEADLINE_AUDIT.json", deadline)
        common.require(deadline["status"] == "PASS", "Independent deadline audit failed")
        final_clock = cfg.arrival_horizon_s + cfg.deadline_s + 1e-10
        common.require(sim.now == final_clock, "Final clock differs from the complete drain horizon")
        common.write(out / "FINAL_CLOCK_AUDIT.json", {"status": "passed", "observed": sim.now,
                                                       "expected": final_clock})
        identities = preparation.verify_request_identities(policy_dir / "requests.csv.gz",
            cfg, env, templates, arrivals, task, limit=limit)
        if limit is None:
            # Production reconciliation requires the entire frozen arrival
            # stream. Prefix probes have their own independently reconstructed
            # identities and can never authorize a production result.
            from report import read_cell
            read_cell(out, task)
        if verify_source:
            common.require(common.verify_release() == release_sha, "Source changed during simulation")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        receipt = {"schema": "orbital_moe_paper10_extension_cell_v1",
            "parent_source_sha256": common.PARENT_SHA, "campaign": common.CAMPAIGN, "status": "passed", "task_id": task["id"],
            "arm": task["arm"], "base_policy": task["base_policy"], "release_sha256": release_sha,
            "plan_sha256": plan_sha, "input_binding": binding, "complete_arrival_stream": limit is None,
            "evidence_mode": mode, "qualification_prefix": limit, "runtime": runtime_fingerprint(),
            "attempt_id": uuid.uuid4().hex, "observed_requests": len(arrivals),
            "request_identity_sha256": identities, "realized_config_sha256": cfg.digest,
            "worker_usage": {"elapsed_wall_s": time.perf_counter() - started,
                "cpu_user_s": usage.ru_utime, "cpu_system_s": usage.ru_stime,
                "peak_rss_kib": usage.ru_maxrss / 1024 if sys.platform == "darwin" else usage.ru_maxrss,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")},
            "artifact_hashes": common.files_hash(out)}
        common.write(out / "RUN_PASSED.json", receipt)
        return receipt
    except BaseException as exc:
        common.write(out / "RUN_FAILED.json", {"status": "failed", "task_id": task["id"],
            "error": str(exc), "error_type": type(exc).__name__, "traceback": traceback.format_exc(),
            "elapsed_wall_s": time.perf_counter() - started})
        if sim is not None and not sim.evidence.closed:
            sim.evidence.abort_close()
        if timing is not None and not timing.closed:
            timing.abort_close()
        if observer is not None:
            observer.abort_close()
        raise


def cell(run, plan, release_sha, index):
    common.require(0 <= index < len(plan["tasks"]), "Invalid array index")
    qualified(run, release_sha, plan)
    task = plan["tasks"][index]
    target = run / "cells" / task["id"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with common.lock(run / "locks" / (task["id"] + ".lock")):
        if target.exists():
            # An unreadable aggregate status is an operational error, not
            # evidence that an otherwise valid scientific cell is corrupt.
            rejected = rejected_receipt(run, task, release_sha, plan["plan_sha256"])
            try:
                common.require(not rejected,
                               "Full report rejected this exact receipt")
                receipt = common.verify_cell(target, task, release_sha, plan["plan_sha256"])
                common.require(receipt["runtime"] == runtime_fingerprint(), "Cell runtime differs from qualification")
                print("Already verified", task["id"])
                return
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                quarantine = run / "attempts/rejected" / (task["id"] + "_" + uuid.uuid4().hex)
                quarantine.parent.mkdir(parents=True, exist_ok=True)
                target.rename(quarantine)
        staging = run / "attempts" / (task["id"] + "_" + uuid.uuid4().hex)
        execute_one(task, staging, release_sha, plan["plan_sha256"])
        common.verify_cell(staging, task, release_sha, plan["plan_sha256"])
        staging.rename(target)
    print("Verified", task["id"], flush=True)


def scientific_signature(path, task):
    summary = common.read(path / "condition" / task["base_policy"] / "summary.json")
    return {"stream_digests": {k: summary["stream_digests"][k] for k in ("requests", "battery")},
            "stream_row_counts": summary["stream_row_counts"],
            "aggregate_stream_digests": summary["aggregate_stream_digests"],
            "paper_summary_sha256": summary["paper_summary_sha256"],
            "timing_files": {n: common.sha(path / "token_timing" / n) for n in
                             ("requests.csv.gz", "decode_groups.csv.gz")}}


from study_qualification import qualify


def report_status(run):
    status_path = run / "STATUS.json"
    if not status_path.is_file():
        return {}
    previous = common.read(status_path)
    common.require(isinstance(previous, dict), "Malformed aggregate report status; rebuild report first")
    common.require(previous.get("status") in ("COMPLETE", "INCOMPLETE"),
                   "The aggregate report failed or is malformed; use slurm.py report before retrying cells")
    indices = previous.get("unverified_indices", previous.get("retry_indices", []))
    common.require(isinstance(indices, list) and all(type(i) is int and i >= 0 for i in indices),
                   "Malformed aggregate retry indices; rebuild report first")
    mapping = previous.get("receipt_sha256_by_task")
    common.require(mapping is None or isinstance(mapping, dict),
                   "Malformed aggregate receipt map; rebuild report first")
    return previous


def rejected_receipt(run, task, release_sha, plan_sha, previous=None):
    if previous is None:
        previous = report_status(run)
    if previous.get("release_sha256") != release_sha or previous.get("plan_sha256") != plan_sha:
        return False
    if task["index"] not in previous.get("unverified_indices", previous.get("retry_indices", [])):
        return False
    receipt = run / "cells" / task["id"] / "RUN_PASSED.json"
    if not receipt.is_file():
        return True
    mapping = previous.get("receipt_sha256_by_task")
    return mapping is None or mapping.get(task["id"]) == common.sha(receipt)


def metadata_status(run, plan, release_sha):
    """Read receipt headers on login; allocated workers/reporters verify all data."""
    previous = report_status(run)
    verified, unverified, errors = [], [], {}
    for task in plan["tasks"]:
        folder = run / "cells" / task["id"]
        try:
            r = common.read(folder / "RUN_PASSED.json")
            common.require(r["status"] == "passed" and r["task_id"] == task["id"] and
                           r.get("schema") == "orbital_moe_paper10_extension_cell_v1" and
                           r.get("parent_source_sha256") == common.PARENT_SHA and
                           r.get("campaign") == common.CAMPAIGN and
                           r.get("qualification_prefix") is None and r.get("evidence_mode") == "compact" and
                           r["release_sha256"] == release_sha and r["plan_sha256"] == plan["plan_sha256"] and
                           r["complete_arrival_stream"] is True and r["input_binding"] == task["expected_input_binding"] and
                           common.read(folder / "TASK.json") == task, "Stale or invalid receipt")
            common.require(not rejected_receipt(run, task, release_sha, plan["plan_sha256"], previous),
                           "Prior report requires allocated re-verification")
            verified.append(task["index"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            unverified.append(task["index"])
            errors[str(task["index"])] = str(exc)
    return {"expected_tasks": len(plan["tasks"]), "verified_indices": verified,
            "unverified_indices": unverified, "errors": errors, "release_sha256": release_sha,
            "plan_sha256": plan["plan_sha256"], "scope": "receipt_metadata_only; full_integrity_checked_by_allocated_report"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("qualify", "cell", "probe", "status"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--index", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--limit", type=int, default=1)
    p.add_argument("--mode", choices=("full", "compact"), default="compact")
    p.add_argument("--local", action="store_true", help="Explicit local execution outside Slurm")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    common.require(sys.version_info >= (3, 10) and not sys.flags.optimize,
                   "Python 3.10+ without optimization is required")
    common.require(a.phase == "status" or a.local or os.environ.get("SLURM_JOB_ID"),
                   "Use a Slurm allocation or pass --local for direct local execution")
    release_sha = common.verify_release()
    plan = common.read_plan()
    run = safe_run_root(a.run)
    if a.phase == "status":
        print(json.dumps(metadata_status(run, plan, release_sha), indent=2, sort_keys=True))
    elif a.phase == "qualify":
        qualify(run, plan, release_sha, a.local)
    elif a.phase == "cell":
        common.require(a.index is not None, "Cell index is required")
        cell(run, plan, release_sha, a.index)
    else:
        common.require(a.index is not None and 0 <= a.index < len(plan["tasks"]) and a.out is not None and
                       a.limit > 0, "Probe index/output/positive prefix required")
        output = a.out.resolve()
        common.require(run in output.parents, "Probe output must lie under its run directory")
        execute_one(plan["tasks"][a.index], output, release_sha, plan["plan_sha256"], limit=a.limit, mode=a.mode)
        print("Probe passed", a.index, a.mode, a.limit)


if __name__ == "__main__":
    main()
