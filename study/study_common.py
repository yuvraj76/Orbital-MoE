"""Source, input and task integrity for the ten-seed study."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent
FROZEN = SOURCE_ROOT / "simulator"
DESIGN = HERE / "design"
sys.path.insert(0, str(FROZEN))
import common as parent

if Path(parent.__file__).resolve() != FROZEN / "common.py":
    raise RuntimeError("A different simulator common module was imported")

PARENT_SHA = "44c3859367a798051aec46670cabf4e330defaf2b7cb6db9cd21ee1f8b04ddbb"
PARENT_PLAN_SHA = "b7a63853ff16c1df7a38412e7b04a3405ae854f47c95fb0bee6f786672fe8a42"
CAMPAIGN = "orbital_moe_paper10_10seeds_extension_v1"
ARMS = ("local", "lf", "eager", "random", "mpo_route_demand_4q", "mpo_no_protection_wait")
BASE_POLICIES = ("provider_local_fifo", "federated_local_first_fifo",
                 "federated_cooperative_fifo", "federated_random_feasible_fifo",
                 "federated_quota_protected_fifo", "federated_quota_protected_fifo")
require, digest, sha, read, write = parent.require, parent.digest, parent.sha, parent.read, parent.write
rows, files_hash, lock, identity_digest = parent.rows, parent.files_hash, parent.lock, parent.identity_digest


def verify_release(root=HERE):
    """Bind the study runner, plan, fixed inputs, reference evidence and simulator source."""
    root = Path(root).resolve()
    require(root == HERE, "Source root differs from the imported study runner")
    manifest = read(root / "STUDY_MANIFEST.json")
    require(manifest["schema"] == "orbital_moe_paper10_extension_source_v1" and
            manifest["campaign"] == CAMPAIGN and manifest["parent_source_sha256"] == PARENT_SHA,
            "Unexpected study source identity")
    files = manifest["files"]
    require(files and digest(files) == manifest["files_sha256"], "Extension manifest digest differs")
    for rel, expected in files.items():
        p = root / rel
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and
                root in p.resolve().parents and not p.is_symlink(), "Unsafe study manifest path")
        require(p.is_file() and p.stat().st_size == expected["bytes"] and
                sha(p) == expected["sha256"], "Changed study file: " + rel)
    for p in root.rglob("*.py"):
        require(p.relative_to(root).as_posix() in files, "Unmanifested Python source: " + str(p))
    require(parent.verify_release(FROZEN) == PARENT_SHA, "Simulator source identity differs")
    return manifest["files_sha256"]


def validate_plan(plan):
    import scope
    require(plan["schema"] == "orbital_moe_paper10_extension_v1", "Wrong study plan schema")
    require(plan.get("extension_campaign") == CAMPAIGN and plan.get("parent_source_sha256")==PARENT_SHA
            and plan.get("parent_plan_sha256")==PARENT_PLAN_SHA and plan["input_count"]==scope.INPUT_COUNT
            and plan["target_matched_cells"]==len(scope.target_grid()), "Wrong campaign or coverage")
    require(digest({k:v for k,v in plan.items() if k!="plan_sha256"})==plan["plan_sha256"],"Plan digest differs")
    tasks=plan["tasks"]
    require(plan["full_stream_simulations"]==len(tasks)==scope.COUNT and
            [t["index"] for t in tasks]==list(range(scope.COUNT)) and len({t["id"] for t in tasks})==scope.COUNT,
            "Wrong study count or indices")
    require([scope.key(t) for t in tasks]==scope.GRID,"Wrong exact condition/seed/arm/delay grid")
    prior=parent.read_plan(FROZEN/"design/PLAN.json")
    by_id={t["id"]:t for t in prior["tasks"]}
    prior_keys={scope.key(t) for t in prior["tasks"]}
    require(not (set(scope.GRID)&prior_keys),"Task already exists in frozen parent")
    inputs={}
    keep=("arm","base_policy","cache_refresh_s","case","evidence_mode","experiment","max_requests",
          "phase","policy_label","purpose","quota_fraction","rate_rpm","setting_id","stage_overhead_s","value")
    for task in tasks:
        original=by_id[task["treatment_template_task_id"]]
        require(all(task[k]==original[k] for k in keep),"Treatment differs from its plan specification")
        require(task["input_id"]==f'{task["case"]}_s{task["seed"]}' and
                task["config_file"]==f'reference_inputs/{task["input_id"]}/config.json' and
                task["production_run_required"] is True and task["max_requests"] is None and
                task["extension_campaign"]==CAMPAIGN and task["parent_source_sha256"]==PARENT_SHA and
                task["parent_plan_sha256"]==PARENT_PLAN_SHA,"Task identity or stream differs")
        binding=task["expected_input_binding"]; matched=binding["matched_inputs"]
        require(digest(matched)==binding["matched_input_sha256"] and matched["seed"]==task["seed"] and
                matched["rate_rpm"]==task["rate_rpm"] and matched["max_requests"] is None and
                matched["request_count"]>0,"Bad matched input binding")
        pair=(binding,task["expected_request_identity_sha256"])
        require(inputs.get(task["input_id"],pair)==pair,"Mismatched seed input")
        inputs[task["input_id"]]=pair
    require(len(inputs)==scope.INPUT_COUNT,"Input count differs")
    return plan


def read_plan(path=DESIGN / "PLAN.json"):
    return validate_plan(read(path))


def verify_cell(cell, task, release_sha, plan_sha):
    receipt = parent.verify_cell(cell, task, release_sha, plan_sha)
    require(receipt.get("schema") == "orbital_moe_paper10_extension_cell_v1" and
            receipt.get("parent_source_sha256") == PARENT_SHA and
            receipt.get("campaign") == CAMPAIGN and receipt.get("qualification_prefix") is None,
            "Receipt does not belong to this full-stream study")
    return receipt


def scan(run, plan, release_sha):
    verified, unverified, errors = [], [], {}
    for task in plan["tasks"]:
        try:
            verify_cell(Path(run) / "cells" / task["id"], task, release_sha, plan["plan_sha256"])
            verified.append(task["index"])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            unverified.append(task["index"])
            errors[str(task["index"])] = str(exc)
    return {"expected_tasks": len(plan["tasks"]), "verified_indices": verified,
            "unverified_indices": unverified, "errors": errors,
            "release_sha256": release_sha, "plan_sha256": plan["plan_sha256"]}
