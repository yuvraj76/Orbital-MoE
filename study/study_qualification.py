"""Allocated engineering qualification; prefix probes never become production cells."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

import study_common as common
import study_prepare as preparation
import scope


def qualify(run, plan, release_sha, local=False):
    from study_run import qualified, runtime_fingerprint, scientific_signature
    with common.lock(run / "locks/qualification.lock"):
        if (run / "QUALIFIED.json").exists():
            qualified(run, release_sha, plan)
            print("Study qualification already verified")
            return
        common.require(not any((run / "cells").glob("*/RUN_PASSED.json")),
                       "Qualify a new source or runtime in a new run directory")
        attempt = run / "qualification" / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        started = time.perf_counter()
        try:
            temporary_root = attempt / "temporary"
            temporary_root.mkdir()
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(temporary_root),
                       TEMP=str(temporary_root), TMP=str(temporary_root))
            env.pop("PYTHONOPTIMIZE", None)
            # Simulator tests and study-runner tests both run
            # in fresh interpreters, so their module names cannot shadow one another.
            for label, root in (("simulator_tests", common.FROZEN), ("study_tests", common.HERE)):
                with (attempt / (label + ".log")).open("w") as log:
                    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-v", "-s",
                                    str(root / "tests")], cwd=root, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                print(label + " passed", flush=True)
            with (attempt/"design_regeneration.log").open("w") as log:
                subprocess.run([sys.executable,"-B",str(common.HERE/"tools/build_design.py")],
                               cwd=common.HERE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            verified_inputs = {}
            for task in plan["tasks"]:
                if task["input_id"] in verified_inputs:
                    continue
                with tempfile.TemporaryDirectory(prefix="input_check_", dir=attempt) as tmp:
                    _, _, _, arrivals, _, binding = preparation.prepare(task, Path(tmp) / "condition")
                verified_inputs[task["input_id"]] = {"binding": binding, "requests": len(arrivals)}
            common.require(len(verified_inputs) == scope.INPUT_COUNT, "Incomplete study input qualification")
            common.write(attempt / "INPUTS_VERIFIED.json", verified_inputs)
            print("All study full-stream inputs regenerated and matched", flush=True)
            profiles = [next(t for t in plan["tasks"] if t["case"] == "D0.25" and
                             t["seed"] == 104 and t["arm"] == arm) for arm in common.ARMS]
            profiles += [next(t for t in plan["tasks"] if t["phase"]=="delay" and
                              t["case"]==case and t["stage_overhead_s"]==delay) for case in scope.DELAY_CASES for delay in (.02,.05)]
            profiles.append(next(t for t in plan["tasks"] if t["phase"]=="support"))
            common.require(len(profiles)==scope.PROFILES,"Qualification profiles differ")
            probes = []
            for number, task in enumerate(profiles):
                paths = {}
                for mode in ("compact", "full"):
                    path = attempt / "probes" / (str(number) + "_" + mode)
                    argv = [sys.executable, "-B", str(common.HERE / "study_run.py"), "probe",
                            "--run", str(run), "--index", str(task["index"]), "--out", str(path),
                            "--mode", mode, "--limit", "1"]
                    if local:
                        argv.append("--local")
                    with (attempt / (str(number) + "_" + mode + ".log")).open("w") as log:
                        subprocess.run(argv, env=env, cwd=common.HERE, stdout=log,
                                       stderr=subprocess.STDOUT, check=True)
                    paths[mode] = path
                common.require(scientific_signature(paths["compact"], task) ==
                               scientific_signature(paths["full"], task), "Full/compact scientific parity failed")
                probes.append({"arm": task["arm"], "task_id": task["id"],
                               "request_prefix": 1, "full_compact_parity": "passed"})
                print("Qualified study profile " + task["arm"], flush=True)
            # The nine-request pressure probe exercises discovery and shared FIFO
            # energy recovery. It is a qualification probe.
            parent_plan = common.parent.read_plan(common.FROZEN / "design/PLAN.json")
            pressure = next(t for t in parent_plan["tasks"] if t["case"] == "B90" and
                            t["seed"] == 101 and t["arm"] == "mpo_no_protection_wait" and t["phase"] == "core")
            pressure_path = attempt / "parent_pressure_control"
            argv = [sys.executable, "-B", str(common.FROZEN / "run.py"), "probe", "--run", str(run),
                    "--index", str(pressure["index"]), "--out", str(pressure_path), "--limit", "9"]
            if local:
                argv.append("--local")
            with (attempt / "parent_pressure_control.log").open("w") as log:
                subprocess.run(argv, env=env, cwd=common.FROZEN, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            pressure_audit = common.read(pressure_path / "POLICY_AUDIT.json")
            common.require(pressure_audit["status"] == "passed" and pressure_audit["fresh_quotes"] > 0,
                           "Parent pressure control did not pass and open discovery")
            common.write(attempt / "PROBES_VERIFIED.json", {"profiles": probes,
                "parent_pressure_control": {"parent_task_id": pressure["id"], "request_prefix": 9,
                                            "policy_audit": pressure_audit},
                "scope": "engineering_prefixes_only_no_complete_scientific_cells"})
            common.require(common.verify_release() == release_sha, "Source changed during qualification")
            artifacts = {p.relative_to(run).as_posix(): common.sha(p)
                         for p in sorted(attempt.rglob("*")) if p.is_file()}
            result = {"schema": "orbital_moe_paper10_extension_qualification_v1", "status": "passed",
                "campaign": common.CAMPAIGN, "parent_source_sha256": common.PARENT_SHA,
                "release_sha256": release_sha, "plan_sha256": plan["plan_sha256"],
                "runtime": runtime_fingerprint(), "expected_tasks": scope.COUNT, "verified_inputs": scope.INPUT_COUNT,
                "verified_profiles": scope.PROFILES, "elapsed_wall_s": time.perf_counter() - started,
                "qualification_artifacts": artifacts,
                "scope": "regression_tests_input_regeneration_and_prefixes_only; no production cells"}
            common.write(run / "QUALIFIED.json", result)
            print("Study qualification passed. Full-stream execution is available.", flush=True)
        except BaseException as exc:
            common.write(attempt / "QUALIFICATION_FAILED.json", {"status": "failed", "error": str(exc),
                                                                 "traceback": traceback.format_exc()})
            raise
