#!/usr/bin/env python3
"""Validate study cells and assemble the matched ten-seed comparison tables."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid
import zipfile

sys.dont_write_bytecode = True
import study_common as c
from study_run import qualified, safe_run_root
import report as native_report


def archive_review(run):
    """Bounded-memory archive of this verified snapshot; never failed attempts."""
    status = c.read(run / "STATUS.json")
    verified = set(status["verified_task_ids"])
    expected, omissions = {}, set()
    for task_id in sorted(verified):
        prefix = "cells/" + task_id + "/"
        receipt_path = run / prefix / "RUN_PASSED.json"
        digest = c.sha(receipt_path)
        c.require(digest == status["receipt_sha256_by_task"][task_id], "Receipt changed before archive")
        receipt = c.read(receipt_path)
        expected[prefix + "RUN_PASSED.json"] = digest
        for name, sha in receipt["artifact_hashes"].items():
            c.require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                      "Unsafe receipt artifact path")
            expected[prefix + name] = sha
        omitted = prefix + "diagnostics/sparse_causal_trace.jsonl.gz"
        if omitted in expected:
            omissions.add(omitted)
    destination = run / "Paper_10Seeds_Review.zip"
    fd, tmp = tempfile.mkstemp(prefix=".study_review_", suffix=".zip", dir=run)
    os.close(fd)
    allowed_roots = {"cells", "analysis", "paper_10seeds", "provenance", "qualification", "logs"}
    allowed_files = {"PLAN.json", "STATUS.json", "STUDY_MANIFEST.json", "QUALIFIED.json"}
    hashes = {}
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
            for path in sorted(run.rglob("*")):
                rel = path.relative_to(run)
                if not path.is_file() or (len(rel.parts) == 1 and rel.as_posix() not in allowed_files):
                    continue
                if len(rel.parts) > 1 and rel.parts[0] not in allowed_roots:
                    continue
                if any(part.startswith(".") for part in rel.parts):
                    continue
                name = rel.as_posix()
                is_cell = rel.parts[0] == "cells"
                if is_cell and (len(rel.parts) < 3 or rel.parts[1] not in verified):
                    continue
                c.require(not path.is_symlink(), "Symlink in review output")
                if is_cell:
                    c.require(name in expected, "Unreceipted cell artifact in archive")
                if name in omissions:
                    continue
                h = hashlib.sha256()
                with path.open("rb") as source, z.open(name, "w", force_zip64=True) as sink:
                    for chunk in iter(lambda: source.read(1 << 20), b""):
                        h.update(chunk)
                        sink.write(chunk)
                hashes[name] = h.hexdigest()
                if is_cell:
                    c.require(hashes[name] == expected[name], "Cell artifact changed during archive")
            c.require(set(expected) - set(hashes) <= omissions, "A verified cell artifact disappeared")
            z.writestr("ARCHIVE_SHA256.json", json.dumps(hashes, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, destination)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    from verify_results import verify_review
    audit = verify_review(destination)
    receipt = {"path": str(destination), "bytes": destination.stat().st_size,
               "sha256": c.sha(destination), "verification": audit}
    c.write(run / "REVIEW_ARCHIVE.json", receipt)
    return receipt


def build_report(run, plan, release_sha):
    import scope
    q = qualified(run, release_sha, plan)
    def verify(directory, task, source_sha, plan_sha):
        receipt = c.verify_cell(directory, task, source_sha, plan_sha)
        c.require(receipt["runtime"] == q["runtime"], "Cell/qualification runtime differs")
        return receipt
    destination = run / "paper_10seeds"
    if destination.exists():
        previous = run / "attempts/previous_exports" / uuid.uuid4().hex
        previous.parent.mkdir(parents=True, exist_ok=True)
        destination.rename(previous)
    # The simulator reporter verifies each study cell and compares complete
    # six-policy input groups. Delay and route-readiness treatments use
    # reference baselines, so their paired comparisons are assembled by
    # the combined exporter.
    native_specs = native_report.comparison_specs
    def new_only_specs(tasks):
        from collections import defaultdict
        by_input=defaultdict(list)
        for task in tasks:
            by_input[task["input_id"]].append(task)
        complete=[]
        for group in by_input.values():
            core=[t for t in group if t["phase"]=="core"]
            if core:
                c.require({t["arm"] for t in core}==set(scope.ARMS) and len(core)==6,
                          "Incomplete six-policy input group")
                complete.extend(group)
        return native_specs(complete)
    native_report.comparison_specs=new_only_specs
    try:
        status=native_report.build_report(run,plan,release_sha,verify_cell_fn=verify,make_archive=False)
    finally:
        native_report.comparison_specs=native_specs
    status.update(campaign=c.CAMPAIGN,parent_source_sha256=c.PARENT_SHA,
                  paper10_status="WAITING_FOR_ALL_301_CELLS",
                  target_matched_cells=len(scope.target_grid()))
    if status["status"]=="COMPLETE":
        stage=Path(tempfile.mkdtemp(prefix=".paper10_",dir=run))
        try:
            from study_export import build_exports
            result=build_exports(run/"analysis",stage,plan,status)
            c.require(c.verify_release()==release_sha,"Source changed during reporting")
            os.replace(stage,destination)
            status.update(paper10_status="COMPLETE_10_SEEDS",paper10_export=result)
        except Exception as exc:
            status.update(status="EXPORT_FAILED",paper10_status="EXPORT_FAILED",export_error=str(exc))
            c.write(run/"STATUS.json",status)
            raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    c.write(run/"STATUS.json",status)
    shutil.copyfile(c.DESIGN/"PLAN.json",run/"PLAN.json")
    shutil.copyfile(c.HERE/"STUDY_MANIFEST.json",run/"STUDY_MANIFEST.json")
    provenance=run/"provenance";provenance.mkdir(exist_ok=True)
    for source,name in ((c.FROZEN/"RELEASE_MANIFEST.json","PARENT_RELEASE_MANIFEST.json"),
                        (c.DESIGN/"INPUTS.json","EXTENSION_INPUTS.json"),
                        (c.HERE/"reference_results/CATALOG.json","REFERENCE_CATALOG.json")):
        shutil.copyfile(source,provenance/name)
    c.write(provenance/"CAMPAIGN_SCOPE.json",{
        "campaign":c.CAMPAIGN,"parent_source_sha256":c.PARENT_SHA,
        "new_cells":scope.COUNT,"target_matched_cells":len(scope.target_grid()),
        "native_analysis_scope":"executed cells; native comparisons use complete six-policy groups",
        "combined_scope":"paper_10seeds preserves recorded task IDs, uses B60 for nominal D1.00 at seeds 104-110, and computes paired summaries",
        "not_certified":["independent human author review","full event replay","hardware measurement"]})
    c.require(c.verify_release()==release_sha,"Source changed during reporting")
    archive_review(run)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--local", action="store_true", help="Explicit local validation outside Slurm")
    args = parser.parse_args(argv)
    c.require(args.local or os.environ.get("SLURM_JOB_ID"), "Run the report in a Slurm allocation or pass --local for direct local execution")
    c.require(sys.version_info >= (3, 10) and not sys.flags.optimize, "Python 3.10+ without optimization required")
    source_sha, plan = c.verify_release(), c.read_plan()
    run = safe_run_root(args.run)
    with ExitStack() as locks:
        locks.enter_context(c.lock(run / "locks/report.lock"))
        # Snapshot protection also covers direct worker invocations outside the launcher.
        for task in plan["tasks"]:
            locks.enter_context(c.lock(run / "locks" / (task["id"] + ".lock")))
        status = build_report(run, plan, source_sha)
    print(json.dumps({k: status[k] for k in ("status", "expected_tasks", "verified_tasks", "paper10_status")},
                     indent=2, sort_keys=True))
    return 0 if status["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
