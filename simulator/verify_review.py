#!/usr/bin/env python3
"""Independently verify a portable experiment archive and its declared sources.

Checks archive bytes, frozen plan/source identities, declared coverage and every
retained verified task receipt. Only the explicitly declared sparse causal
stream may be omitted. This is integrity/coverage verification, not event replay.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def safe_name(name):
    path=PurePosixPath(name)
    require(name and not path.is_absolute() and ".." not in path.parts and "\\" not in name and name==path.as_posix(),"Unsafe archive member")


def verify_review(path,*,_expected_tasks=825):
    path=Path(path)
    retained=omitted=0
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist();members=set(names)
        require(len(names)==len(members),"Duplicate archive member")
        for info in archive.infolist():
            safe_name(info.filename)
            require(not info.is_dir() and not stat.S_ISLNK(info.external_attr>>16),"Unexpected directory/symlink member")
        def read(name):
            def invalid(value):raise ValueError("Nonfinite JSON value "+value)
            return json.loads(archive.read(name),parse_constant=invalid)
        def file_sha(name):
            h=hashlib.sha256()
            with archive.open(name) as stream:
                for block in iter(lambda:stream.read(1<<20),b""):h.update(block)
            return h.hexdigest()
        require("ARCHIVE_SHA256.json" in members,"Missing archive manifest")
        hashes=read("ARCHIVE_SHA256.json")
        require(set(hashes)==members-{"ARCHIVE_SHA256.json"},"Archive manifest closure differs")
        for name,expected in hashes.items():
            require(file_sha(name)==expected,"Archive payload changed: "+name)
        require(archive.testzip() is None,"Archive CRC failed")
        plan=read("PLAN.json");status=read("STATUS.json");source=read("RELEASE_MANIFEST.json")
        require(digest({k:v for k,v in plan.items() if k!="plan_sha256"})==plan["plan_sha256"],"Frozen plan digest differs")
        require(digest(source["files"])==source["files_sha256"]==status["release_sha256"],"Source manifest identity differs")
        require(source["schema"]=="mpo_final_release_v1" and source["release"]=="1.24.0","Wrong source release")
        require(hashes["PLAN.json"]==source["files"]["design/PLAN.json"]["sha256"]
                and archive.getinfo("PLAN.json").file_size==source["files"]["design/PLAN.json"]["bytes"],
                "Archived plan is not bound to the declared source release")
        tasks=plan["tasks"]
        require(len(tasks)==_expected_tasks and [t["index"] for t in tasks]==list(range(_expected_tasks)),"Wrong fixed task grid")
        by_id={t["id"]:t for t in tasks}
        require(len(by_id)==len(tasks),"Duplicate planned task")
        require(status["plan_sha256"]==plan["plan_sha256"] and status["expected_tasks"]==len(tasks),"Status/plan mismatch")
        require(status["status"] in ("COMPLETE","INCOMPLETE"),"Report did not complete successfully")
        verified=status["verified_task_ids"]
        require(len(set(verified))==len(verified)==status["verified_tasks"] and set(verified)<=set(by_id),"Verified task coverage differs")
        failed=status["failed_missing"]
        require({r["task_id"] for r in failed}==set(by_id)-set(verified) and len(failed)==len(by_id)-len(verified),"Unverified task coverage differs")
        require(status["retry_indices"]==[r["index"] for r in failed],"Retry indices differ")
        require(status["verified_indices"]==[by_id[tid]["index"] for tid in verified]
                and status["unverified_indices"]==status["retry_indices"],"Status index coverage differs")
        for row in failed:
            require(by_id[row["task_id"]]["index"]==row["index"],"Retry task index differs")
        if status["status"]=="COMPLETE":
            require(len(verified)==len(tasks) and not failed,"False COMPLETE status")
        else:
            require(len(verified)<len(tasks),"INCOMPLETE with complete task coverage")
        declared=status.get("omitted_raw_streams",[])
        require(declared==["diagnostics/sparse_causal_trace.jsonl.gz"],"Unexpected portable omissions")
        receipted={n.split("/")[1] for n in members if n.startswith("cells/") and n.endswith("/RUN_PASSED.json")}
        retained_cell_ids={n.split("/")[1] for n in members if n.startswith("cells/")}
        require(set(verified)==receipted==retained_cell_ids,"Receipt task coverage differs")
        for task_id in sorted(receipted):
            task=by_id[task_id];prefix="cells/"+task_id+"/"
            require(read(prefix+"TASK.json")==task,"Changed task specification")
            receipt=read(prefix+"RUN_PASSED.json")
            require(status["receipt_sha256_by_task"].get(task_id)==hashes[prefix+"RUN_PASSED.json"],"Status receipt snapshot differs")
            require(receipt["status"]=="passed" and receipt["task_id"]==task_id and receipt["arm"]==task["arm"]
                    and receipt["base_policy"]==task["base_policy"] and receipt["complete_arrival_stream"] is True
                    and receipt["evidence_mode"]=="compact" and receipt["plan_sha256"]==plan["plan_sha256"]
                    and receipt["release_sha256"]==source["files_sha256"] and receipt["input_binding"]==task["expected_input_binding"],
                    "Invalid task receipt "+task_id)
            expected=receipt["artifact_hashes"]
            actual={n[len(prefix):] for n in members if n.startswith(prefix)}-{"RUN_PASSED.json"}
            require(actual<=set(expected),"Unreceipted task artifact "+task_id)
            require(set(expected)-actual<=set(declared),"Required task artifact omitted "+task_id)
            for rel,sha in expected.items():
                safe_name(rel)
                if rel not in actual:
                    omitted+=1;continue
                require(hashes[prefix+rel]==sha,"Task artifact changed "+prefix+rel)
                retained+=1
            for name,wanted in (("VALIDATION.json","passed"),("DEADLINE_AUDIT.json","PASS"),("FINAL_CLOCK_AUDIT.json","passed"),("POLICY_AUDIT.json","passed")):
                require(read(prefix+name)["status"]==wanted,"Task validation failed "+task_id+" "+name)
        extraction=read("analysis/EXTRACTION.json")
        require(extraction["release_sha256"]==source["files_sha256"] and extraction["plan_sha256"]==plan["plan_sha256"]
                and extraction["verified_tasks"]==len(verified) and extraction["expected_tasks"]==len(tasks),"Analysis provenance differs")
        require(set(extraction["table_rows"])==set(extraction["table_sha256"]),"Analysis table manifest differs")
        for name,expected in extraction["table_sha256"].items():
            safe_name(name)
            require(hashes["analysis/"+name]==expected,"Analysis table checksum differs")
    return {"status":"passed","campaign_status":status["status"],"expected_tasks":len(tasks),"verified_tasks":len(verified),
            "archive_members_verified":len(hashes),"retained_task_artifacts_verified":retained,"declared_sparse_streams_omitted":omitted,
            "scope":"portable_integrity_plan_source_binding_and_verified_task_coverage_not_full_event_replay",
            "archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("archive",type=Path)
    args=parser.parse_args(argv)
    print(json.dumps(verify_review(args.archive),sort_keys=True,indent=2))


if __name__=="__main__":main()
