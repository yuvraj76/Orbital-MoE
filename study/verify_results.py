#!/usr/bin/env python3
"""Independently verify a portable study evidence ZIP.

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
import tempfile
import zipfile


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def path_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def safe_name(name):
    path=PurePosixPath(name)
    require(name and not path.is_absolute() and ".." not in path.parts and "\\" not in name and name==path.as_posix(),"Unsafe archive member")


def verify_review(path,*,_expected_tasks=301):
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
        plan=read("PLAN.json");status=read("STATUS.json");source=read("STUDY_MANIFEST.json")
        require(digest({k:v for k,v in plan.items() if k!="plan_sha256"})==plan["plan_sha256"],"Frozen plan digest differs")
        require(digest(source["files"])==source["files_sha256"]==status["release_sha256"],"Source manifest identity differs")
        require(source["schema"]=="orbital_moe_paper10_extension_source_v1" and source["parent_source_sha256"]=="52a818aa378592805c9661eabf9e93b06532a9db9f69d1da7c73e00f9bfd1765","Wrong source release")
        require(hashes["PLAN.json"]==source["files"]["design/PLAN.json"]["sha256"]
                and archive.getinfo("PLAN.json").file_size==source["files"]["design/PLAN.json"]["bytes"],
                "Archived plan is not bound to the declared source release")
        simulator_source=read("provenance/PARENT_RELEASE_MANIFEST.json")
        require(digest(simulator_source["files"])==simulator_source["files_sha256"]==source["parent_source_sha256"],
                "Simulator source binding differs")
        catalog=read("provenance/REFERENCE_CATALOG.json")
        require(digest({k:v for k,v in catalog.items() if k!="catalog_sha256"})==catalog["catalog_sha256"] and
                hashes["provenance/REFERENCE_CATALOG.json"]==source["files"]["reference_results/CATALOG.json"]["sha256"] and
                archive.getinfo("provenance/REFERENCE_CATALOG.json").file_size==source["files"]["reference_results/CATALOG.json"]["bytes"],
                "Reference catalog is not bound to the declared source")
        tasks=plan["tasks"]
        require(len(tasks)==_expected_tasks and [t["index"] for t in tasks]==list(range(_expected_tasks)),"Wrong fixed task grid")
        by_id={t["id"]:t for t in tasks}
        require(len(by_id)==len(tasks),"Duplicate planned task")
        require(status["plan_sha256"]==plan["plan_sha256"] and status["expected_tasks"]==len(tasks),"Status/plan mismatch")
        qualification=read("QUALIFIED.json")
        require(qualification.get("schema")=="orbital_moe_paper10_extension_qualification_v1" and
                qualification.get("status")=="passed" and qualification.get("campaign")==source["campaign"] and
                qualification.get("parent_source_sha256")==source["parent_source_sha256"] and
                qualification.get("release_sha256")==source["files_sha256"] and
                qualification.get("plan_sha256")==plan["plan_sha256"] and
                qualification.get("expected_tasks")==len(tasks) and
                qualification.get("verified_inputs")==69 and qualification.get("verified_profiles")==11,
                "Qualification identity or scope differs")
        runtime=qualification.get("runtime")
        require(isinstance(runtime,dict) and set(runtime)=={"python","executable","platform","machine"} and
                all(isinstance(v,str) and v for v in runtime.values()), "Qualification runtime is incomplete")
        artifacts=qualification.get("qualification_artifacts")
        require(isinstance(artifacts,dict) and artifacts, "Missing qualification evidence")
        for name,expected in artifacts.items():
            safe_name(name)
            require(name.startswith("qualification/") and hashes.get(name)==expected,
                    "Qualification artifact changed or omitted: "+name)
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
            require(receipt.get("schema")=="orbital_moe_paper10_extension_cell_v1" and
                    receipt.get("parent_source_sha256")==source["parent_source_sha256"] and
                    receipt.get("campaign")==source["campaign"] and receipt.get("qualification_prefix") is None,
                    "Wrong study receipt identity")
            require(receipt.get("runtime")==runtime, "Cell runtime differs from qualified runtime")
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
        if status["status"]=="COMPLETE":
            require(status.get("paper10_status")=="COMPLETE_10_SEEDS","Merged paper evidence incomplete")
            ready=read("paper_10seeds/PAPER10_READY.json")
            require(ready==status.get("paper10_export") and ready["source_plan_sha256"]==plan["plan_sha256"]
                    and ready["source_release_sha256"]==source["files_sha256"]
                    and ready["new_cells"]==len(tasks) and ready["matched_cells"]==plan["target_matched_cells"]
                    and ready["seeds"]==list(range(101,111)),"Merged evidence provenance differs")
            require(set(ready["files"])=={"service.csv","system_costs.csv","provider_resources.csv","policy_counters.csv",
                    "seed_metrics.csv","ten_seed_summary.csv","paired_contrasts.csv","cell_provenance.csv"},
                    "Wrong combined files")
            for name,info in ready["files"].items():
                safe_name(name)
                rel="paper_10seeds/"+name
                require(hashes[rel]==info["sha256"] and archive.getinfo(rel).file_size==info["bytes"],
                        "Merged table checksum differs")
            # Independently re-derive combined summaries from exported service/cost
            # rows; no need to materialize raw cell evidence to compute statistics.
            import csv, io
            from study_export import summarize
            merged={n:list(csv.DictReader(io.StringIO(archive.read("paper_10seeds/"+n).decode())))
                    for n in ("service.csv","system_costs.csv")}
            recalculated=summarize(merged)
            for name,rows in zip(("seed_metrics.csv","ten_seed_summary.csv","paired_contrasts.csv"),recalculated):
                actual=list(csv.DictReader(io.StringIO(archive.read("paper_10seeds/"+name).decode())))
                require(len(rows)==len(actual) and all({k:str(v) for k,v in row.items()}==other for row,other in zip(rows,actual)),
                        "Combined arithmetic differs: "+name)
        else:
            require(not any(n.startswith("paper_10seeds/") for n in members),"Incomplete report contains merged exports")
    return {"status":"passed","campaign_status":status["status"],"expected_tasks":len(tasks),"verified_tasks":len(verified),
            "archive_members_verified":len(hashes),"retained_task_artifacts_verified":retained,"declared_sparse_streams_omitted":omitted,
            "scope":"portable_integrity_plan_source_binding_and_verified_task_coverage_not_full_event_replay",
            "archive_sha256":path_sha(path)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("archive",type=Path)
    args=parser.parse_args(argv)
    print(json.dumps(verify_review(args.archive),sort_keys=True,indent=2))


if __name__=="__main__":main()
