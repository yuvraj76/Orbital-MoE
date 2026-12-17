"""Independent synthetic-table and mutation tests of report correctness.

These fixtures test extraction and statistics, not simulator physics. The real
release additionally qualifies report.py against actual simulator outputs.
"""
from __future__ import annotations
from copy import deepcopy
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import report
import verify_review


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,"wt",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_source(plan):
    raw=(json.dumps(plan,indent=2,sort_keys=True)+"\n").encode()
    files={"design/PLAN.json":{"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}}
    return {"schema":"mpo_final_release_v1","release":"1.24.0","files":files,"files_sha256":verify_review.digest(files)}


def fixture(root):
    base={"local":"provider_local_fifo","lf":"federated_local_first_fifo","eager":"federated_cooperative_fifo",
          "random":"federated_random_feasible_fifo","mpo_route_demand_4q":"federated_quota_protected_fifo",
          "mpo_no_protection_wait":"federated_quota_protected_fifo"}
    plan={"schema":"report_test_fixture_not_production","tasks":[],"new_full_stream_simulations":18}
    for seed in (101,102,103):
        for arm_i,arm in enumerate(report.CORE):
            index=len(plan["tasks"])
            task={"id":f"{index:03d}_A2_s{seed}_{arm}","index":index,"phase":"core","purpose":"six_policy_matched_comparison",
                "input_id":f"A2_s{seed}","case":"A2","experiment":"A_load","value":2.,"seed":seed,"rate_rpm":2.,
                "arm":arm,"policy_label":arm,"quota_fraction":.01 if arm==report.PRIMARY else None,"stage_overhead_s":0.,"base_policy":base[arm],
                "expected_input_binding":{"matched_inputs":{"request_count":3},"matched_input_sha256":f"input{seed}"}}
            taskdir=root/"cells"/task["id"];pol=taskdir/"condition"/base[arm]
            records=[];timing=[];groups=[]
            good=({0} if arm=="local" else {0,1} if arm=="lf" else {0,2} if arm=="eager" else {0,1,2})
            for rid in range(3):
                arrival=rid*.1;status="completed" if rid in good else "failed"
                latency=1+arm_i*.1+rid*.2+(seed-101)*.01 if status=="completed" else 2.5
                terminal=arrival+latency
                observed=2 if status=="completed" else 1 if rid==1 else 0
                joins=observed+1 if observed else 0
                record={"request_id":str(rid),"arrival_s":str(arrival),"deadline_s":str(arrival+10),"source_node":str(rid),
                    "home_provider":str(rid),"template_id":"0","trace_id":"fixture","status":status,
                    "failure_reason":"" if status=="completed" else "request_deadline","completion_s":str(terminal),
                    "latency_s":str(latency),"stages_completed":str(joins),"stages_total":"3","kv_bytes":"1024","kv_released":"1"}
                records.append(record)
                first=latency-.2 if observed==2 else .7 if observed else ""
                timing.append({"request_id":str(rid),"template_id":"0","trace_id":"fixture","home_provider":str(rid),"request_status":status,
                    "failure_reason":record["failure_reason"],"arrival_s":str(arrival),"deadline_s":record["deadline_s"],"terminal_s":str(terminal),
                    "observed_stage_joins":str(joins),"planned_prefill_groups":"1","observed_prefill_groups":"1" if observed else "0",
                    "represented_prefill_tokens":"1","planned_decode_groups":"2","observed_decode_groups":str(observed),"unobserved_decode_groups":str(2-observed),
                    "layers_joined_in_incomplete_decode_group":"0","arrival_to_prefill_completion_s":"0.4" if observed else "",
                    "arrival_to_first_decode_group_join_s":str(first),"observed_successive_intervals":str(max(0,observed-1)),
                    "coverage":"all_decode_groups_observed" if observed==2 else "observed_prefix_only" if observed else "no_complete_decode_group_observed"})
                for i in range(observed):
                    elapsed=first+i*.2
                    groups.append({"request_id":str(rid),"template_id":"0","trace_id":"fixture","home_provider":str(rid),"request_status":status,
                        "decode_group_index":str(i),"logical_group_index":str(i+1),"final_layer_id":"0","final_layer_join_s":str(arrival+elapsed),
                        "elapsed_from_arrival_s":str(elapsed),"interval_since_previous_decode_join_s":"" if i==0 else ".2"})
            task["expected_request_identity_sha256"]=report.identity_sha({int(r["request_id"]):r for r in records})
            plan["tasks"].append(task)
            lats=[float(r["latency_s"]) for r in records if r["status"]=="completed"]
            paper={"request_count":3,"completed_requests":len(good),"failed_requests":3-len(good),"completion_ratio":len(good)/3,
                "failure_reasons":{} if len(good)==3 else {"request_deadline":3-len(good)},
                "success_latency_mean_s":sum(lats)/len(lats),"success_latency_p50_s":report.percentile(lats,.5),"success_latency_p95_s":report.percentile(lats,.95),
                "dynamic_service_energy_wh":3.,"dynamic_service_energy_per_completed_request_wh":3./len(good),
                "decision_count":6,"cross_provider_branch_count":6,"compute_wait_mean_s":0.,"link_wait_mean_s":0.,
                "max_compute_queue":1,"max_link_queue":1,"minimum_active_battery_margin_wh":1.,"minimum_battery_margin_wh":1.}
            providers=[{"provider":str(i),"request_count":"1","completed_requests":str(int(i in good)),"home_branch_count":"2","selected_branch_count":"2",
                "offload_in_branch_count":"2","offload_out_branch_count":"2","compute_energy_wh":"1.0","tx_energy_wh":"0.0","rx_energy_wh":"0.0"} for i in range(3)]
            nodes=[{"node":str(i),"provider":str(i),"compute_energy_wh":"1.0","tx_energy_wh":"0.0","rx_energy_wh":"0.0"} for i in range(3)]
            links=[{"link_id":str(i),"u":str(i),"v":str(i+1),"serialized_bytes":"125000.0","busy_s":"1.0","bandwidth_mbps":"1.0"} for i in range(2)]
            write_csv(pol/"requests.csv.gz",records);write_csv(pol/"provider_summary.csv.gz",providers);write_csv(pol/"node_summary.csv.gz",nodes);write_csv(pol/"link_summary.csv.gz",links)
            write_json(pol/"paper_summary.json",paper);write_json(pol/"summary.json",{"request_count":3,"completed_requests":len(good)})
            write_csv(taskdir/"token_timing/requests.csv.gz",timing);write_csv(taskdir/"token_timing/decode_groups.csv.gz",groups)
            write_json(taskdir/"diagnostics/diagnostic_metrics.json",{"counters":{"fresh_quote_queries":1,"admission_attempts":1},
                "analytical_equivalent":{"total_messages":4,"quote_request_reply_messages":2,"admission_request_reply_messages":2,"message_bytes":128,"total_bytes":512}})
            write_json(taskdir/"TASK.json",task)
            for name,status in (("VALIDATION.json","passed"),("DEADLINE_AUDIT.json","PASS"),("FINAL_CLOCK_AUDIT.json","passed"),("POLICY_AUDIT.json","passed")):
                write_json(taskdir/name,{"status":status})
    plan["plan_sha256"]=verify_review.digest(plan)
    for task in plan["tasks"]:
        path=root/"cells"/task["id"]
        hashes={p.relative_to(path).as_posix():file_hash(p) for p in path.rglob("*") if p.is_file()}
        write_json(path/"RUN_PASSED.json",{"status":"passed","task_id":task["id"],"arm":task["arm"],"base_policy":task["base_policy"],
            "release_sha256":fixture_source(plan)["files_sha256"],"plan_sha256":plan["plan_sha256"],"complete_arrival_stream":True,"evidence_mode":"compact",
            "input_binding":task["expected_input_binding"],"artifact_hashes":hashes})
    return plan


def fixture_verifier(path,task,release_sha,plan_sha):
    receipt=report.load_json(path/"RUN_PASSED.json")
    report.require(receipt["task_id"]==task["id"] and receipt["release_sha256"]==release_sha and receipt["plan_sha256"]==plan_sha,"Fixture receipt mismatch")
    for rel,expected in receipt["artifact_hashes"].items():
        report.require(file_hash(path/rel)==expected,"Fixture artifact mismatch")
    return receipt


def rehash_cell(directory):
    r=report.load_json(directory/"RUN_PASSED.json")
    r["artifact_hashes"]={p.relative_to(directory).as_posix():file_hash(p) for p in directory.rglob("*") if p.is_file() and p.name!="RUN_PASSED.json"}
    write_json(directory/"RUN_PASSED.json",r)


class ReportTests(unittest.TestCase):
    def setUp(self):
        # Some restricted runtimes fall back to cwd for temporary directories.
        # Keep fixtures beside, and never inside, the immutable release even
        # when unittest is launched from the release directory itself.
        scratch = Path(tempfile.gettempdir()).resolve()
        if scratch == ROOT.parent or ROOT.parent in scratch.parents:
            scratch = ROOT.parent.parent
        self.tmp = tempfile.TemporaryDirectory(prefix="report_test_", dir=scratch)
        self.root=Path(self.tmp.name);self.plan=fixture(self.root)
        self.release_sha=fixture_source(self.plan)["files_sha256"]
    def tearDown(self):self.tmp.cleanup()
    def build(self):return report.build_report(self.root,self.plan,self.release_sha,fixture_verifier,make_archive=False)

    def test_balanced_complete_and_exact_pair_denominators(self):
        status=self.build();self.assertEqual(status["status"],"COMPLETE");self.assertEqual(status["verified_tasks"],18)
        pairs=list(report.csv_rows(self.root/"analysis/paired_service.csv"))
        row=next(r for r in pairs if r["candidate_arm"]==report.PRIMARY and r["reference_arm"]=="lf" and r["seed"]=="101" and r["home_provider"]=="all")
        self.assertEqual([row[k] for k in ("offered","both_completed","candidate_only","reference_only","neither")],["3","2","1","0","0"])
        self.assertAlmostEqual(float(row["completion_difference_pp"]),100/3)
        self.assertAlmostEqual(float(row["common_success_latency_difference_mean_s"]),.3)
        coverage=list(report.csv_rows(self.root/"analysis/token_summary.csv"))
        failed=next(r for r in coverage if r["arm"]=="local" and r["seed"]=="101" and r["cohort"]=="failed_requests_observed_prefix" and r["home_provider"]=="all")
        self.assertEqual((failed["requests"],failed["observed_decode_groups"],failed["unobserved_decode_groups"],failed["observed_intervals"]),("2","1","3","0"))
        self.assertEqual(failed["inter_token_mean_s"],"")

    def test_missing_cell_prevents_complete_and_identifies_retry(self):
        task=self.plan["tasks"][5];(self.root/"cells"/task["id"]/"RUN_PASSED.json").unlink()
        status=self.build();self.assertEqual(status["status"],"INCOMPLETE");self.assertEqual(status["retry_indices"],[5]);self.assertEqual(status["verified_tasks"],17)
        contrast=next(r for r in report.csv_rows(self.root/"analysis/seed_contrasts.csv") if r["candidate_arm"]=="mpo_no_protection_wait" and r["reference_arm"]=="lf" and r["home_provider"]=="all" and r["metric"]=="completion_difference_pp")
        self.assertEqual((contrast["expected_seed_count"],contrast["verified_seed_count"],contrast["complete_contrast"]),("3","2","False"))

    def test_resigned_wrong_summary_is_rejected_by_metric_audit(self):
        task=self.plan["tasks"][4];cell=self.root/"cells"/task["id"]
        path=cell/"condition"/task["base_policy"]/"paper_summary.json";data=report.load_json(path);data["completed_requests"]+=1;write_json(path,data);rehash_cell(cell)
        status=self.build();self.assertEqual(status["status"],"INCOMPLETE");self.assertEqual(status["retry_indices"],[4])

    def test_resigned_missing_decode_boundary_is_rejected(self):
        task=self.plan["tasks"][4];cell=self.root/"cells"/task["id"]
        path=cell/"token_timing/decode_groups.csv.gz";rows=list(report.csv_rows(path));write_csv(path,rows[:-1]);rehash_cell(cell)
        status=self.build();self.assertEqual(status["status"],"INCOMPLETE");self.assertEqual(status["retry_indices"],[4])

    def test_duplicate_task_plan_rejected(self):
        self.plan["tasks"][1]["id"]=self.plan["tasks"][0]["id"]
        with self.assertRaisesRegex(ValueError,"Duplicate task IDs"):self.build()

    def test_cli_rejects_source_ancestors_descendants_and_symlinks_before_writing(self):
        alias=self.root/"source_alias";alias.symlink_to(ROOT,target_is_directory=True)
        descendant=ROOT/"prohibited_report_test_output"
        self.assertFalse(descendant.exists())
        with patch("common.verify_release") as verification,patch.object(report,"build_report") as build:
            for bad in (ROOT,ROOT.parent,descendant,alias):
                with self.subTest(path=bad),self.assertRaisesRegex(ValueError,"separate from the immutable release"):
                    report.main(["--run",str(bad)])
            verification.assert_not_called();build.assert_not_called()
        self.assertFalse(descendant.exists())
        allowed=self.root/"allowed_run"
        self.assertEqual(report.safe_run_root(allowed),allowed.resolve());self.assertTrue(allowed.is_dir())

    def test_zero_common_success_is_missing_latency(self):
        self.build()
        paired=list(report.csv_rows(self.root/"analysis/paired_service.csv"))
        row=next(r for r in paired if r["candidate_arm"]=="eager" and r["reference_arm"]=="lf" and r["home_provider"]=="1")
        self.assertEqual(row["both_completed"],"0");self.assertEqual(row["common_success_latency_difference_mean_s"],"")

    def test_paired_seed_t_interval_uses_seed_differences(self):
        tasks=[{"id":str(s),"case":"x","arm":"a","stage_overhead_s":0,"seed":s} for s in (101,102,103)]
        reference=[{**t,"id":"r"+t["id"],"arm":"b"} for t in tasks]
        specs=[("core",a,b) for a,b in zip(tasks,reference)];rows=[]
        for t,value in zip(tasks,(1.,2.,3.)):
            rows.append({"comparison_family":"core","case":"x","candidate_arm":"a","reference_arm":"b","candidate_stage_overhead_s":0,
                "reference_stage_overhead_s":0,"home_provider":"all","seed":t["seed"],"completion_difference_pp":value,
                "common_success_latency_difference_mean_s":None,"common_success_first_decode_difference_mean_s":None,"common_success_request_mean_itl_difference_mean_s":None,
                "dynamic_service_energy_difference_wh":None,"boundary_data_difference_bytes":None})
        result=next(r for r in report.seed_intervals(rows,specs,[]) if r["metric"]=="completion_difference_pp")
        self.assertEqual(result["mean_paired_difference"],2.);self.assertEqual(result["sample_sd"],1.)
        self.assertAlmostEqual(result["pointwise_ci95_low"],2-4.30265272969614/(3**.5))

    def test_portable_archive_receipt_integrity_and_tamper(self):
        self.build();write_json(self.root/"RELEASE_MANIFEST.json",fixture_source(self.plan))
        result=report.archive_review(self.root);path=Path(result["path"])
        verified=verify_review.verify_review(path,_expected_tasks=18)
        self.assertEqual(verified["status"],"passed");self.assertEqual(verified["verified_tasks"],18)
        replacement=self.root/"corrupt.zip"
        with zipfile.ZipFile(path) as source,zipfile.ZipFile(replacement,"w") as target:
            for name in source.namelist():
                raw=source.read(name)
                if name=="STATUS.json":
                    data=json.loads(raw);data["verified_tasks"]-=1;raw=json.dumps(data).encode()
                target.writestr(name,raw)
        with self.assertRaisesRegex(ValueError,"Archive payload changed"):verify_review.verify_review(replacement,_expected_tasks=18)

    def test_partial_archive_excludes_corrupt_and_new_cells(self):
        task=self.plan["tasks"][4];cell=self.root/"cells"/task["id"]
        path=cell/"condition"/task["base_policy"]/"paper_summary.json"
        data=report.load_json(path);data["completed_requests"]+=1;write_json(path,data)
        status=self.build();self.assertEqual(status["retry_indices"],[4])
        write_json(self.root/"RELEASE_MANIFEST.json",fixture_source(self.plan))
        write_json(self.root/"cells"/"new_cell_after_snapshot"/"RUN_PASSED.json",{"unverified":True})
        result=report.archive_review(self.root)
        verified=verify_review.verify_review(result["path"],_expected_tasks=18)
        self.assertEqual((verified["campaign_status"],verified["verified_tasks"]),("INCOMPLETE",17))
        with zipfile.ZipFile(result["path"]) as archive:
            self.assertFalse(any(n.startswith("cells/"+task["id"]+"/") or "new_cell_after_snapshot" in n for n in archive.namelist()))

    def test_archive_rejects_mutation_after_verified_snapshot(self):
        self.build();task=self.plan["tasks"][4]
        path=self.root/"cells"/task["id"]/"POLICY_AUDIT.json";write_json(path,{"status":"changed_after_report"})
        with self.assertRaisesRegex(ValueError,"Verified artifact changed"):report.archive_review(self.root)

    def test_resigned_partial_archive_cannot_claim_complete(self):
        task=self.plan["tasks"][4];(self.root/"cells"/task["id"]/"RUN_PASSED.json").unlink()
        self.build();write_json(self.root/"RELEASE_MANIFEST.json",fixture_source(self.plan))
        result=report.archive_review(self.root);replacement=self.root/"false_complete.zip"
        with zipfile.ZipFile(result["path"]) as source,zipfile.ZipFile(replacement,"w") as target:
            hashes={}
            for name in source.namelist():
                if name=="ARCHIVE_SHA256.json":continue
                raw=source.read(name)
                if name=="STATUS.json":
                    data=json.loads(raw);data["status"]="COMPLETE";raw=json.dumps(data).encode()
                target.writestr(name,raw);hashes[name]=hashlib.sha256(raw).hexdigest()
            target.writestr("ARCHIVE_SHA256.json",json.dumps(hashes))
        with self.assertRaisesRegex(ValueError,"False COMPLETE"):verify_review.verify_review(replacement,_expected_tasks=18)

    def test_source_manifest_plan_binding_cannot_be_replaced(self):
        self.build();source=fixture_source(self.plan)
        source["files"]["design/PLAN.json"]["sha256"]="0"*64
        source["files_sha256"]=verify_review.digest(source["files"])
        write_json(self.root/"RELEASE_MANIFEST.json",source)
        status=report.load_json(self.root/"STATUS.json");status["release_sha256"]=source["files_sha256"];write_json(self.root/"STATUS.json",status)
        result=report.archive_review(self.root)
        with self.assertRaisesRegex(ValueError,"not bound to the declared source"):verify_review.verify_review(result["path"],_expected_tasks=18)


if __name__=="__main__":unittest.main(verbosity=2)
