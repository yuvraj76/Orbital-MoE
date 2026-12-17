#!/usr/bin/env python3
"""Verify and summarize the configured experiment campaign.

All scientific tables are derived from verified raw per-cell artifacts. A failed
or missing cell prevents COMPLETE. Each result must match its source and plan.
The seed, not the request or token, is the replication unit for intervals.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import csv
import fcntl
import gzip
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile
from typing import Callable
import zipfile

HERE = Path(__file__).resolve().parent
EPS = 1e-8
CORE = ("local", "lf", "eager", "random", "mpo_route_demand_4q", "mpo_no_protection_wait")
PRIMARY = "mpo_route_demand_4q"
META = ("task_id", "phase", "purpose", "input_id", "case", "experiment", "value", "seed",
        "arm", "policy_label", "quota_fraction", "stage_overhead_s")
IDENTITY = ("request_id", "arrival_s", "deadline_s", "source_node", "home_provider",
            "template_id", "trace_id", "stages_total", "kv_bytes")
T975 = {1:12.7062047364321, 2:4.30265272969614, 3:3.18244630528426,
        4:2.7764451051978, 5:2.57058183563631, 6:2.44691184879168,
        7:2.36462425159278, 8:2.30600413520417, 9:2.2621571628541}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_run_root(path):
    """Keep mutable report outputs separate from the immutable source tree."""
    path=Path(path).resolve()
    source=HERE.resolve().parent
    require(path != source and source not in path.parents and path not in source.parents,
            "Run directory must be separate from the immutable release")
    path.mkdir(parents=True,exist_ok=True)
    return path


def finite(value, name="value"):
    require(not isinstance(value, bool), name + " is boolean")
    number = float(value)
    require(math.isfinite(number), name + " is nonfinite")
    return number


def integer(value, name="count"):
    result = int(value)
    require(not isinstance(value, bool) and str(result) == str(value), name + " is not an integer")
    return result


def optional(value):
    return None if value in (None, "") else finite(value)


def mean(values):
    return statistics.fmean(values) if values else None


def percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*quantile
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high]-ordered[low])*(position-low)


def close(actual, expected, name, rel=1e-9, abs_tol=1e-7):
    require(math.isclose(finite(actual, name), finite(expected, name), rel_tol=rel, abs_tol=abs_tol),
            name + " does not reconcile")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def csv_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                "Missing or duplicate CSV header " + str(path))
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()), "Malformed CSV row " + str(path))
            yield row


class CsvSink:
    def __init__(self, path, fields):
        self.path = Path(path)
        self.fields = tuple(fields)
        require(len(set(self.fields)) == len(self.fields), "Duplicate output fields")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.raw = self.path.open("xb")
        self.compressed = None
        if self.path.suffix == ".gz":
            self.compressed = gzip.GzipFile(fileobj=self.raw, filename="", mode="wb", mtime=0)
        self.text = io.TextIOWrapper(self.compressed or self.raw, encoding="utf8", newline="")
        self.writer = csv.DictWriter(self.text, fieldnames=self.fields, extrasaction="raise", lineterminator="\n")
        self.writer.writeheader()
        self.rows = 0

    def write(self, row):
        require(set(row) <= set(self.fields), "Unrecognized report field")
        for value in row.values():
            if isinstance(value, float):
                require(math.isfinite(value), "Nonfinite output value")
        self.writer.writerow(row)
        self.rows += 1

    def close(self):
        self.text.close()
        if not self.raw.closed:
            self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def metadata(task):
    return {key: task["id"] if key == "task_id" else task.get(key) for key in META}


def normalized_identity(rows):
    return [{key: rows[rid][key] for key in IDENTITY} for rid in sorted(rows)]


def identity_sha(rows):
    return hashlib.sha256(json.dumps(normalized_identity(rows),sort_keys=True,separators=(",", ":")).encode()).hexdigest()


@dataclass
class Cell:
    task: dict
    directory: Path
    requests: dict
    paper: dict
    summary: dict
    providers: list
    nodes: list
    links: list
    diagnostics: dict
    timing_requests: dict
    timing_stats: list
    timing_means: dict
    costs: dict


def timing_data(directory, requests, provider_ids):
    timing = {}
    for row in csv_rows(directory / "token_timing/requests.csv.gz"):
        rid = integer(row["request_id"], "timing request ID")
        require(rid not in timing and rid in requests, "Duplicate or unknown timing request")
        actual = requests[rid]
        require(row["request_status"] == actual["status"] and row["trace_id"] == actual["trace_id"]
                and row["template_id"] == actual["template_id"] and row["home_provider"] == actual["home_provider"],
                "Timing/native request identity differs")
        require(integer(row["observed_stage_joins"]) == integer(actual["stages_completed"]), "Timing join count differs")
        close(row["arrival_s"], actual["arrival_s"], "Timing arrival", abs_tol=0)
        close(row["deadline_s"], actual["deadline_s"], "Timing deadline", abs_tol=0)
        close(row["terminal_s"], actual["completion_s"], "Timing terminal", abs_tol=0)
        planned, observed, unobserved = (integer(row[name]) for name in
                ("planned_decode_groups", "observed_decode_groups", "unobserved_decode_groups"))
        require(0 <= observed <= planned and unobserved == planned-observed, "Decode coverage differs")
        require(integer(row["observed_successive_intervals"]) == max(0,observed-1), "Interval count differs")
        if actual["status"] == "completed":
            require(observed == planned, "Completed request has missing decode groups")
        timing[rid] = row
    require(set(timing) == set(requests), "Missing timing request rows")
    intervals = defaultdict(list)
    counts = Counter()
    previous = {}
    groups_by_cohort = defaultdict(list)
    for row in csv_rows(directory / "token_timing/decode_groups.csv.gz"):
        rid = integer(row["request_id"])
        require(rid in timing and row["request_status"] == requests[rid]["status"], "Unknown or mislabeled decode group")
        require(integer(row["decode_group_index"]) == counts[rid], "Missing/duplicate/reordered decode group")
        require(row["home_provider"] == requests[rid]["home_provider"] and row["template_id"] == requests[rid]["template_id"]
                and row["trace_id"] == requests[rid]["trace_id"], "Decode-group identity differs")
        joined = finite(row["final_layer_join_s"])
        close(row["elapsed_from_arrival_s"], joined-finite(requests[rid]["arrival_s"]), "Decode elapsed")
        delta = optional(row["interval_since_previous_decode_join_s"])
        if rid in previous:
            require(delta is not None and delta >= -EPS, "Missing or negative interval")
            close(delta, joined-previous[rid], "Successive decode interval")
            intervals[rid].append(delta)
            provider = requests[rid]["home_provider"]
            groups_by_cohort["all_observed", "all"].append(delta)
            groups_by_cohort["all_observed", provider].append(delta)
            cohort = "completed_requests" if requests[rid]["status"] == "completed" else "failed_requests_observed_prefix"
            groups_by_cohort[cohort, "all"].append(delta)
            groups_by_cohort[cohort, provider].append(delta)
        else:
            require(delta is None, "First decode group cannot have an inter-token interval")
            close(row["elapsed_from_arrival_s"], timing[rid]["arrival_to_first_decode_group_join_s"], "First decode latency")
        require(joined <= finite(requests[rid]["deadline_s"])+EPS and joined <= finite(requests[rid]["completion_s"])+EPS,
                "Decode join beyond terminal deadline")
        counts[rid] += 1
        previous[rid] = joined
    for rid,row in timing.items():
        require(counts[rid] == integer(row["observed_decode_groups"]), "Missing decoded boundary rows")
    result = []
    for cohort in ("all_observed", "completed_requests", "failed_requests_observed_prefix"):
        for provider in ("all", *sorted(provider_ids,key=int)):
            rs = [row for rid,row in timing.items() if (provider == "all" or row["home_provider"] == provider)
                  and (cohort == "all_observed" or (requests[rid]["status"] == "completed") == (cohort == "completed_requests"))]
            first = [finite(r["arrival_to_first_decode_group_join_s"]) for r in rs if r["arrival_to_first_decode_group_join_s"] != ""]
            prefill = [finite(r["arrival_to_prefill_completion_s"]) for r in rs if r["arrival_to_prefill_completion_s"] != ""]
            its = groups_by_cohort[cohort,provider]
            result.append({"cohort":cohort,"home_provider":provider,"requests":len(rs),
                "requests_with_first_decode":len(first),"requests_with_complete_prefill":len(prefill),
                "planned_decode_groups":sum(integer(r["planned_decode_groups"]) for r in rs),
                "observed_decode_groups":sum(integer(r["observed_decode_groups"]) for r in rs),
                "unobserved_decode_groups":sum(integer(r["unobserved_decode_groups"]) for r in rs),
                "partial_decode_requests":sum(integer(r["layers_joined_in_incomplete_decode_group"]) > 0 for r in rs),
                "observed_intervals":len(its),"first_decode_mean_s":mean(first),
                "first_decode_p50_s":percentile(first,.5),"first_decode_p95_s":percentile(first,.95),
                "prefill_mean_s":mean(prefill),"prefill_p95_s":percentile(prefill,.95),
                "inter_token_mean_s":mean(its),"inter_token_p50_s":percentile(its,.5),"inter_token_p95_s":percentile(its,.95)})
    return timing, result, {rid:mean(intervals[rid]) for rid in timing}


def read_cell(directory, task):
    directory = Path(directory)
    policy_dir = directory / "condition" / task["base_policy"]
    requests = {}
    for row in csv_rows(policy_dir / "requests.csv.gz"):
        rid = integer(row["request_id"])
        require(rid >= 0 and rid not in requests, "Duplicate request ID")
        require(row["status"] in ("completed", "failed"), "Nonterminal request")
        arrival, deadline, terminal = (finite(row[k]) for k in ("arrival_s","deadline_s","completion_s"))
        require(arrival <= terminal+EPS and terminal <= deadline+EPS, "Terminal request outside deadline")
        close(row["latency_s"], terminal-arrival, "Request latency")
        if row["status"] == "completed":
            require(not row["failure_reason"] and integer(row["stages_completed"]) == integer(row["stages_total"]), "Invalid successful request")
        else:
            require(bool(row["failure_reason"]), "Failure lacks a reason")
        require(row["kv_released"] == "1", "KV state not released")
        requests[rid] = row
    require(set(requests) == set(range(len(requests))), "Request ID coverage differs")
    require(len(requests) == task["expected_input_binding"]["matched_inputs"]["request_count"], "Offered count differs from plan")
    require(identity_sha(requests) == task["expected_request_identity_sha256"], "Immutable request fields differ from plan")
    paper, summary = load_json(policy_dir / "paper_summary.json"), load_json(policy_dir / "summary.json")
    successes = [r for r in requests.values() if r["status"] == "completed"]
    for data in (paper,summary):
        require(data["request_count"] == len(requests) and data["completed_requests"] == len(successes), "Native summary request counts differ")
    require(paper["failed_requests"] == len(requests)-len(successes), "Failure total differs")
    require(paper["failure_reasons"] == dict(Counter(r["failure_reason"] for r in requests.values() if r["status"] == "failed")), "Failure-reason totals differ")
    close(paper["completion_ratio"], len(successes)/len(requests) if requests else 0, "Completion ratio")
    latencies = [finite(r["latency_s"]) for r in successes]
    for key,value in (("success_latency_mean_s",mean(latencies)),("success_latency_p50_s",percentile(latencies,.5)),("success_latency_p95_s",percentile(latencies,.95))):
        require((paper[key] is None) == (value is None), "Success latency missingness differs")
        if value is not None:
            close(paper[key],value,key)
    providers = list(csv_rows(policy_dir / "provider_summary.csv.gz"))
    nodes = list(csv_rows(policy_dir / "node_summary.csv.gz"))
    links = list(csv_rows(policy_dir / "link_summary.csv.gz"))
    require(len({r["provider"] for r in providers}) == len(providers), "Duplicate provider row")
    require(len({r["node"] for r in nodes}) == len(nodes), "Duplicate node row")
    require(len({r["link_id"] for r in links}) == len(links), "Duplicate link row")
    provider_by_node = {integer(r["node"]):integer(r["provider"]) for r in nodes}
    for row in providers:
        rs = [r for r in requests.values() if r["home_provider"] == row["provider"]]
        require(integer(row["request_count"]) == len(rs) and integer(row["completed_requests"]) == sum(r["status"] == "completed" for r in rs), "Provider service totals differ")
        for power in ("compute","tx","rx"):
            close(row[power+"_energy_wh"],sum(finite(n[power+"_energy_wh"]) for n in nodes if n["provider"] == row["provider"]),"Provider energy")
    require(set(provider_by_node.values()) == {integer(r["provider"]) for r in providers}, "Provider/node scope differs")
    service_energy = sum(finite(n[k+"_energy_wh"]) for n in nodes for k in ("compute","tx","rx"))
    close(paper["dynamic_service_energy_wh"],service_energy,"Service energy")
    require((paper["dynamic_service_energy_per_completed_request_wh"] is None) == (len(successes)==0), "Wh/completion missingness differs")
    if successes:
        close(paper["dynamic_service_energy_per_completed_request_wh"],service_energy/len(successes),"Wh/completion")
    for key in ("home_branch_count","selected_branch_count"):
        require(sum(integer(r[key]) for r in providers) == paper["decision_count"], "Provider branch totals differ")
    for key in ("offload_in_branch_count","offload_out_branch_count"):
        require(sum(integer(r[key]) for r in providers) == paper["cross_provider_branch_count"], "Foreign branch totals differ")
    boundary_bytes = byte_hops = 0.0
    for row in links:
        u,v = integer(row["u"]),integer(row["v"])
        require(u in provider_by_node and v in provider_by_node, "Link references unknown node")
        volume = finite(row["serialized_bytes"])
        require(volume >= 0, "Negative serialized volume")
        close(volume,finite(row["busy_s"])*finite(row["bandwidth_mbps"])*1e6/8,"Serialized link bytes",abs_tol=1e-5)
        byte_hops += volume
        if provider_by_node[u] != provider_by_node[v]:
            boundary_bytes += volume
    diagnostics = load_json(directory / "diagnostics/diagnostic_metrics.json")
    control = diagnostics["analytical_equivalent"]
    require(control["total_messages"] == control["quote_request_reply_messages"] + control["admission_request_reply_messages"], "Control-message total differs")
    close(control["total_bytes"],control["total_messages"]*control["message_bytes"],"Analytical control bytes")
    timing, timing_stats, timing_means = timing_data(directory,requests,{r["provider"] for r in providers})
    costs = {"offered":len(requests),"completed":len(successes),"dynamic_service_energy_wh":service_energy,
        "dynamic_wh_per_completion":service_energy/len(successes) if successes else None,
        "boundary_data_bytes":boundary_bytes,"serialized_byte_hops":byte_hops,
        "boundary_data_bytes_per_completion":boundary_bytes/len(successes) if successes else None,
        "serialized_byte_hops_per_completion":byte_hops/len(successes) if successes else None,
        "analytical_control_messages":control["total_messages"],"analytical_control_bytes":control["total_bytes"],
        "control_message_bytes":control["message_bytes"],
        "analytical_control_bytes_per_completion":control["total_bytes"]/len(successes) if successes else None,
        "fresh_quote_queries":diagnostics.get("counters",{}).get("fresh_quote_queries",0),
        "admission_attempts":diagnostics.get("counters",{}).get("admission_attempts",0),
        "max_fresh_queries_in_one_dispatch":diagnostics.get("counters",{}).get("max_fresh_queries_in_one_dispatch",0),
        "selected_foreign_branches":paper["cross_provider_branch_count"],"decision_count":paper["decision_count"],
        "compute_wait_mean_s":paper["compute_wait_mean_s"],"link_wait_mean_s":paper["link_wait_mean_s"],
        "max_compute_queue":paper["max_compute_queue"],"max_link_queue":paper["max_link_queue"],
        "minimum_active_battery_margin_wh":optional(paper["minimum_active_battery_margin_wh"]),
        "minimum_battery_margin_wh":optional(paper["minimum_battery_margin_wh"])}
    return Cell(task,directory,requests,paper,summary,providers,nodes,links,diagnostics,timing,timing_stats,timing_means,costs)


def service_rows(cell):
    for provider in ("all", *[r["provider"] for r in cell.providers]):
        rows = [r for r in cell.requests.values() if provider == "all" or r["home_provider"] == provider]
        successful = [r for r in rows if r["status"] == "completed"]
        latencies = [finite(r["latency_s"]) for r in successful]
        yield {"home_provider":provider,"offered":len(rows),"completed":len(successful),"failed":len(rows)-len(successful),
               "completion_ratio":len(successful)/len(rows) if rows else None,"success_latency_mean_s":mean(latencies),
               "success_latency_p50_s":percentile(latencies,.5),"success_latency_p95_s":percentile(latencies,.95)}


def paired_rows(candidate, reference, family, emit_request):
    require(candidate.task["input_id"] == reference.task["input_id"], "Pairing different condition inputs")
    require(normalized_identity(candidate.requests) == normalized_identity(reference.requests), "Pairing unmatched immutable requests")
    rows = []
    for provider in ("all", *[r["provider"] for r in candidate.providers]):
        rids = [rid for rid,r in candidate.requests.items() if provider == "all" or r["home_provider"] == provider]
        counts = Counter()
        a_latency,b_latency,deltas,first_deltas,itl_deltas = [],[],[],[],[]
        for rid in rids:
            a,b = candidate.requests[rid],reference.requests[rid]
            sa,sb = a["status"] == "completed",b["status"] == "completed"
            outcome = "both" if sa and sb else "candidate_only" if sa else "reference_only" if sb else "neither"
            counts[outcome] += 1
            delta = first_delta = itl_delta = None
            if sa and sb:
                la,lb = finite(a["latency_s"]),finite(b["latency_s"])
                delta = la-lb
                a_latency.append(la);b_latency.append(lb);deltas.append(delta)
                af,bf = optional(candidate.timing_requests[rid]["arrival_to_first_decode_group_join_s"]),optional(reference.timing_requests[rid]["arrival_to_first_decode_group_join_s"])
                if af is not None and bf is not None:
                    first_delta = af-bf;first_deltas.append(first_delta)
                ai,bi = candidate.timing_means[rid],reference.timing_means[rid]
                if ai is not None and bi is not None:
                    itl_delta = ai-bi;itl_deltas.append(itl_delta)
            if provider == "all":
                emit_request({"comparison_family":family,"candidate_task_id":candidate.task["id"],"reference_task_id":reference.task["id"],
                    "input_id":candidate.task["input_id"],"case":candidate.task["case"],"seed":candidate.task["seed"],"request_id":rid,"home_provider":a["home_provider"],
                    "candidate_arm":candidate.task["arm"],"reference_arm":reference.task["arm"],
                    "candidate_stage_overhead_s":candidate.task["stage_overhead_s"],"reference_stage_overhead_s":reference.task["stage_overhead_s"],
                    "candidate_status":a["status"],"reference_status":b["status"],"outcome":outcome,
                    "completion_difference":int(sa)-int(sb),"common_success_latency_difference_s":delta,
                    "common_success_first_decode_difference_s":first_delta,"common_success_request_mean_inter_token_difference_s":itl_delta})
        offered=len(rids);ca=counts["both"]+counts["candidate_only"];cb=counts["both"]+counts["reference_only"]
        rows.append({"comparison_family":family,"candidate_task_id":candidate.task["id"],"reference_task_id":reference.task["id"],
            "input_id":candidate.task["input_id"],"case":candidate.task["case"],"experiment":candidate.task["experiment"],"value":candidate.task["value"],"seed":candidate.task["seed"],
            "candidate_arm":candidate.task["arm"],"reference_arm":reference.task["arm"],
            "candidate_stage_overhead_s":candidate.task["stage_overhead_s"],"reference_stage_overhead_s":reference.task["stage_overhead_s"],
            "home_provider":provider,"offered":offered,"candidate_completed":ca,"reference_completed":cb,
            "both_completed":counts["both"],"candidate_only":counts["candidate_only"],"reference_only":counts["reference_only"],"neither":counts["neither"],
            "completion_difference":ca-cb,"completion_difference_pp":100*(ca-cb)/offered if offered else None,
            "common_success_latency_difference_mean_s":mean(deltas),"common_success_candidate_latency_p95_s":percentile(a_latency,.95),
            "common_success_reference_latency_p95_s":percentile(b_latency,.95),"common_success_first_decode_pairs":len(first_deltas),
            "common_success_first_decode_difference_mean_s":mean(first_deltas),"common_success_request_mean_itl_pairs":len(itl_deltas),
            "common_success_request_mean_itl_difference_mean_s":mean(itl_deltas),
            "dynamic_service_energy_difference_wh":candidate.costs["dynamic_service_energy_wh"]-reference.costs["dynamic_service_energy_wh"] if provider == "all" else None,
            "boundary_data_difference_bytes":candidate.costs["boundary_data_bytes"]-reference.costs["boundary_data_bytes"] if provider == "all" else None})
    return rows


def comparison_specs(tasks):
    """Predeclared comparisons, including pairs whose current outputs are absent."""
    lookup = {(t["input_id"],t["arm"],t["stage_overhead_s"]):t for t in tasks}
    specs=[]
    by_input=defaultdict(list)
    for task in tasks:
        by_input[task["input_id"]].append(task)
    for input_id, group in sorted(by_input.items()):
        core={t["arm"]:t for t in group if t["phase"] == "core"}
        require(set(core) == set(CORE) and len([t for t in group if t["phase"] == "core"]) == len(CORE), "Plan lacks exactly six core policies for " + input_id)
        for i,reference in enumerate(CORE):
            for candidate in CORE[i+1:]:
                specs.append(("core",core[candidate],core[reference]))
        for task in group:
            if task["phase"] == "delay":
                specs.append(("stage_overhead",task,core[PRIMARY]))
            elif task["arm"] == "mpo_route_lf_4q":
                specs.append(("demand_gate",core[PRIMARY],task))
            elif task["arm"] == "route_aware_eager":
                specs.append(("route_readiness",task,core["eager"]))
        for suffix in ("005","010","020","050"):
            demand=core[PRIMARY] if suffix == "010" else lookup.get((input_id,"mpo_route_demand_q"+suffix,0.0))
            random=lookup.get((input_id,"mpo_route_random_q"+suffix,0.0))
            if demand is not None and random is not None:
                specs.append(("ranking_at_fixed_quota",demand,random))
        for task in group:
            if task["arm"].startswith("mpo_route_demand_q"):
                specs.append(("quota_at_fixed_ranking",task,core[PRIMARY]))
            elif task["arm"].startswith("mpo_route_random_q") and task["arm"] != "mpo_route_random_q010":
                ref=lookup.get((input_id,"mpo_route_random_q010",0.0))
                require(ref is not None,"Random quota contrast missing its1% plan reference")
                specs.append(("quota_at_fixed_ranking",task,ref))
    require(len({(family,c["id"],r["id"]) for family,c,r in specs}) == len(specs),"Duplicate planned contrast")
    return specs


def contrast_key(family,candidate,reference,provider):
    return (family,candidate["case"],candidate["arm"],reference["arm"],
            candidate["stage_overhead_s"],reference["stage_overhead_s"],str(provider))


def seed_intervals(paired, specs, providers):
    expected=defaultdict(set)
    for family,candidate,reference in specs:
        for provider in ("all",*providers):
            expected[contrast_key(family,candidate,reference,provider)].add(candidate["seed"])
    grouped=defaultdict(list)
    for row in paired:
        key=(row["comparison_family"],row["case"],row["candidate_arm"],row["reference_arm"],row["candidate_stage_overhead_s"],row["reference_stage_overhead_s"],row["home_provider"])
        grouped[key].append(row)
    for key,wanted in sorted(expected.items(),key=str):
        rows=grouped[key]
        require(len({r["seed"] for r in rows}) == len(rows),"Duplicate seed in contrast")
        observed={r["seed"] for r in rows}
        require(observed <= wanted,"Unexpected seed in contrast")
        for metric in ("completion_difference_pp","common_success_latency_difference_mean_s","common_success_first_decode_difference_mean_s",
                       "common_success_request_mean_itl_difference_mean_s","dynamic_service_energy_difference_wh","boundary_data_difference_bytes"):
            if key[-1] != "all" and metric in ("dynamic_service_energy_difference_wh","boundary_data_difference_bytes"):
                continue
            vals=[r[metric] for r in rows if r[metric] is not None]
            n=len(vals);estimate=mean(vals);sd=statistics.stdev(vals) if n>=2 else None
            tcrit=T975.get(n-1);half=tcrit*sd/math.sqrt(n) if tcrit is not None and sd is not None else None
            yield {"comparison_family":key[0],"case":key[1],"candidate_arm":key[2],"reference_arm":key[3],
                "candidate_stage_overhead_s":key[4],"reference_stage_overhead_s":key[5],"home_provider":key[6],"metric":metric,
                "expected_seed_count":len(wanted),"verified_seed_count":len(observed),"contributing_seed_count":n,
                "expected_seeds":"|".join(map(str,sorted(wanted))),"verified_seeds":"|".join(map(str,sorted(observed))),
                "mean_paired_difference":estimate,"sample_sd":sd,"t_critical_975":tcrit,
                "pointwise_ci95_low":estimate-half if half is not None else None,"pointwise_ci95_high":estimate+half if half is not None else None,
                "complete_contrast":observed == wanted,"replication_unit":"matched_workload_seed",
                "interpretation":"descriptive_three_seed" if len(wanted)==3 else "pointwise_paired_t_no_multiplicity_adjustment"}


def atomic_json(path, data):
    atomic_bytes(path,(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))


def atomic_bytes(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix="."+path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:stream.write(data)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def archive_review(run):
    """Archive only the verified snapshot, rejecting changes to retained cells.

    Failed or newly arriving cells stay in the run directory. Their identifiers
    and verification errors remain in STATUS and task_coverage, but their bytes
    cannot poison a portable partial report or silently join its verified set.
    """
    run=Path(run);destination=run/"final_experiments_review.zip"
    status=load_json(run/"STATUS.json")
    verified=set(status["verified_task_ids"])
    require(len(verified)==len(status["verified_task_ids"]),"Duplicate archive snapshot cell")
    expected={};allowed_omissions=set()
    for task_id in sorted(verified):
        prefix="cells/"+task_id+"/"
        receipt_path=run/prefix/"RUN_PASSED.json"
        raw=receipt_path.read_bytes()
        receipt_sha=hashlib.sha256(raw).hexdigest()
        require(receipt_sha==status["receipt_sha256_by_task"][task_id],"Verified receipt changed before archive: "+task_id)
        receipt=json.loads(raw)
        expected[prefix+"RUN_PASSED.json"]=receipt_sha
        for rel,sha in receipt["artifact_hashes"].items():
            require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and Path(rel).as_posix()==rel,
                    "Unsafe receipt artifact path")
            expected[prefix+rel]=sha
        omitted_name=prefix+"diagnostics/sparse_causal_trace.jsonl.gz"
        if omitted_name in expected:allowed_omissions.add(omitted_name)
    fd,tmp=tempfile.mkstemp(prefix=".review.",suffix=".zip",dir=run);os.close(fd)
    hashes={};omitted=[]
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
            for path in sorted(run.rglob("*")):
                rel=path.relative_to(run)
                is_cell=rel.parts[0]=="cells"
                if is_cell and (len(rel.parts)<3 or rel.parts[1] not in verified):
                    continue
                if not is_cell and (any(part.startswith(".") for part in rel.parts) or path==destination
                                    or path.name=="REVIEW_ARCHIVE.json" or path.suffix==".zip"):
                    continue
                if not path.is_file():continue
                require(not path.is_symlink(),"Refusing symlink in review outputs")
                name=rel.as_posix()
                if is_cell:require(name in expected,"Unreceipted artifact appeared during archive: "+name)
                if name in allowed_omissions:
                    omitted.append(name);continue
                raw=path.read_bytes()
                hashes[name]=hashlib.sha256(raw).hexdigest()
                if is_cell:require(hashes[name]==expected[name],"Verified artifact changed during archive: "+name)
                archive.writestr(name,raw)
            require(set(expected)-set(hashes)<=allowed_omissions,"Verified artifact disappeared during archive")
            archive.writestr("ARCHIVE_SHA256.json",json.dumps(hashes,sort_keys=True,indent=2)+"\n")
        with zipfile.ZipFile(tmp) as archive:
            require(archive.testzip() is None,"Review ZIP CRC failure")
        os.replace(tmp,destination)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return {"path":str(destination),"sha256":hashlib.sha256(destination.read_bytes()).hexdigest(),"size_bytes":destination.stat().st_size,
            "members_hashed":len(hashes),"omitted_sparse_streams":omitted}


def build_report(run,plan,release_sha,verify_cell_fn:Callable|None=None,make_archive=True):
    """Run under the caller's report lock. Injectable verifier supports isolated QA."""
    if verify_cell_fn is None:
        from common import verify_cell as verify_cell_fn
    run=safe_run_root(run)
    tasks=plan["tasks"];plan_sha=plan["plan_sha256"]
    require(len({t["id"] for t in tasks})==len(tasks),"Duplicate task IDs in plan")
    require([t["index"] for t in tasks]==list(range(len(tasks))),"Noncontiguous task indices")
    require(len({(t["input_id"],t["arm"],t["stage_overhead_s"]) for t in tasks})==len(tasks),"Duplicate scientific cell")
    specs=comparison_specs(tasks)
    expected_count=plan.get("new_full_stream_simulations",len(tasks))
    require(expected_count==len(tasks),"Plan expected-task count differs")
    verified=[];bad=[];coverage=[];paired=[];all_service=[];provider_ids=set();counts={};receipt_hashes={}
    stage=Path(tempfile.mkdtemp(prefix=".analysis.",dir=run))
    sinks={}
    try:
        def emit(name,row):
            if name not in sinks:
                sinks[name]=CsvSink(stage/name,list(row))
            require(set(row)==set(sinks[name].fields),"Inconsistent table schema "+name)
            sinks[name].write(row)
        for task in tasks:
            directory=run/"cells"/task["id"]
            receipt_file=directory/"RUN_PASSED.json"
            receipt_hashes[task["id"]]=hashlib.sha256(receipt_file.read_bytes()).hexdigest() if receipt_file.is_file() else None
            entry={**metadata(task),"verification_status":"failed","verification_error":""}
            try:
                receipt=verify_cell_fn(directory,task,release_sha,plan_sha)
                require(receipt["status"]=="passed" and receipt["input_binding"]==task["expected_input_binding"],"Cell input receipt differs")
                cell=read_cell(directory,task)
                require(hashlib.sha256(receipt_file.read_bytes()).hexdigest()==receipt_hashes[task["id"]],
                        "Receipt changed during report verification")
            except Exception as exc:
                entry["verification_error"]=type(exc).__name__+": "+str(exc)
                bad.append({"index":task["index"],"task_id":task["id"],"error":entry["verification_error"],
                            "failed_receipt_sha256":receipt_hashes[task["id"]]})
                coverage.append(entry)
                continue
            # Only verified, internally reconciled cells enter scientific tables.
            verified.append(task);entry["verification_status"]="passed";coverage.append(entry)
            meta=metadata(task)
            for row in service_rows(cell):
                item={**meta,**row};emit("service.csv",item);all_service.append(item)
            emit("system_costs.csv",{**meta,**cell.costs})
            for row in cell.providers:
                provider_ids.add(row["provider"]);emit("provider_resources.csv",{**meta,**row})
            for row in cell.nodes:emit("node_resources.csv.gz",{**meta,**row})
            for row in cell.links:emit("link_resources.csv.gz",{**meta,**row})
            for row in cell.requests.values():emit("request_records.csv.gz",{**meta,**row})
            for row in cell.timing_requests.values():emit("token_requests.csv.gz",{**meta,**row})
            for row in cell.timing_stats:emit("token_summary.csv",{**meta,**row})
            for reason,number in sorted(cell.paper["failure_reasons"].items()):
                emit("failure_reasons.csv",{**meta,"failure_reason":reason,"requests":number})
            for name,value in sorted(cell.diagnostics.get("counters",{}).items()):
                emit("policy_counters.csv",{**meta,"counter":name,"counter_value":value})
            for row in cell.paper.get("federation_admission",{}).get("provider_rows",[]):
                for name,value in sorted(row["counters"].items()):
                    emit("admission_counters.csv",{**meta,"provider":row["provider"],"counter":name,"counter_value":value})
        for row in coverage:emit("task_coverage.csv",row)
        valid_ids={t["id"] for t in verified}
        by_input=defaultdict(list)
        for spec in specs:
            if spec[1]["id"] in valid_ids and spec[2]["id"] in valid_ids:
                by_input[spec[1]["input_id"]].append(spec)
        for input_id,group in sorted(by_input.items()):
            needed={task["id"]:task for _,c,r in group for task in (c,r)}
            cells={tid:read_cell(run/"cells"/tid,task) for tid,task in needed.items()}
            core_cells={c.task["arm"]:c for c in cells.values() if c.task["phase"]=="core"}
            if "lf" in core_cells:
                lf=core_cells["lf"]
                lf_service={r["home_provider"]:r for r in service_rows(lf)}
                for arm,cell in core_cells.items():
                    if arm=="lf":continue
                    service={r["home_provider"]:r for r in service_rows(cell)}
                    delta=service["all"]["completed"]-lf_service["all"]["completed"]
                    preserve=all(row["completed"]>=lf_service[p]["completed"] for p,row in service.items() if p!="all")
                    cap_applies=arm in (PRIMARY,"mpo_no_protection_wait")
                    observed=cell.costs["max_fresh_queries_in_one_dispatch"]
                    emit("service_guardrails.csv",{**metadata(cell.task),"reference_arm":"lf",
                        "offered":service["all"]["offered"],"system_completion_difference":delta,
                        "strict_system_gain":delta>0,"every_home_origin_noninferior":preserve,
                        "a2_allowed_system_deficit":service["all"]["offered"]//50 if cell.task["case"]=="A2" else None,
                        "a2_within_declared_allowance":delta>=-(service["all"]["offered"]//50) if cell.task["case"]=="A2" else None,
                        "b90_strict_gain_and_home_preservation":delta>0 and preserve if cell.task["case"]=="B90" else None,
                        "four_quote_cap_applies":cap_applies,"max_fresh_quotes_observed":observed,
                        "four_quote_cap_pass":observed<=4 if cap_applies else None,
                        "interpretation":"descriptive_matched_seed_screen_not_a_home_service_guarantee"})
            for family,candidate,reference in group:
                rows=paired_rows(cells[candidate["id"]],cells[reference["id"]],family,
                    lambda row:emit("paired_requests.csv.gz",row))
                paired.extend(rows)
                for row in rows:emit("paired_service.csv",row)
        for row in seed_intervals(paired,specs,sorted(provider_ids,key=int)):
            emit("seed_contrasts.csv",row)
        # Curve summaries always use the common101–103 cohort, including anchors.
        curve=defaultdict(list)
        for row in all_service:
            if row["phase"]=="core" and row["seed"] in (101,102,103):
                curve[row["case"],row["arm"],row["home_provider"]].append(row)
        for (case,arm,provider),rows in sorted(curve.items()):
            ratio=[r["completion_ratio"] for r in rows if r["completion_ratio"] is not None]
            emit("curve_completion_three_seed.csv",{"case":case,"experiment":rows[0]["experiment"],"value":rows[0]["value"],"arm":arm,
                "home_provider":provider,"expected_seeds":"101|102|103","verified_seeds":"|".join(str(r["seed"]) for r in sorted(rows,key=lambda r:r["seed"])),
                "complete_cohort":{r["seed"] for r in rows}=={101,102,103},"mean_completion_ratio":mean(ratio),
                "minimum_seed_ratio":min(ratio) if ratio else None,"maximum_seed_ratio":max(ratio) if ratio else None,
                "pooled_offered":sum(r["offered"] for r in rows),"pooled_completed":sum(r["completed"] for r in rows)})
        for name,sink in sinks.items():sink.close();counts[name]=sink.rows
        sinks={}
        atomic_json(stage/"EXTRACTION.json",{"schema":"mpo_final_report_v1","release_sha256":release_sha,"plan_sha256":plan_sha,
            "expected_tasks":expected_count,"verified_tasks":len(verified),"table_rows":counts,
            "table_sha256":{name:hashlib.sha256((stage/name).read_bytes()).hexdigest() for name in counts},
            "replication_unit":"matched_workload_seed","timing_scope":"simulated_model_stage_joins_not_end_user_output_delivery",
            "omitted_raw_stream":"diagnostics/sparse_causal_trace.jsonl.gz","conditional_latency_rule":"individual_successes_and_separately_common_successes",
            "pointwise_interval_method":"paired_seed_t_95_percent_no_multiplicity_adjustment","curve_seed_cohort":[101,102,103]})
        destination=run/"analysis"
        backup=None
        if destination.exists():
            backup=Path(tempfile.mkdtemp(prefix=".analysis.previous.",dir=run));backup.rmdir();os.replace(destination,backup)
        try:os.replace(stage,destination)
        except Exception:
            if backup is not None:os.replace(backup,destination)
            raise
        if backup is not None:shutil.rmtree(backup)
        status={"schema":"mpo_final_report_status_v1","status":"COMPLETE" if len(verified)==expected_count and not bad else "INCOMPLETE",
                "expected_tasks":expected_count,"verified_tasks":len(verified),"release_sha256":release_sha,"plan_sha256":plan_sha,
                "verified_task_ids":[t["id"] for t in verified],"failed_missing":bad,"retry_indices":[r["index"] for r in bad],
                "verified_indices":[t["index"] for t in verified],"unverified_indices":[r["index"] for r in bad],
                "receipt_sha256_by_task":receipt_hashes,
                "expected_core_tasks":sum(t["phase"]=="core" for t in tasks),
                "verified_core_tasks":sum(t["phase"]=="core" for t in verified),"omitted_raw_streams":["diagnostics/sparse_causal_trace.jsonl.gz"]}
        atomic_json(run/"STATUS.json",status)
        atomic_json(run/"PLAN.json",plan)
        if make_archive:
            source_manifest=HERE/"RELEASE_MANIFEST.json"
            require(source_manifest.is_file(),"Source release manifest required for portable review")
            manifest=load_json(source_manifest)
            require(manifest["files_sha256"]==release_sha,"Source manifest differs from report release")
            source_plan=HERE/"design/PLAN.json"
            require(load_json(source_plan)==plan,"Report plan differs from source release")
            raw_plan=source_plan.read_bytes()
            require(hashlib.sha256(raw_plan).hexdigest()==manifest["files"]["design/PLAN.json"]["sha256"],
                    "Source release plan checksum differs")
            atomic_bytes(run/"PLAN.json",raw_plan)
            atomic_json(run/"RELEASE_MANIFEST.json",manifest)
            archive=archive_review(run)
            atomic_json(run/"REVIEW_ARCHIVE.json",archive)
        return status
    except Exception as exc:
        for sink in sinks.values():
            try:sink.close()
            except Exception:pass
        atomic_json(run/"STATUS.json",{"schema":"mpo_final_report_status_v1","status":"REPORT_FAILED","expected_tasks":expected_count,
            "verified_tasks":len(verified),"release_sha256":release_sha,"plan_sha256":plan_sha,"report_error":type(exc).__name__+": "+str(exc),
            "failed_missing":bad,"retry_indices":[r["index"] for r in bad],"verified_indices":[t["index"] for t in verified],
            "unverified_indices":[r["index"] for r in bad],"receipt_sha256_by_task":receipt_hashes})
        raise
    finally:
        if stage.exists():shutil.rmtree(stage)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    args=parser.parse_args(argv)
    args.run=safe_run_root(args.run)
    from common import read_plan,verify_release
    release_sha=verify_release(HERE)
    plan=read_plan(HERE/"design/PLAN.json")
    with (args.run/".report.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=build_report(args.run,plan,release_sha)
    print(json.dumps({k:status[k] for k in ("status","expected_tasks","verified_tasks")},sort_keys=True))
    return 0 if status["status"]=="COMPLETE" else 2


if __name__=="__main__":
    raise SystemExit(main())
