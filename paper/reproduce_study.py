#!/usr/bin/env python3
"""Recompute the retained ten-seed low-load, bandwidth and control-study results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "study_results"
spec = importlib.util.spec_from_file_location("study_paper_statistics", HERE / "reproduce.py")
paper = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = paper
spec.loader.exec_module(paper)
require, close = paper.require, paper.close
IDENTITY = ("request_id", "arrival_s", "deadline_s", "source_node", "home_provider", "template_id",
            "trace_id", "stages_total", "kv_bytes")
ANALYSIS = ("request_records.csv.gz", "node_resources.csv.gz", "link_resources.csv.gz",
            "provider_resources.csv", "policy_counters.csv", "service.csv", "system_costs.csv")
EXPORTS = ("seed_metrics.csv", "cell_provenance.csv", "ten_seed_summary.csv", "paired_contrasts.csv")
METRICS = ("completion_pct", "peer_completion_pct", "foreign_branches", "dynamic_service_energy_wh")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_catalog(directory=DATA):
    directory = Path(directory).resolve()
    catalog = read(directory / "CATALOG.json")
    require(catalog["schema"] == "orbital_moe_retained_study_records_v1" and
            digest({k: v for k, v in catalog.items() if k != "catalog_sha256"}) == catalog["catalog_sha256"],
            "Retained-study catalog identity differs")
    expected = {"PLAN.json"} | {"analysis/" + n for n in ANALYSIS} | {"paper_10seeds/" + n for n in EXPORTS}
    require(set(catalog["files"]) == expected and catalog["seeds"] == list(paper.SEEDS), "Retained-study file/seed coverage differs")
    for name, info in catalog["files"].items():
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe study-data path")
        file = directory.joinpath(*relative.parts)
        require(directory in file.resolve().parents and not file.is_symlink() and file.is_file() and
                file.stat().st_size == info["bytes"] and paper.file_sha256(file) == info["sha256"] and
                info["sha256"] == info["source_member_sha256"] and info["transformations"] == [],
                "Retained-study file differs: " + name)
    require({p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} == expected | {"CATALOG.json"},
            "Unexpected retained-study data files")
    return catalog


def grouped(table, key="task_id"):
    result = defaultdict(list)
    for row in table:
        result[row[key]].append(row)
    return result


def unique(table, key, description):
    result = {row[key]: row for row in table}
    require(len(result) == len(table), "Duplicate " + description)
    return result


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)


def cell_metrics(task, tables):
    """Validate a cell's tabulated counts, energy and logical control traffic."""
    tid = task["id"]
    service = unique(tables["service.csv"][tid], "home_provider", "origin-provider row")
    providers = unique(tables["provider_resources.csv"][tid], "provider", "provider-resource row")
    require(len(tables["system_costs.csv"][tid]) == 1 and set(service) == {"all", "0", "1", "2"}
            and set(providers) == {"0", "1", "2"}, "Incomplete service/resource records: " + tid)
    cost = tables["system_costs.csv"][tid][0]
    for provider, row in service.items():
        offered, done, failed = (paper.count(row[k], k) for k in ("offered", "completed", "failed"))
        require(offered > 0 and done + failed == offered, "Invalid request counts: " + tid)
        close(row["completion_ratio"], done / offered, "completion ratio: " + tid)
        if provider != "all":
            require(int(providers[provider]["request_count"]) == offered and
                    int(providers[provider]["completed_requests"]) == done, "Provider counts differ: " + tid)
    for field in ("offered", "completed", "failed"):
        require(int(service["all"][field]) == sum(int(service[p][field]) for p in ("0", "1", "2")),
                "Provider totals differ: " + tid)
    for field in ("offered", "completed"):
        require(cost[field] == service["all"][field], "Cost/service counts differ: " + tid)
    energy = sum(float(r[k]) for r in providers.values() for k in ("compute_energy_wh", "tx_energy_wh", "rx_energy_wh"))
    close(cost["dynamic_service_energy_wh"], energy, "provider dynamic energy: " + tid)
    done = int(cost["completed"])
    require(done > 0, "Missing completions for a study cost: " + tid)
    for total, per in (("dynamic_service_energy_wh", "dynamic_wh_per_completion"),
                       ("boundary_data_bytes", "boundary_data_bytes_per_completion"),
                       ("serialized_byte_hops", "serialized_byte_hops_per_completion"),
                       ("analytical_control_bytes", "analytical_control_bytes_per_completion")):
        close(cost[per], float(cost[total]) / done, "cost normalization: " + tid + "/" + per)
    messages = 2 * (int(cost["fresh_quote_queries"]) + int(cost["admission_attempts"]))
    require(int(cost["control_message_bytes"]) == 128, "Unexpected control-message size")
    close(cost["analytical_control_messages"], messages, "query/admission message count")
    close(cost["analytical_control_bytes"], messages * 128, "estimated control bytes")
    close(cost["selected_foreign_branches"], sum(int(r["offload_out_branch_count"]) for r in providers.values()),
          "foreign selections: " + tid)
    offered = int(cost["offered"])
    peers = sum(int(service[p]["offered"]) for p in ("1", "2"))
    peers_done = sum(int(service[p]["completed"]) for p in ("1", "2"))
    return {"offered": offered, "completed": done, "completion_pct": 100 * done / offered,
            "peer_offered": peers, "peer_completed": peers_done, "peer_completion_pct": 100 * peers_done / peers,
            "foreign_branches": int(cost["selected_foreign_branches"]), "dynamic_service_energy_wh": energy}


def recompute_record_cell(task, tables):
    """Recalculate service and resource quantities from the retained records."""
    tid = task["id"]
    requests = tables["request_records.csv.gz"][tid]
    nodes = unique(tables["node_resources.csv.gz"][tid], "node", "node record")
    links = unique(tables["link_resources.csv.gz"][tid], "link_id", "link record")
    require(len(nodes) == 66 and len(links) == 132, "Node/link coverage differs: " + tid)
    request_map = unique(requests, "request_id", "request ID")
    require(set(map(int, request_map)) == set(range(len(requests))), "Request ID coverage differs: " + tid)
    identity = [{key: r[key] for key in IDENTITY} for r in sorted(requests, key=lambda r: int(r["request_id"]))]
    require(digest(identity) == task["expected_request_identity_sha256"] and
            len(requests) == task["expected_input_binding"]["matched_inputs"]["request_count"],
            "Executed request inputs differ from plan: " + tid)
    for row in requests:
        arrival, deadline, terminal = (float(row[k]) for k in ("arrival_s", "deadline_s", "completion_s"))
        close(deadline - arrival, 250, "request deadline")
        close(terminal - arrival, float(row["latency_s"]), "request latency")
        require(arrival <= terminal + 1e-8 and terminal <= deadline + 1e-8 and row["kv_released"] == "1"
                and row["status"] in ("completed", "failed"), "Invalid terminal request: " + tid)
        if row["status"] == "completed":
            require(row["stages_completed"] == row["stages_total"] and not row["failure_reason"],
                    "Invalid completed request: " + tid)
        else:
            require(bool(row["failure_reason"]), "Failure reason is missing: " + tid)
    for recorded in tables["service.csv"][tid]:
        home = recorded["home_provider"]
        cohort = [r for r in requests if home == "all" or r["home_provider"] == home]
        success = [r for r in cohort if r["status"] == "completed"]
        require(int(recorded["offered"]) == len(cohort) and int(recorded["completed"]) == len(success),
                "Service counts differ from requests: " + tid)
        if success:
            latencies = [float(r["latency_s"]) for r in success]
            for key, value in (("success_latency_mean_s", statistics.mean(latencies)),
                               ("success_latency_p50_s", percentile(latencies, .5)),
                               ("success_latency_p95_s", percentile(latencies, .95))):
                close(recorded[key], value, "success latency from requests: " + tid)
    energy = sum(float(r[k]) for r in nodes.values() for k in ("compute_energy_wh", "tx_energy_wh", "rx_energy_wh"))
    boundary = sum(float(r["serialized_bytes"]) for r in links.values() if nodes[r["u"]]["provider"] != nodes[r["v"]]["provider"])
    cost = tables["system_costs.csv"][tid][0]
    close(cost["dynamic_service_energy_wh"], energy, "dynamic energy from nodes: " + tid)
    close(cost["boundary_data_bytes"], boundary, "boundary data from links: " + tid)
    close(cost["serialized_byte_hops"], sum(float(r["serialized_bytes"]) for r in links.values()), "serialized byte hops")
    for node in nodes.values():
        close(node["compute_energy_wh"], float(node["compute_busy_s"]) * 160 / 3600, "compute energy from busy time")
    for link in links.values():
        close(link["serialized_bytes"], float(link["busy_s"]) * float(link["bandwidth_mbps"]) * 1e6 / 8, "link serialization")
    for provider in tables["provider_resources.csv"][tid]:
        for field in ("compute_energy_wh", "tx_energy_wh", "rx_energy_wh"):
            close(provider[field], sum(float(n[field]) for n in nodes.values() if n["provider"] == provider["provider"]),
                  "provider energy from nodes")
    counters = unique(tables["policy_counters.csv"][tid], "counter", "policy counter")
    for field in ("fresh_quote_queries", "admission_attempts", "selected_foreign_branches", "max_fresh_queries_in_one_dispatch"):
        close(cost[field], float(counters[field]["counter_value"]), "logical counter: " + field)
    metrics = cell_metrics(task, tables)
    static = {"requests": digest(identity), "recorded_input_binding": digest(task["expected_input_binding"]),
              "nodes": digest([{k: r[k] for k in ("node", "provider", "compute_gflops")} for r in nodes.values()]),
              "links": digest([{k: r[k] for k in ("link_id", "u", "v", "bandwidth_mbps")} for r in links.values()])}
    record = {"task_id": tid, "phase": task["phase"], "case": task["case"], "seed": task["seed"], "arm": task["arm"],
              "delay_s": task["stage_overhead_s"], **metrics, "boundary_data_bytes": boundary,
              "request_identity_sha256": digest(identity)}
    return metrics, static, record


def exact_seed_group(records):
    by_seed = {int(r["seed"]): r for r in records}
    require(len(records) == len(by_seed) == 10 and tuple(sorted(by_seed)) == paper.SEEDS,
            "A study group requires exactly seeds 101–110")
    return by_seed


def paired_values(candidate, reference, metric):
    candidate, reference = exact_seed_group(candidate), exact_seed_group(reference)
    result = []
    for seed in paper.SEEDS:
        a, b = candidate[seed], reference[seed]
        require(a["input_identity_sha256"] == b["input_identity_sha256"] and a["offered"] == b["offered"],
                "Paired study observations have different request inputs")
        result.append(float(a[metric]) - float(b[metric]))
    return result


def statistic(values):
    result = paper.mean_interval(values)
    return {"n": result["n_seeds"], "mean": result["mean"], "ci95_lower": result["ci95_low"],
            "ci95_upper": result["ci95_high"]}


def derive_study():
    catalog = verify_catalog()
    base_catalog, base_tables = paper.load_verified_tables()
    require(catalog["baseline_catalog_sha256"] == base_catalog["catalog_sha256"], "Baseline reference catalog differs")
    plan = read(DATA / "PLAN.json")
    require(digest({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"] == catalog["source_plan_sha256"]
            and plan["parent_source_sha256"] == catalog["parent_source_sha256"], "Original study plan identity differs")
    loaded = {name: rows(DATA / name) for name in catalog["files"] if name != "PLAN.json"}
    require(all(len(loaded[n]) == info["rows"] for n, info in catalog["files"].items() if n in loaded), "Record row count differs")
    tables = {name: grouped(loaded["analysis/" + name]) for name in ANALYSIS}
    tasks = unique(plan["tasks"], "id", "study task")
    require(len(tasks) == 301 and all(set(t) == set(tasks) for t in tables.values()), "Exact 301-cell coverage differs")
    source_tables = {"new_extension": tables}
    source_tasks = {"new_extension": tasks}
    for source, cohort in (("v1240", "reference"), ("fig2_B60_nominal_bandwidth", "federation")):
        source_tables[source] = {name: grouped(table) for name, table in base_tables[cohort].items()}
        source_tasks[source] = unique(base_catalog["cohorts"][cohort]["tasks"], "id", "reference task")
    recomputed, raw_records, matched = {}, [], defaultdict(set)
    for task in tasks.values():
        metrics, static, record = recompute_record_cell(task, tables)
        recomputed[task["id"]] = metrics
        raw_records.append(record)
        matched[(task["case"], task["seed"])].add(digest(static))
    require(all(len(values) == 1 for values in matched.values()), "Actual requests/compute/links differ across matched policies")
    exports = {name: loaded["paper_10seeds/" + name] for name in EXPORTS}
    provenance = unique(exports["cell_provenance.csv"], "task_id", "cell provenance")
    seed_source = unique(exports["seed_metrics.csv"], "task_id", "seed observation")
    require(len(seed_source) == len(provenance) == 580 and set(seed_source) == set(provenance), "Exact 580-cell export coverage differs")
    require(Counter(r["evidence_source"] for r in seed_source.values()) ==
            {"new_extension": 301, "v1240": 237, "fig2_B60_nominal_bandwidth": 42}, "Study source mixture differs")
    seeds, groups, matching = [], defaultdict(list), defaultdict(set)
    for tid, expected in seed_source.items():
        prov, source = provenance[tid], expected["evidence_source"]
        task = source_tasks[source][tid]
        require(prov["input_identity_sha256"] == task["expected_request_identity_sha256"] and
                prov["matched_input_sha256"] == task["expected_input_binding"]["matched_input_sha256"] and
                prov["original_case"] == task["case"], "Cell provenance differs from original plan: " + tid)
        require(expected["case"] == prov["analysis_case"] and
                all(expected[k] == prov[k] for k in ("phase", "seed", "arm", "delay_s", "evidence_source")) and
                expected["phase"] == task["phase"] and expected["arm"] == task["arm"] and
                int(expected["seed"]) == task["seed"] and float(expected["delay_s"]) == task["stage_overhead_s"],
                "Study cell metadata differs: " + tid)
        require(expected["case"] == task["case"] or source == "fig2_B60_nominal_bandwidth" and
                expected["case"] == "D1.00" and task["case"] == "B60", "Unsupported condition mapping")
        metrics = recomputed[tid] if source == "new_extension" else cell_metrics(task, source_tables[source])
        for field, value in metrics.items():
            close(expected[field], value, "seed metric: " + tid + "/" + field)
        row = {"phase": expected["phase"], "case": expected["case"], "seed": int(expected["seed"]), "arm": expected["arm"],
               "delay_s": float(expected["delay_s"]), **metrics, "evidence_source": source, "task_id": tid,
               "input_identity_sha256": prov["input_identity_sha256"], "matched_input_sha256": prov["matched_input_sha256"],
               "evidence_kind": "request_and_resource_records" if source == "new_extension" else "retained_cell_tables"}
        seeds.append(row)
        key = (row["phase"], row["case"], row["arm"], row["delay_s"])
        groups[key].append(row)
        matching[(row["phase"], row["case"], row["delay_s"], row["seed"])].add((prov["input_identity_sha256"], prov["matched_input_sha256"]))
    require(all(len(v) == 1 for v in matching.values()), "Input identities differ across compared policies")
    require(len(groups) == 58, "Expected 58 ten-seed condition/policy groups")
    summary = []
    for key, records in groups.items():
        by_seed = exact_seed_group(records)
        for metric in METRICS:
            summary.append({"phase": key[0], "case": key[1], "arm": key[2], "delay_s": key[3], "metric": metric,
                            **statistic([float(by_seed[s][metric]) for s in paper.SEEDS]),
                            **{"pooled_" + field: sum(r[field] for r in records)
                               for field in ("offered", "completed", "peer_offered", "peer_completed")}})
    summary_key = lambda r: (r["phase"], r["case"], r["arm"], float(r["delay_s"]), r["metric"])
    expected_summary = {summary_key(r): r for r in exports["ten_seed_summary.csv"]}
    require(len(expected_summary) == len(summary) == 232 and set(expected_summary) == {summary_key(r) for r in summary},
            "Ten-seed summary coverage differs")
    for row in summary:
        expected = expected_summary[summary_key(row)]
        for field in ("n", "mean", "ci95_lower", "ci95_upper", "pooled_offered", "pooled_completed", "pooled_peer_offered", "pooled_peer_completed"):
            close(expected[field], row[field], "ten-seed statistic: " + field)
    contrasts = []
    require(len(exports["paired_contrasts.csv"]) == 160, "Expected 160 paired study contrasts")
    for expected in exports["paired_contrasts.csv"]:
        phase = {"bandwidth_vs_0.25": "core", "readiness_control": "support", "stage_delay": "delay"}[expected["family"]]
        a = (phase, expected["candidate_case"], expected["candidate_arm"], float(expected["candidate_delay_s"]))
        b = ("core", expected["reference_case"], expected["reference_arm"], float(expected["reference_delay_s"]))
        values = paired_values(groups[a], groups[b], expected["metric"])
        calculated = statistic(values)
        for field, value in calculated.items():
            close(expected[field], value, "paired study contrast: " + field)
        contrasts.append({**{k: v for k, v in expected.items() if k not in calculated}, **calculated})
    return catalog, base_catalog, raw_records, seeds, summary, contrasts


def generate(output):
    output = paper.output_directory(output)
    catalog, baseline, records, seeds, summary, contrasts = derive_study()
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {"record_cells.csv": records, "seed_metrics.csv": seeds, "ten_seed_summary.csv": summary, "paired_contrasts.csv": contrasts}
    for name, table in artifacts.items():
        paper.write_csv(output / name, table)
    provenance = {
        "schema": "orbital_moe_study_reproduction_v1", "evidence_scope": catalog["scope"],
        "simulations_executed": 0, "native_cell_event_histories_revalidated": False,
        "record_level_cells_recomputed": len(records), "source_bound_export_cells": len(seeds),
        "ten_seed_metric_summaries": len(summary), "paired_contrasts": len(contrasts),
        "source_release_sha256": catalog["source_release_sha256"], "source_plan_sha256": catalog["source_plan_sha256"],
        "retained_record_catalog_sha256": catalog["catalog_sha256"], "baseline_catalog_sha256": baseline["catalog_sha256"],
        "input_files": {"paper/study_results/" + k: v["sha256"] for k, v in catalog["files"].items()},
        "code_files": {p.relative_to(ROOT).as_posix(): paper.file_sha256(p)
                       for p in (Path(__file__), HERE / "reproduce.py", ROOT / "study/reference_catalog.py")},
        "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation()},
        "statistics": {"seeds": list(paper.SEEDS), "interval": "pointwise Student-t 95%, df=9; no multiplicity adjustment",
                       "contrasts": "candidate minus reference within each identical request seed before aggregation",
                       "completion": "equal-weight mean of seed completion percentages",
                       "peer_completion": "P1+P2 completed requests divided by P1+P2 offered requests within each seed"},
        "output_files": {name: {"bytes": (output / name).stat().st_size, "sha256": paper.file_sha256(output / name)} for name in artifacts},
    }
    paper.write_json(output / "PROVENANCE.json", provenance)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Result directory outside the repository")
    args = parser.parse_args(argv)
    try:
        require(sys.version_info >= (3, 10), "Use Python 3.10 or newer")
        record = generate(args.output)
        print(json.dumps({"status": "passed", "record_level_cells_recomputed": record["record_level_cells_recomputed"],
                          "source_bound_export_cells": record["source_bound_export_cells"],
                          "ten_seed_metric_summaries": record["ten_seed_metric_summaries"],
                          "paired_contrasts": record["paired_contrasts"], "simulations_executed": 0}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, "Study reproduction failed: " + str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
