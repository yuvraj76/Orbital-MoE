#!/usr/bin/env python3
"""Replay six policy prefixes and compare them with the corresponding production requests."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECORDS = HERE / "figure2_records" / "request_records.csv.gz"
# (case, seed, number of requests, first task index). Each cohort completes
# before the next scheduled arrival in *every* policy, so the cut is causal.
CASES = {"short": ("B45", 109, 1, 30), "overlap": ("B75", 106, 14, 96)}
ARMS = ("local", "lf", "eager", "random", "mpo_route_demand_4q", "mpo_no_protection_wait")
FIELDS = ("request_id", "arrival_s", "deadline_s", "source_node", "home_provider",
          "template_id", "trace_id", "status", "failure_reason", "completion_s",
          "latency_s", "stages_completed", "stages_total", "kv_bytes", "kv_released")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def references(profile):
    case, seed, n, base = CASES[profile]
    plan = read(HERE / "figure2_plan.json")["tasks"]
    tasks = plan[base:base + len(ARMS)]
    require(tuple(t["arm"] for t in tasks) == ARMS and
            all(t["case"] == case and t["seed"] == seed and t["index"] == i
                for i, t in enumerate(tasks, base)), "Unexpected probe selection")
    records = {t["id"]: {} for t in tasks}
    with gzip.open(RECORDS, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task_id"] in records and int(row["request_id"]) <= n:
                group = records[row["task_id"]]
                rid = int(row["request_id"])
                require(rid not in group, "Duplicate reference request")
                group[rid] = row
    for tid, group in records.items():
        require(set(group) == set(range(n + 1)), f"{tid} lacks the prefix or next request")
        next_arrival = float(group[n]["arrival_s"])
        require(all(group[i]["status"] == "completed" and float(group[i]["completion_s"]) < next_arrival
                    for i in range(n)), f"{tid} prefix is affected by later arrivals")
    return tasks, records, n


def compare(rows, group, n, tid):
    require(len(rows) == n and {int(r["request_id"]) for r in rows} == set(range(n)),
            f"{tid} request count or IDs differ")
    for row in rows:
        require(set(row) == set(FIELDS), f"{tid} request fields differ")
        ref = group[int(row["request_id"])]
        for field in FIELDS:
            a, b = row[field], ref[field]
            if field in ("completion_s", "latency_s"):
                same = math.isfinite(float(a)) and abs(float(a) - float(b)) <= 1e-7
            else:
                same = a == b
            require(same, f"{tid} request {row['request_id']} {field} produced {a!r}, expected {b!r}")


def check_one(task, output, n, group):
    tid = task["id"]
    result = subprocess.run([sys.executable, "-B", str(HERE / "replay_figure2.py"),
                             "--index", str(task["index"]), "--prefix-requests", str(n),
                             "--output", str(output)], cwd=ROOT, check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    require(report["task_id"] == tid and report["complete_arrival_stream"] is False and
            report["observed_requests"] == n and report["status"] == "passed", "Unexpected probe scope")
    target = output / "probes" / f"{tid}_compact_n{n}"
    receipt = read(target / "PROBE_PASSED.json")
    relative = "condition/" + task["base_policy"] + "/requests.csv.gz"
    require(receipt["source"]["simulator_release_sha256"] == read(ROOT / "simulator/RELEASE_MANIFEST.json")["files_sha256"]
            and receipt["artifact_hashes"][relative] == file_sha(target / relative), "Probe provenance differs")
    with gzip.open(target / relative, "rt", encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    compare(rows, group, n, tid)
    return {"task_id": tid, "arm": task["arm"], "requests_matched": n,
            "stages_matched": sum(int(r["stages_completed"]) for r in rows),
            "latency_s_by_request": [float(r["latency_s"]) for r in sorted(rows, key=lambda r: int(r["request_id"]))],
            "gap_before_next_arrival_s": float(group[n]["arrival_s"]) - max(float(r["completion_s"]) for r in rows),
            "receipt_sha256": file_sha(target / "PROBE_PASSED.json")}


def replay(output, profile, workers):
    require(sys.version_info >= (3, 10) and not sys.flags.optimize, "Use Python 3.10+ without optimization")
    require(not output.is_symlink(), "Choose a new output directory")
    output = output.expanduser().resolve()
    require(output != ROOT and ROOT not in output.parents and output not in ROOT.parents and not output.exists(),
            "Choose a new external directory for each replay")
    subprocess.run([sys.executable, "-B", str(ROOT / "verify_package.py")], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    tasks, records, n = references(profile)
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda t: check_one(t, output, n, records[t["id"]]), tasks))
    result = {"schema": "orbital_moe_replay_check_v1", "status": "passed", "profile": profile,
              "full_stream_cells_executed": 0, "policy_prefixes": len(results),
              "requests_per_policy": n, "reference_sha256": file_sha(RECORDS),
              "manifest_sha256": file_sha(ROOT / "MANIFEST_SHA256.json"), "results": results}
    (output / "MATCH.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory outside this repository")
    parser.add_argument("--profile", choices=CASES, default="short")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.output, args.profile, args.workers), indent=2, allow_nan=False))
    except subprocess.CalledProcessError as exc:
        parser.exit(2, f"Replay subprocess failed. {exc.stderr or exc.stdout or exc}\n")
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(2, f"Replay check failed. {exc}\n")


if __name__ == "__main__":
    main()
