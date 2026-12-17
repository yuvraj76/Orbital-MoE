#!/usr/bin/env python3
"""List, qualify, run or check the full simulation cells behind specific paper claims.

The three native runners keep their own qualification, locking and reuse rules.
Only --execute can launch production cells. Use a new external --output directory
for a fresh run. Repeating a command there revalidates existing work. After
separate shards finish, use --check on the unsharded selection for a joint report.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("claim_statistics", HERE / "reproduce.py")
paper = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = paper
spec.loader.exec_module(paper)
require = paper.require

# Plan, native runner, external run subdirectory.
PLANS = {
    "simulator": ("simulator/design/PLAN.json", "simulator/run.py", "simulator"),
    "study": ("study/design/PLAN.json", "study/study_run.py", "study"),
    "figure2": ("paper/figure2_plan.json", "paper/replay_figure2.py", "figure2-replay"),
}
TABLE = tuple(c for c, _ in paper.TABLE_CASES)
FIGURE = tuple(c for c, _ in paper.FIGURE2_CASES)
BW = ("D0.25", "D0.50", "D0.75", "D1.00", "D1.50", "D2.00")
COUNTS = {"table3": 300, "figure2": 300, "figure3": 60, "random": 10,
          "bandwidth": 360, "paper": 480, "all": 808}


@dataclass(frozen=True)
class Job:
    plan: str
    index: int
    task_id: str
    case: str
    seed: int
    arm: str
    requests: int
    claims: str
    bandwidth_case: str
    request_identity: str
    matched_inputs: str

    def covers(self, claim):
        if claim == "all":
            return True
        if claim == "paper":
            return self.case in TABLE or self.case in FIGURE
        return claim in self.claims.split("|")


def index_jobs():
    """Resolve the paper's source task IDs, including the B60 nominal-bandwidth map."""
    files = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf8"))["files"]

    def verified(name):
        path = ROOT / name
        require(not path.is_symlink() and ROOT in path.resolve().parents and
                paper.file_sha256(path) == files[name]["sha256"], f"Changed index input: {name}")
        return path

    tasks, study = {}, {}
    for plan, (name, _, _) in PLANS.items():
        entries = json.loads(verified(name).read_text(encoding="utf8"))["tasks"]
        for i, task in enumerate(entries):
            require(task["index"] == i, "Unexpected plan index")
            if task["phase"] != "core":
                continue
            key = (task["case"], task["seed"], task["arm"])
            require(key not in tasks and task["max_requests"] is None and task["stage_overhead_s"] == 0,
                    f"Duplicate or nonstandard core task: {key}")
            tasks[key] = plan, task
    for row in paper.read_rows(verified("paper/study_results/paper_10seeds/cell_provenance.csv")):
        if row["phase"] == "core" and row["analysis_case"] in BW + ("A0.5",):
            key = (row["analysis_case"], int(row["seed"]), row["arm"])
            require(key not in study, f"Repeated study record: {key}")
            study[key] = row

    result, labels = [], defaultdict(list)
    for case in TABLE + tuple(c for c in FIGURE if c not in TABLE) + ("A0.5",) + BW:
        for seed in paper.SEEDS:
            for arm in (("random",) if case == "A0.5" else paper.ARMS):
                # B60 and D1.00 have separate source IDs for 101–103. Preserve
                # those IDs. For 104–110 the same B60 run feeds both claims.
                source_case = "B60" if case == "D1.00" and seed >= 104 else case
                key = (source_case, seed, arm)
                plan, t = tasks[key]
                if case in BW or case == "A0.5":
                    r = study[case, seed, arm]
                    require(r["original_case"] == source_case and r["task_id"] == t["id"] and
                            r["input_identity_sha256"] == t["expected_request_identity_sha256"] and
                            r["matched_input_sha256"] == t["expected_input_binding"]["matched_input_sha256"],
                            f"Study provenance disagrees with the plan: {key}")
                    labels[key].append("bandwidth" if case in BW else "random")
                if case in TABLE:
                    labels[key].append("table3")
                if case in FIGURE:
                    labels[key].append("figure2")
                if case == "B90":
                    labels[key].append("figure3")
    for key, names in labels.items():
        case, seed, arm = key
        plan, t = tasks[key]
        binding = t["expected_input_binding"]
        bandwidth = ("D1.00" if case == "B60" else case) if "bandwidth" in names else ""
        result.append(Job(plan, t["index"], t["id"], case, seed, arm,
                          binding["matched_inputs"]["request_count"], "|".join(names), bandwidth,
                          t["expected_request_identity_sha256"], binding["matched_input_sha256"]))
    require(len({j.task_id for j in result}) == COUNTS["all"] and
            all(sum(j.covers(c) for j in result) == n for c, n in COUNTS.items()), "Claim coverage differs")
    return result


def select(jobs, claim, *, seed=None, arm=None, case=None, plan=None, shard="1/1"):
    rows = [j for j in jobs if j.covers(claim) and (seed is None or j.seed == seed) and
            (arm is None or j.arm == arm) and (plan is None or j.plan == plan) and
            (case is None or j.case == case or (j.bandwidth_case and j.bandwidth_case == case))]
    require(rows, "No tasks match this selection")
    require(shard.count("/") == 1 and all(v.isdecimal() for v in shard.split("/")),
            "Use --shard I/N such as 1/8")
    i, n = map(int, shard.split("/"))
    require(1 <= i <= n <= len(rows), "Use --shard I/N with 1 <= I <= N <= the filtered cell count")
    return rows[i-1::n]


def output_root(path, jobs):
    output = paper.output_directory(path)
    require(output not in ROOT.parents, "Choose an output directory separate from the repository")
    for plan in {j.plan for j in jobs}:
        run = output / PLANS[plan][2]
        require(not run.is_symlink() and (not run.exists() or run.is_dir()),
                f"Unsafe plan directory: {run}")
        for child in ("cells", "attempts", "locks", "qualification", "QUALIFIED.json", "INPUTS_VALIDATED.json"):
            require(not (run / child).is_symlink(), f"Unsafe run component: {run / child}")
    return output


def command(script, *args):
    return [sys.executable, "-B", str(ROOT / script), *map(str, args)]


def commands(jobs, output, action):
    """Run each comparison immediately after its simulation. --check needs no simulation."""
    yield "verify", command("verify_package.py"), []
    for plan, (_, runner, directory) in PLANS.items():
        selected = [j for j in jobs if j.plan == plan]
        if not selected:
            continue
        run = output / directory
        if action == "qualify":
            args = (["--check-inputs", "--output", run] if plan == "figure2" else
                    ["qualify", "--run", run, "--local"])
            yield "qualify", command(runner, *args), []
            continue
        for batch in ([selected] if action == "check" else ([j] for j in selected)):
            if action != "check":
                args = (["--index", batch[0].index, "--output", run] if plan == "figure2" else
                        ["cell", "--run", run, "--index", batch[0].index, "--local"])
                yield "cell", command(runner, *args), batch
            yield "compare", command("paper/compare_fresh.py", "--plan", plan, "--run", run,
                                     "--index", *(j.index for j in batch)), batch


def collect(results, batch, response):
    """Require exactly the requested cells, and retain only recomputed measurements."""
    require(response["schema"] == "orbital_moe_fresh_comparison_v1" and response["status"] == "passed"
            and response["plan"] == batch[0].plan and response["compared_cells"] == len(batch)
            and response["comparator_sha256"] == paper.file_sha256(HERE / "compare_fresh.py"),
            "Unexpected comparator identity, status or scope")
    indexed = {j.task_id: j for j in batch}
    cells = response["cells"]
    require(len(cells) == len(batch) and {r["task_id"] for r in cells} == set(indexed),
            "Comparator returned incomplete or different tasks")
    for row in cells:
        j = indexed[row["task_id"]]
        require(j.task_id not in results and all(row[k] == getattr(j, k) for k in
                ("index", "case", "seed", "arm", "request_identity", "matched_inputs"))
                and row["offered"] == j.requests, f"Comparator identity mismatch: {j.task_id}")
        results[j.task_id] = row


def summary(jobs, results):
    """Compute intervals only for complete seed sets and gains only with matched controls."""
    groups, rows = defaultdict(list), []
    for j in jobs:
        r = results[j.task_id]
        cell = paper.Cell(j.case, j.seed, j.arm, j.task_id, j.plan, j.request_identity, j.matched_inputs,
                          r["service"], r["costs"], r["resources"])
        groups[j.case, j.arm].append(cell)
        if j.bandwidth_case and j.bandwidth_case != j.case:
            groups[j.bandwidth_case, j.arm].append(cell)
        rows.append({**asdict(j), "receipt_sha256": r["receipt_sha256"], "completed": r["completed"],
                     "completion_pct": paper.completion_pct(cell),
                     **{f"P{p}_completion_pct": paper.completion_pct(cell, str(p)) for p in range(3)},
                     **{k: cell.costs[k] for k in ("selected_foreign_branches", "dynamic_service_energy_wh",
                                                   "boundary_data_bytes", "analytical_control_bytes")}})
    complete = {key: sorted(group, key=lambda c: c.seed) for key, group in groups.items()
                if tuple(sorted(c.seed for c in group)) == paper.SEEDS}
    stats, assisting = [], {}
    for (case, arm), group in sorted(complete.items()):
        item = {"case": case, "arm": arm, "tasks": [c.task_id for c in group],
                "completion_pct": paper.mean_interval([paper.completion_pct(c) for c in group])}
        if case in BW:
            item["mean_foreign_branches"] = statistics.mean(int(c.costs["selected_foreign_branches"]) for c in group)
        if case in FIGURE and (case, "local") in complete:
            pairs = paper.paired_gains(group, complete[case, "local"])
            item["gain_over_local_pp"] = paper.mean_interval([gain for _, _, gain in pairs])
        if case == "B90":
            item["costs"] = paper.aggregate_costs(group)
            item["origin_completion_pct"] = {f"P{p}": paper.mean_interval(
                [paper.completion_pct(c, str(p)) for c in group]) for p in range(3)}
            assisting[arm] = sum(float(c.resources[p][k]) for c in group for p in ("1", "2")
                                 for k in ("compute_energy_wh", "tx_energy_wh", "rx_energy_wh"))
        stats.append(item)
    coverage = {}
    for label, expected in COUNTS.items():
        count = sum(j.covers(label) for j in jobs)
        coverage[label] = {"compared": count, "required": expected, "complete": count == expected}
    report = {"source": "Compared full-stream cell outputs, including any verified reuse",
              "cells_compared": len(rows), "coverage": coverage, "ten_seed_groups": stats,
              "B90_assisting_dynamic_Wh": assisting}
    if "lf" in assisting and "mpo_route_demand_4q" in assisting:
        report["B90_protected_vs_lf_assisting_increase_pct"] = 100 * (
            assisting["mpo_route_demand_4q"] / assisting["lf"] - 1)
    return rows, report


def write_csv(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def write_full_paper(directory, jobs, results, plots=False):
    """Compute the table and figures from the 480 compared production outputs."""
    cells = {}
    for j in jobs:
        if not j.covers("paper"):
            continue
        r = results[j.task_id]
        cells[j.case, j.seed, j.arm] = paper.Cell(
            j.case, j.seed, j.arm, j.task_id, j.plan, j.request_identity, j.matched_inputs,
            r["service"], r["costs"], r["resources"])
    require(len(cells) == COUNTS["paper"], "All 480 paper simulations are required")
    datasets, metrics, used = paper.derive_artifacts(cells)
    require(set(used) == {c.task_id for c in cells.values()}, "Unexpected paper observations")
    directory.mkdir(exist_ok=False)
    for name, rows in datasets.items():
        paper.write_csv(directory / name, rows)
    latex = paper.table_latex(datasets["table_iii.csv"]).replace(
        "verified retained tables", "compared full-stream simulations", 1)
    (directory / "table_iii.tex").write_text(latex, encoding="utf8")
    paper.write_json(directory / "supported_text_metrics.json", metrics)
    spec = importlib.util.spec_from_file_location("numerical_targets", HERE / "check_claims.py")
    targets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(targets)
    table = targets.check_table(directory)
    gain = targets.check_figure(directory, table, 2)
    origins = targets.check_figure(directory, table, 3)
    targets.check_hotspot(directory, table, gain, origins)
    version = paper.draw_figures(directory, datasets)[1] if plots else None
    return {"source": "480 compared full-stream simulation cells", "targets": "passed",
            "matplotlib": version, "files": {p.name: paper.file_sha256(p) for p in sorted(directory.iterdir())}}


def run(jobs, output, action, plots=False):
    if plots:
        require(action == "check" and sum(j.covers("paper") for j in jobs) == COUNTS["paper"],
                "--plots requires --check with all 480 paper cells in the selection")
        paper.plotting_modules()
    output.mkdir(parents=True, exist_ok=True)
    log = Path(tempfile.mkdtemp(prefix="claim-run-", dir=output))
    print(f"{len(jobs)} selected cells. Command logs and evidence: {log}", flush=True)
    with (log / "selection.csv").open("x", encoding="utf8", newline="") as stream:
        write_csv(stream, [asdict(j) for j in jobs])
    results = {}
    manifest = paper.file_sha256(ROOT / "MANIFEST_SHA256.json")
    for i, (step, argv, batch) in enumerate(commands(jobs, output, action)):
        if step == "cell":
            print(f"[{len(results)+1}/{len(jobs)}] {batch[0].task_id}", flush=True)
        path = log / f"{i:04d}_{step}.log"
        error = path.with_suffix(".err")
        start = time.monotonic()
        with path.open("xb") as out, error.open("xb") as err:
            proc = subprocess.run(argv, cwd=ROOT, stdout=out, stderr=err)
        with (log / "commands.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps({"argv": argv, "seconds": time.monotonic() - start, "exit": proc.returncode,
                                     "stdout": path.name, "stderr": error.name}) + "\n")
        if proc.returncode:
            detail = error.read_text(encoding="utf8", errors="replace")[-1500:].strip()
            raise ValueError(f"{step} failed. Inspect {path} and {error}\n{detail}")
        if step == "compare":
            collect(results, batch, json.loads(path.read_text(encoding="utf8")))
    require(paper.file_sha256(ROOT / "MANIFEST_SHA256.json") == manifest, "Package identity changed during run")
    if action == "qualify":
        print("Qualification/input checks passed for selected plans. No production cells launched.")
        return
    rows, report = summary(jobs, results)
    report.update(schema="orbital_moe_selected_claims_v1", package_manifest_sha256=manifest, action=action,
                  counts_by_plan=dict(Counter(j.plan for j in jobs)),
                  source_task_ids=len(jobs), seeds_required=list(paper.SEEDS))
    with (log / "compared_cells.csv").open("x", encoding="utf8", newline="") as stream:
        write_csv(stream, rows)
    if report["coverage"]["paper"]["complete"]:
        report["paper_outputs"] = write_full_paper(log / "paper", jobs, results, plots)
    report["files_sha256"] = {p.name: paper.file_sha256(p) for p in sorted(log.iterdir()) if p.is_file()}
    paper.write_json(log / "comparison.json", report)
    print(f"Matched all {len(rows)} selected cells. Complete ten-seed groups: {len(report['ten_seed_groups'])}.")
    if len(rows) == 1:
        r = rows[0]
        print(f"{r['task_id']}: {r['completed']}/{r['requests']} completed ({r['completion_pct']:.8f}%).")
    for entry in report["ten_seed_groups"]:
        if entry["case"] == "A0.5" and entry["arm"] == "random":
            print(f"Random, 0.5 requests/min: {entry['completion_pct']['mean']:.10f}% across ten seeds.")
    print(f"Claim coverage and statistics: {log / 'comparison.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="CSV index to stdout. No simulation or file writes.")
    mode.add_argument("--dry-run", action="store_true", help="Print the exact --execute commands after qualification.")
    mode.add_argument("--qualify", action="store_true", help="Qualify the selected plans or verify Figure 2 inputs.")
    mode.add_argument("--execute", action="store_true", help="Run and compare every selected full-stream cell in sequence.")
    mode.add_argument("--check", action="store_true", help="Recheck existing cells and summarize, without simulation.")
    parser.add_argument("--claim", choices=COUNTS, help="paper = Table III and Figs 2–3. all adds low-load Random and bandwidth.")
    parser.add_argument("--output", type=Path, help="External parent for simulator/, study/ and figure2-replay/.")
    parser.add_argument("--plots", action="store_true", help="Draw figures with --check on the complete paper selection.")
    parser.add_argument("--plan", choices=PLANS)
    parser.add_argument("--case", help="Source case, or D1.00 for the nominal bandwidth group.")
    parser.add_argument("--seed", type=int, choices=paper.SEEDS)
    parser.add_argument("--arm", choices=paper.ARMS)
    parser.add_argument("--shard", default="1/1", help="One-based I/N after filtering, e.g. 1/8 for the first of eight shards.")
    args = parser.parse_args(argv)
    try:
        require(not args.plots or args.check, "--plots requires --check")
        require(args.list or (args.claim and args.output), "Specify --claim and --output for this action")
        require(sys.version_info >= (3, 10) and not sys.flags.optimize, "Use Python 3.10+ without optimization")
        jobs = select(index_jobs(), args.claim or "all", seed=args.seed, arm=args.arm,
                      case=args.case, plan=args.plan, shard=args.shard)
        if args.list:
            write_csv(sys.stdout, [asdict(j) for j in jobs])
            return 0
        output = output_root(args.output, jobs)
        if args.dry_run:
            for _, cmd, _ in commands(jobs, output, "execute"):
                print(shlex.join(cmd))
            return 0
        if args.execute:
            for plan in {j.plan for j in jobs}:
                receipt = "INPUTS_VALIDATED.json" if plan == "figure2" else "QUALIFIED.json"
                require((output / PLANS[plan][2] / receipt).is_file(),
                        f"Missing {plan} qualification. Run --qualify with the same selection and output first.")
        run(jobs, output, "qualify" if args.qualify else "execute" if args.execute else "check", plots=args.plots)
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
        parser.exit(2, f"Claim workflow failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
