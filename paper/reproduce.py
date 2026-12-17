#!/usr/bin/env python3
"""Reproduce Table III and Figures 2–3 from the verified reference tables."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import sys

sys.dont_write_bytecode = True

REPOSITORY = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = REPOSITORY / "study" / "reference_results"
SEEDS = tuple(range(101, 111))
T975_DF9 = 2.2621571627409915
ARMS = ("random", "local", "lf", "eager", "mpo_route_demand_4q", "mpo_no_protection_wait")
PLOT_ARMS = ("local", "lf", "eager", "random", "mpo_route_demand_4q", "mpo_no_protection_wait")
LABELS = {
    "random": "Random", "local": "Local-only", "lf": "Local-first", "eager": "Eager",
    "mpo_route_demand_4q": "Protected MPO", "mpo_no_protection_wait": "MPO-NoProtection",
}
TABLE_CASES = (
    ("A2", "balanced_2"), ("A6", "balanced_6"), ("B90", "hotspot_90"),
    ("C0.20", "low_energy"), ("D+0.10", "low_bandwidth"),
)
FIGURE2_CASES = (("A2", 100 / 3), ("B45", 45.0), ("B60", 60.0), ("B75", 75.0), ("B90", 90.0))
TABLES = ("service.csv", "system_costs.csv", "provider_resources.csv", "policy_counters.csv")


class EvidenceError(ValueError):
    """The supplied evidence cannot support the requested paper artifact."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def finite(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"Missing or invalid {label}") from exc
    require(math.isfinite(result), f"Non-finite {label}")
    return result


def count(value, label):
    result = finite(value, label)
    require(result >= 0 and result.is_integer(), f"Invalid count for {label}")
    return int(result)


def close(actual, expected, label):
    require(math.isclose(finite(actual, label), expected, rel_tol=1e-9, abs_tol=1e-7),
            f"Inconsistent {label}")


def read_rows(path):
    with Path(path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_verified_tables():
    """Use the repository's catalog checks before reading scientific values."""
    module_path = REPOSITORY / "study" / "reference_catalog.py"
    spec = importlib.util.spec_from_file_location("orbital_moe_reference_catalog", module_path)
    require(spec is not None and spec.loader is not None, "Reference catalog validator is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    catalog = module.load_catalog(REFERENCE_ROOT)
    tables = {
        cohort: {name: read_rows(REFERENCE_ROOT / f"{cohort}_{name}") for name in TABLES}
        for cohort in ("reference", "federation")
    }
    return catalog, tables


@dataclass(frozen=True)
class Cell:
    case: str
    seed: int
    arm: str
    task_id: str
    cohort: str
    request_identity: str
    matched_inputs: str
    service: dict
    costs: dict
    resources: dict


def cells_from_tables(catalog, tables):
    """Reconcile counts and totals before computing any summary."""
    cells = {}
    for cohort in ("reference", "federation"):
        service = defaultdict(dict)
        costs = {}
        resources = defaultdict(dict)
        for row in tables[cohort]["service.csv"]:
            tid, provider = row["task_id"], row["home_provider"]
            require(provider not in service[tid], f"Duplicate service row: {tid}/{provider}")
            service[tid][provider] = row
        for row in tables[cohort]["system_costs.csv"]:
            require(row["task_id"] not in costs, "Duplicate system-cost row")
            costs[row["task_id"]] = row
        for row in tables[cohort]["provider_resources.csv"]:
            tid, provider = row["task_id"], row["provider"]
            require(provider not in resources[tid], f"Duplicate provider-resource row: {tid}/{provider}")
            resources[tid][provider] = row
        for task in catalog["cohorts"][cohort]["tasks"]:
            if task["phase"] != "core":
                continue
            tid = task["id"]
            require(float(task["stage_overhead_s"]) == 0, f"Nonzero coordination treatment in core cell: {tid}")
            require(tid in service and tid in costs and tid in resources, f"Missing cell records: {tid}")
            ss, cc, rr = service[tid], costs[tid], resources[tid]
            require(set(ss) == {"all", "0", "1", "2"}, f"Missing origin-provider service records: {tid}")
            require(set(rr) == {"0", "1", "2"}, f"Missing provider-resource records: {tid}")
            for provider, row in ss.items():
                offered = count(row["offered"], "offered requests")
                completed = count(row["completed"], "completed requests")
                require(completed <= offered and count(row["failed"], "failed requests") == offered - completed,
                        f"Inconsistent request counts: {tid}/{provider}")
                if offered:
                    close(row["completion_ratio"], completed / offered, f"completion ratio: {tid}/{provider}")
                if completed:
                    for name in ("success_latency_mean_s", "success_latency_p95_s"):
                        require(finite(row[name], name) >= 0, f"Negative latency: {tid}/{provider}")
            for name in ("offered", "completed", "failed"):
                require(count(ss["all"][name], name) == sum(count(ss[str(p)][name], name) for p in range(3)),
                        f"Origin-provider counts do not sum: {tid}")
            for name in ("offered", "completed"):
                require(count(cc[name], name) == count(ss["all"][name], name), f"Service/cost counts differ: {tid}")
            energy = sum(finite(row[name], name) for row in rr.values()
                         for name in ("compute_energy_wh", "tx_energy_wh", "rx_energy_wh"))
            close(cc["dynamic_service_energy_wh"], energy, f"provider energy sum: {tid}")
            for name in ("dynamic_service_energy_wh", "boundary_data_bytes", "analytical_control_bytes"):
                require(finite(cc[name], name) >= 0, f"Negative cost: {tid}")
            done = count(cc["completed"], "completed requests")
            if done:
                for total, ratio in (("dynamic_service_energy_wh", "dynamic_wh_per_completion"),
                                     ("boundary_data_bytes", "boundary_data_bytes_per_completion"),
                                     ("analytical_control_bytes", "analytical_control_bytes_per_completion")):
                    close(cc[ratio], finite(cc[total], total) / done, f"cost denominator: {tid}/{ratio}")
            messages = 2 * (count(cc["fresh_quote_queries"], "fresh queries") + count(cc["admission_attempts"], "admission attempts"))
            require(count(cc["control_message_bytes"], "control message size") == 128, f"Unexpected control-message assumption: {tid}")
            close(cc["analytical_control_messages"], messages, f"control-message count: {tid}")
            close(cc["analytical_control_bytes"], messages * 128, f"control-byte count: {tid}")
            key = (task["case"], int(task["seed"]), task["arm"])
            require(key not in cells, f"Duplicate core condition/seed/policy: {key}")
            cells[key] = Cell(task["case"], int(task["seed"]), task["arm"], tid, cohort,
                              task["expected_request_identity_sha256"],
                              task["expected_input_binding"]["matched_input_sha256"], ss, cc, rr)
    return cells


def cohort(cells, case, arm):
    selected = sorted((cell for cell in cells.values() if cell.case == case and cell.arm == arm), key=lambda c: c.seed)
    require(tuple(cell.seed for cell in selected) == SEEDS,
            f"{case}/{LABELS.get(arm, arm)} requires exactly seeds 101–110")
    return selected


def completion_pct(cell, provider="all"):
    row = cell.service[provider]
    offered = count(row["offered"], "offered requests")
    require(offered > 0, f"Empty origin-provider cohort: {cell.task_id}/{provider}")
    return 100 * count(row["completed"], "completed requests") / offered


def mean_interval(values):
    require(len(values) == 10 and all(math.isfinite(value) for value in values),
            "A paper interval requires ten finite seed-level values")
    mean = statistics.mean(values)
    half = T975_DF9 * statistics.stdev(values) / math.sqrt(10)
    return {"n_seeds": 10, "mean": mean, "ci95_half": half,
            "ci95_low": mean - half, "ci95_high": mean + half}


def paired_gains(candidate, reference):
    by_seed = {cell.seed: cell for cell in reference}
    require(tuple(sorted(by_seed)) == SEEDS and len(reference) == len(candidate) == 10 and
            tuple(sorted(cell.seed for cell in candidate)) == SEEDS,
            "A paired comparison requires exactly seeds 101–110 in both policies")
    result = []
    for cell in sorted(candidate, key=lambda c: c.seed):
        baseline = by_seed[cell.seed]
        require(cell.case == baseline.case and cell.request_identity == baseline.request_identity and
                cell.matched_inputs == baseline.matched_inputs and
                cell.service["all"]["offered"] == baseline.service["all"]["offered"],
                f"Paired policies have different realized inputs: {cell.case}/seed{cell.seed}")
        result.append((cell, baseline, completion_pct(cell) - completion_pct(baseline)))
    return result


def aggregate_costs(selected):
    """Average within-seed latency statistics; normalize resource totals jointly."""
    require(bool(selected), "No cost observations")
    completed = sum(count(cell.costs["completed"], "completed requests") for cell in selected)
    require(completed > 0, "No completions for a per-completion cost")
    mean_latency = statistics.mean(finite(cell.service["all"]["success_latency_mean_s"], "mean latency") for cell in selected)
    p95_latency = statistics.mean(finite(cell.service["all"]["success_latency_p95_s"], "95th-percentile latency") for cell in selected)
    return {
        "mean_latency_s": mean_latency,
        "p95_latency_s": p95_latency,
        "dynamic_energy_Wh_per_completion": sum(finite(cell.costs["dynamic_service_energy_wh"], "dynamic energy") for cell in selected) / completed,
        "boundary_data_MiB_per_completion": sum(finite(cell.costs["boundary_data_bytes"], "boundary data") for cell in selected) / completed / 2**20,
        "estimated_control_MiB_per_completion": sum(finite(cell.costs["analytical_control_bytes"], "control data") for cell in selected) / completed / 2**20,
    }


def derive_artifacts(cells):
    table, table_seeds, fig2, fig2_seeds, fig3, fig3_seeds = [], [], [], [], [], []
    used = {}
    for arm in ARMS:
        row = {"policy": LABELS[arm], "arm": arm}
        for case, column in TABLE_CASES:
            selected = cohort(cells, case, arm)
            values = mean_interval([completion_pct(cell) for cell in selected])
            row[column + "_completion_pct"] = values["mean"]
            row[column + "_ci95_half_pp"] = values["ci95_half"]
            for cell in selected:
                used[cell.task_id] = cell
                table_seeds.append({"case": case, "policy": LABELS[arm], "arm": arm, "seed": cell.seed,
                                    "offered": count(cell.service["all"]["offered"], "offered requests"),
                                    "completed": count(cell.service["all"]["completed"], "completed requests"),
                                    "completion_pct": completion_pct(cell),
                                    "source_cohort": cell.cohort, "task_id": cell.task_id})
        row.update(aggregate_costs(cohort(cells, "B90", arm)))
        table.append(row)
    for case, share in FIGURE2_CASES:
        baseline = cohort(cells, case, "local")
        for arm in PLOT_ARMS:
            selected = cohort(cells, case, arm)
            pairs = paired_gains(selected, baseline)
            values = mean_interval([value for _, _, value in pairs])
            fig2.append({"case": case, "P0_request_share_pct": share, "policy": LABELS[arm], "arm": arm,
                         "n_seeds": values["n_seeds"], "mean_gain_pp": values["mean"],
                         "ci95_half_pp": values["ci95_half"], "ci95_low_pp": values["ci95_low"],
                         "ci95_high_pp": values["ci95_high"]})
            for cell, local, gain in pairs:
                used[cell.task_id] = cell
                fig2_seeds.append({"case": case, "arm": arm, "seed": cell.seed,
                                   "completion_pct": completion_pct(cell), "local_only_completion_pct": completion_pct(local),
                                   "gain_pp": gain, "source_cohort": cell.cohort, "task_id": cell.task_id,
                                   "local_only_task_id": local.task_id,
                                   "request_identity_sha256": cell.request_identity,
                                   "matched_input_sha256": cell.matched_inputs})
    for provider in ("0", "1", "2"):
        for arm in PLOT_ARMS:
            selected = cohort(cells, "B90", arm)
            values = mean_interval([completion_pct(cell, provider) for cell in selected])
            fig3.append({"provider": "P" + provider, "policy": LABELS[arm], "arm": arm,
                         "n_seeds": values["n_seeds"], "mean_completion_pct": values["mean"],
                         "ci95_half_pp": values["ci95_half"], "ci95_low_pct": values["ci95_low"],
                         "ci95_high_pct": values["ci95_high"]})
            for cell in selected:
                row = cell.service[provider]
                fig3_seeds.append({"provider": "P" + provider, "arm": arm, "seed": cell.seed,
                                   "offered": count(row["offered"], "offered requests"),
                                   "completed": count(row["completed"], "completed requests"),
                                   "completion_pct": completion_pct(cell, provider), "task_id": cell.task_id})
    peer_energy = {}
    for arm in ("lf", "mpo_route_demand_4q"):
        peer_energy[LABELS[arm]] = sum(finite(cell.resources[provider][name], name)
                                     for cell in cohort(cells, "B90", arm)
                                     for provider in ("1", "2")
                                     for name in ("compute_energy_wh", "tx_energy_wh", "rx_energy_wh"))
    require(peer_energy["Local-first"] > 0, "No Local-first assisting-provider energy denominator")
    text_metrics = {
        "setting": "90% P0 hotspot at 2 requests/min, seeds 101–110",
        "estimated_query_and_admission_MiB_per_completion":
            {row["policy"]: row["estimated_control_MiB_per_completion"] for row in table},
        "control_message_bytes": 128,
        "control_estimate_scope": "Query/reply and admission request/reply messages only; no simulated control-radio energy.",
        "assisting_providers": ["P1", "P2"],
        "assisting_provider_dynamic_energy_Wh_across_seeds": peer_energy,
        "Protected_MPO_assisting_energy_increase_over_Local_first_pct":
            100 * (peer_energy["Protected MPO"] / peer_energy["Local-first"] - 1),
    }
    return {"table_iii.csv": table, "table_iii_seed_data.csv": table_seeds,
            "figure_2.csv": fig2, "figure_2_seed_data.csv": fig2_seeds,
            "figure_3.csv": fig3, "figure_3_seed_data.csv": fig3_seeds}, text_metrics, used


def table_latex(table):
    """Render the paper's precision and point-estimate emphasis from the data."""
    def decorated(value, all_values, digits, higher_is_better):
        best = max(all_values) if higher_is_better else min(all_values)
        worst = min(all_values) if higher_is_better else max(all_values)
        result = f"{value:.{digits}f}"
        if value == best:
            result = r"\mathbf{" + result + "}"
        if value == worst:
            result = r"\underline{" + result + "}"
        return result
    lines = [
        r"% Generated from verified retained tables. Requires the booktabs package.",
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Request completion under five operating conditions and service costs under the 90\% P0 hotspot (ten matched seeds).}",
        r"\label{t:metrics}", r"\begingroup\small", r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc rrrr@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Requests completed (\%): higher is better} & \multicolumn{4}{c}{90\% hotspot only: lower is better} \\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-10}",
        r"Policy & \shortstack{Balanced\\2 req/min} & \shortstack{Balanced\\6 req/min} & \shortstack{Hotspot\\90\% at P0} & \shortstack{Low energy\\at P0} & \shortstack{Low ISL\\bandwidth} & \shortstack{Mean\\latency (s)} & \shortstack{95th pct.\\latency (s)} & \shortstack{Energy\\(Wh/comp.)} & \shortstack{Boundary data\\(MiB/comp.)} \\",
        r"\midrule",
    ]
    for row in table:
        values = [row["policy"]]
        for _, column in TABLE_CASES:
            key = column + "_completion_pct"
            value = decorated(row[key], [r[key] for r in table], 1, True)
            values.append("$" + value + r" \pm " + f"{row[column + '_ci95_half_pp']:.1f}" + "$")
        for key, digits in (("mean_latency_s", 1), ("p95_latency_s", 1),
                            ("dynamic_energy_Wh_per_completion", 2), ("boundary_data_MiB_per_completion", 1)):
            values.append("$" + decorated(row[key], [r[key] for r in table], digits, False) + "$")
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
              r"\begin{minipage}{\textwidth}\footnotesize",
              "Completion is the percentage of offered requests completed in each seed, averaged across ten seeds. "
              r"The value after $\pm$ is the half-width of a pointwise 95\% Student-$t$ confidence interval. "
              "Bold and underlined values mark the most and least favorable point estimates, respectively, without implying statistical significance or overall superiority. "
              "For latency, we calculate the mean and 95th percentile for completed requests in each seed, then average each statistic across seeds. Different policies may complete different requests. "
              "Energy and boundary data per completion are calculated by dividing totals across seeds, including failed work, by total completions (comp.). "
              "Energy covers computation, transmission, and reception, excluding background consumption; boundary data cover cross-provider expert inputs and returns. "
              r"The hotspot uses 2 requests/min. The low-energy setting uses balanced arrivals at 1 request/min, with P0's initial energy above reserve reduced to 20\% of nominal. "
              r"The low-bandwidth setting uses 2 requests/min, with 60\% at P0 and all ISL rates reduced to 10\% of nominal. Other parameters follow Table~\ref{t:simulation}.",
              r"\end{minipage}", r"\endgroup", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def plotting_modules():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise EvidenceError("Plots require Matplotlib. Install paper/requirements.txt, or use --tables-only.") from exc
    return matplotlib, plt


def draw_figures(output, datasets):
    """Match the paper's single-column layout, axes and policy encodings."""
    matplotlib, plt = plotting_modules()
    colors = {"local": "#D79A00", "lf": "#2C6FB7", "eager": "#D94B40", "random": "#4F8F53",
              "mpo_route_demand_4q": "#774B9B", "mpo_no_protection_wait": "#007B80"}
    markers = {"local": "D", "lf": "o", "eager": "s", "random": "v", "mpo_route_demand_4q": "p", "mpo_no_protection_wait": "H"}
    styles = {"local": ":", "lf": "-", "eager": "--", "random": "-.",
              "mpo_route_demand_4q": (0, (4, 1.4)), "mpo_no_protection_wait": "-"}
    hatches = {"local": "", "lf": "///", "eager": "...", "random": "\\\\",
               "mpo_route_demand_4q": "xx", "mpo_no_protection_wait": "---"}
    written = []
    rc = {"font.family": "STIXGeneral", "font.size": 8.2, "axes.labelsize": 9,
          "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
          "pdf.fonttype": 42, "hatch.linewidth": .45, "text.usetex": False}

    def canvas(left, right, bottom):
        fig, ax = plt.subplots(figsize=(3.5, 3.15))
        fig.subplots_adjust(left=left, right=right, bottom=bottom, top=.76)
        ax.tick_params(length=2.6, width=.55)
        ax.grid(axis="y", color="#B8B8B8", linewidth=.45, alpha=.35)
        ax.set_axisbelow(True)
        return fig, ax

    def save(fig, name, handles):
        # Matplotlib fills legend columns first. Read each row left to right.
        order = PLOT_ARMS[::2] + PLOT_ARMS[1::2]
        fig.legend([handles[a] for a in order], [LABELS[a] for a in order],
                   loc="upper center", bbox_to_anchor=(.54, .998), ncol=2, frameon=False,
                   fontsize=7.9, columnspacing=1.0, handlelength=2.3, labelspacing=.4,
                   borderaxespad=.5)
        for extension in ("pdf", "png"):
            path = output / f"{name}.{extension}"
            require(not path.is_symlink(), f"Refusing an output symlink: {path.name}")
            metadata = ({"Creator": "Orbital MoE paper reproduction", "CreationDate": None, "ModDate": None}
                        if extension == "pdf" else {"Software": "Orbital MoE paper reproduction"})
            fig.savefig(path, dpi=300, metadata=metadata)
            written.append(path)
        plt.close(fig)

    # Ignore local style overrides, including GUI, TeX and savefig defaults.
    with plt.rc_context():
        plt.rcdefaults()
        matplotlib.rcParams.update(rc)
        fig, ax = canvas(.18, .97, .18)
        ax.axhline(0, color=colors["local"], linestyle=":", linewidth=.8, alpha=.65)
        handles = {}
        for arm in PLOT_ARMS:
            rr = sorted((r for r in datasets["figure_2.csv"] if r["arm"] == arm), key=lambda r: r["P0_request_share_pct"])
            x, y = [r["P0_request_share_pct"] for r in rr], [r["mean_gain_pp"] for r in rr]
            ax.errorbar(x, y, yerr=[r["ci95_half_pp"] for r in rr], fmt="none", ecolor=colors[arm],
                        alpha=.55, capsize=2, elinewidth=.7, capthick=.6)
            handles[arm], = ax.plot(x, y, color=colors[arm], marker=markers[arm], linestyle=styles[arm],
                                    markersize=4.5, linewidth=1.4, markeredgewidth=.75, zorder=3,
                                    markerfacecolor="white" if arm in ("local", "eager") else colors[arm])
        ax.set_xlim(30, 93)
        ax.set_ylim(-10, 60)
        ax.set_yticks(range(-10, 61, 10))
        ax.set_xticks([share for _, share in FIGURE2_CASES], ["33.3", "45", "60", "75", "90"])
        ax.set_xlabel("Requests originating at P0 (%)")
        ax.set_ylabel("Completion gain over Local-only\n(percentage points)")
        save(fig, "figure_2", handles)

        fig, ax = canvas(.15, .98, .17)
        width = .115
        handles = {}
        for i, arm in enumerate(PLOT_ARMS):
            rr = [next(r for r in datasets["figure_3.csv"] if r["arm"] == arm and r["provider"] == f"P{p}") for p in range(3)]
            handles[arm] = ax.bar([p + (i - 2.5) * width for p in range(3)], [r["mean_completion_pct"] for r in rr],
                                  width=width * .89, zorder=3, yerr=[r["ci95_half_pp"] for r in rr], color=colors[arm],
                                  edgecolor="#222222", linewidth=.35, hatch=hatches[arm],
                                  error_kw={"elinewidth": .55, "capsize": 1.3, "capthick": .55})
        ax.set_xticks([0, 1, 2], ["P0\n90% of arrivals", "P1\n5% of arrivals", "P2\n5% of arrivals"])
        ax.set_ylabel("Completion of own requests (%)")
        ax.set_xlim(-.52, 2.52)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        save(fig, "figure_3", handles)
    return written, matplotlib.__version__


def output_directory(path):
    output = Path(path).expanduser().resolve()
    require(output != REPOSITORY and REPOSITORY not in output.parents,
            "Choose an output directory outside the repository")
    require(not output.exists() or output.is_dir(), "Output destination is not a directory")
    return output


def write_json(path, value):
    require(not path.is_symlink(), f"Refusing an output symlink: {path.name}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")


def write_csv(path, rows):
    require(bool(rows), f"No data for {path.name}")
    require(not path.is_symlink(), f"Refusing an output symlink: {path.name}")
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reproduce(output, *, data_only=False):
    output = output_directory(output)
    if not data_only:
        plotting_modules()
    catalog, tables = load_verified_tables()
    cells = cells_from_tables(catalog, tables)
    datasets, text_metrics, used = derive_artifacts(cells)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in datasets.items():
        path = output / name
        write_csv(path, data)
        written.append(path)
    tex = output / "table_iii.tex"
    require(not tex.is_symlink(), "Refusing an output symlink: table_iii.tex")
    tex.write_text(table_latex(datasets["table_iii.csv"]), encoding="utf8")
    written.append(tex)
    metrics_path = output / "supported_text_metrics.json"
    write_json(metrics_path, text_metrics)
    written.append(metrics_path)
    plot_version = None
    if not data_only:
        plots, plot_version = draw_figures(output, datasets)
        written.extend(plots)
    inputs = [REFERENCE_ROOT / "CATALOG.json"]
    inputs += [REFERENCE_ROOT / f"{cohort}_{table}" for cohort in ("reference", "federation") for table in TABLES]
    provenance = {
        "schema": "orbital_moe_paper_artifacts_v1",
        "artifacts": "Table III and Figures 2–3",
        "seeds": list(SEEDS), "unique_scientific_cells": len(used),
        "cell_counts_by_source_cohort": dict(Counter(cell.cohort for cell in used.values())),
        "input_evidence": "Retained per-cell scientific tables with validated catalog and input bindings",
        "simulations_executed": False, "raw_records_recomputed": False,
        "statistics": "Equal-seed means; pointwise Student-t 95% intervals with df=9; Figure 2 uses within-seed paired gains",
        "latency": "Equal-seed averages of each seed's completed-request mean and 95th percentile",
        "resource_costs": "Totals including failed work divided by total completions across seeds",
        "additional_study_metrics": "Low-load and bandwidth-sweep study outputs are separate; see study/README.md",
        "reference_catalog_sha256": catalog["catalog_sha256"],
        "input_files": {str(path.relative_to(REPOSITORY)): {"sha256": file_sha256(path), "bytes": path.stat().st_size} for path in inputs},
        "source_cohorts": {name: {key: catalog["cohorts"][name][key] for key in
                                   ("recorded_source_sha256", "recorded_plan_sha256", "expected_tasks", "verified_tasks")}
                           for name in ("reference", "federation")},
        "reproducer_sha256": file_sha256(Path(__file__)),
        "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                    "matplotlib": plot_version},
        "outputs": {path.name: {"sha256": file_sha256(path), "bytes": path.stat().st_size} for path in written},
    }
    write_json(output / "PROVENANCE.json", provenance)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Artifact directory outside the repository")
    parser.add_argument("--tables-only", "--data-only", dest="data_only", action="store_true",
                        help="Write CSV, LaTeX and provenance without requiring Matplotlib")
    args = parser.parse_args(argv)
    try:
        provenance = reproduce(args.output, data_only=args.data_only)
    except (EvidenceError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Paper reproduction failed: {exc}\n")
    print(json.dumps({"output": str(args.output.resolve()), "artifacts": len(provenance["outputs"]),
                      "scientific_cells": provenance["unique_scientific_cells"],
                      "simulations_executed": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
