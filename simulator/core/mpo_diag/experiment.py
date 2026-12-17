"""Construct matched physical resources and complete request streams."""
from __future__ import annotations

import copy
from pathlib import Path

from .integrity import EXPECTED_TRACE, digest, read_json, sha_file, write_json

INPUT_KEYS = ("trace_sha256", "physical_resource_hash", "compute_resource_hash",
              "link_resource_hash", "battery_resource_hash", "provider_membership_hash",
              "placement_hash", "controller_hash", "arrival_stream_digest", "request_count")

def prepare_condition(package, task, output):
    """Build the same physical condition in each arm; policy name is explicit."""
    from fedmoe.common import RELEASE_ID, gzip_csv_stream_sha256, write_gzip_csv
    from fedmoe.config import StudyConfig, validate_config
    from fedmoe.environment import (apply_arrival_source_scenario, build_environment,
                                   filter_arrival_stream, generate_max_arrival_stream,
                                   static_memory_rows)
    from fedmoe.trace import load_trace_file, validate_trace_compatibility

    package, output = Path(package), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    raw = read_json(package / task["config_file"])
    raw["experiment"]["policies"] = [task["base_policy"]]
    cfg = StudyConfig(raw)
    validate_config(cfg)
    trace = package / "data/mixtral_traces.jsonl"
    if sha_file(trace) != EXPECTED_TRACE:
        raise RuntimeError("Input trace changed")
    templates, profile = load_trace_file(trace, strict_full_layer=True)
    compatibility = validate_trace_compatibility(cfg, templates, profile)
    stored_profile = dict(profile)
    stored_profile["trace_file"] = Path(profile["trace_file"]).name
    env = build_environment(cfg, task["seed"])
    max_stream = generate_max_arrival_stream(cfg, task["seed"], len(templates), len(env.nodes))
    arrivals = filter_arrival_stream(max_stream, task["rate_rpm"], float(raw["experiment"]["max_rate_rpm"]))
    arrivals = apply_arrival_source_scenario(cfg, task["seed"], env, arrivals)
    limit = task.get("max_requests")
    if limit is not None:
        if not isinstance(limit, int) or limit < 0 or limit > len(arrivals):
            raise RuntimeError("Invalid diagnostic request prefix")
        arrivals = arrivals[:limit]
    write_gzip_csv(output / "arrivals.csv.gz", [row.__dict__ for row in arrivals])
    counts = {str(p): 0 for p in range(cfg.provider_count)}
    for arrival in arrivals:
        counts[str(env.node(arrival.source_node).provider)] += 1
    metadata = {
        "release_id": RELEASE_ID, "profile": cfg.profile, "config_digest": cfg.digest,
        "common_random_namespace": cfg.common_random_namespace, "seed": task["seed"],
        "rate_rpm": task["rate_rpm"], "trace_file": trace.name,
        "trace_location_kind": "external_by_sha256", "trace_sha256": EXPECTED_TRACE,
        "trace_profile": stored_profile, "trace_compatibility": compatibility,
        "resource_hash": env.resource_hash, "physical_resource_hash": env.physical_resource_hash,
        "compute_resource_hash": env.compute_resource_hash, "link_resource_hash": env.link_resource_hash,
        "battery_resource_hash": env.battery_resource_hash,
        "provider_membership_hash": env.provider_membership_hash,
        "placement_hash": env.placement_hash, "controller_hash": env.controller_hash,
        "arrival_stream_digest": gzip_csv_stream_sha256(output / "arrivals.csv.gz"),
        "request_count": len(arrivals), "max_requests": limit,
        "arrival_horizon_s": cfg.arrival_horizon_s, "final_horizon_s": cfg.safety_horizon_s,
        "node_count": len(env.nodes), "provider_count": cfg.provider_count,
        "provider_by_node": [n.provider for n in env.nodes], "controller_assignment": env.controllers,
        "bandwidth_classification": "geometric_intra_plane_vs_inter_plane",
        "battery_admission_rule": "compositional_latest_active_finish_reserve_guard",
        "active_minimum_evidence_rule": "durable_active_interval_boundary_exact_energy_hysteretic_time_1e-9_wh",
        "battery_admission_guard_wh": float(raw["battery"]["operation_admission_guard_wh"]),
        "battery_runtime_energy_tolerance_wh": float(raw["battery"]["runtime_energy_tolerance_wh"]),
        "battery_crossing_time_tolerance_s": float(raw["battery"]["crossing_time_tolerance_s"]),
        "first_below_reserve_definition": "linear_interpolated_exact_reserve_crossing",
        "deadline_start_rule": "service_and_propagation_must_finish_by_request_deadline",
        "evidence_mode": task["evidence_mode"],
        "evidence_architecture": "compact_sufficient_statistics_count_only_high_volume_streams",
        "policy_process_isolation": True, "policies": [task["base_policy"]],
        "scenario": raw.get("scenario", {}), "arrival_provider_counts": counts,
        "diagnostic_arm": task["arm"],
        "diagnostic_semantics": "base_policy_is_engine_accounting_label_use_diagnostic_arm_for_scientific_comparison",
    }
    for name, data in (("metadata.json", metadata), ("config.json", cfg.raw),
                       ("trace_audit.json", stored_profile),
                       ("static_memory.json", static_memory_rows(cfg, env)),
                       ("resource_tables.json", {"nodes": [n.__dict__ for n in env.nodes],
                                                 "links": [link.__dict__ for link in env.links],
                                                 "placement": env.placement, "controllers": env.controllers})):
        write_json(output / name, data)
    physical_raw = copy.deepcopy(raw)
    physical_raw["experiment"].pop("policies")
    matched = {key: metadata[key] for key in INPUT_KEYS}
    matched.update({"seed": task["seed"], "rate_rpm": task["rate_rpm"], "max_requests": limit,
                    "physical_config_sha256": digest(physical_raw)})
    binding = {"matched_input_sha256": digest(matched), "matched_inputs": matched}
    return cfg, env, templates, arrivals, metadata, binding
