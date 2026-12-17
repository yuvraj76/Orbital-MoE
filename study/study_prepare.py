"""Regenerate fixed workloads and verify them before executing any policy."""
from copy import deepcopy
from pathlib import Path
import tempfile

import study_common as common


def realized_config(task):
    raw = common.read(common.DESIGN / task["config_file"])
    cfg = deepcopy(raw)
    cfg["experiment"]["policies"] = [task["base_policy"]]
    if task["quota_fraction"] is not None:
        cfg["revision"]["quota"]["foreign_compute_fraction"] = task["quota_fraction"]
    cfg["revision"]["information"]["cache_refresh_s"] = 0.0
    cfg["revision"]["information"]["control_round_trip_s"] = task["stage_overhead_s"]
    return raw, cfg


def without_policy(cfg):
    raw = deepcopy(cfg)
    raw["experiment"].pop("policies", None)
    return raw


def prepare(task, output, *, limit=None, mode="compact"):
    from mpo_diag.experiment import prepare_condition
    common.require(mode in ("full", "compact"), "Unsupported evidence mode")
    original, raw = realized_config(task)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(task, max_requests=limit, evidence_mode=mode, config_file="config.json")
    with tempfile.TemporaryDirectory(prefix="input_", dir=output.parent) as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        (tmp / "data/mixtral_traces.jsonl").symlink_to(common.FROZEN / "data/mixtral_traces.jsonl")
        common.write(tmp / "config.json", raw)
        cfg, env, templates, arrivals, metadata, native_binding = prepare_condition(tmp, spec, output)
    common.require(cfg.raw == raw and common.read(output / "config.json") == raw,
                   "Realized configuration differs")
    observed = native_binding["matched_inputs"]
    expected = task["expected_input_binding"]["matched_inputs"]
    treatment_sha = common.digest(without_policy(raw))
    original_sha = common.digest(without_policy(original))
    common.require(observed["physical_config_sha256"] == treatment_sha and
                   expected["physical_config_sha256"] == original_sha,
                   "Configuration treatment/provenance differs")
    observed["physical_config_sha256"] = original_sha
    varying = {"arrival_stream_digest", "max_requests", "request_count"} if limit is not None else set()
    common.require(set(observed) == set(expected) and
                   all(observed[k] == expected[k] for k in set(observed) - varying),
                   "Regenerated workload/resource fingerprint differs: " + task["input_id"])
    reference_arrivals = common.rows(common.DESIGN / "reference_inputs" /
                                     task["input_id"] / "arrivals.csv.gz")
    actual_arrivals = common.rows(output / "arrivals.csv.gz")
    common.require(actual_arrivals == (reference_arrivals if limit is None else reference_arrivals[:limit]),
                   "Regenerated arrival identities differ")
    binding = {"matched_inputs": observed, "matched_input_sha256": common.digest(observed)}
    if limit is None:
        common.require(binding == task["expected_input_binding"], "Production input binding differs")
    metadata.update(
        release_version="1.24.0", extension_campaign=common.CAMPAIGN,
        parent_source_sha256=common.PARENT_SHA, scientific_variant=task["arm"], paper_policy_label=task["policy_label"],
        phase=task["phase"], purpose=task["purpose"], fixed_input_id=task["input_id"],
        evidence_architecture=("incremental_gzip_semantic_hash_bounded_live_state" if mode == "full" else
                               "compact_sufficient_statistics_count_only_high_volume_streams"),
        realized_config_without_policy_sha256=treatment_sha,
        reference_config_without_policy_sha256=original_sha,
        matching_note="Trace, resources and arrivals must match exactly. The reference configuration identity excludes the declared quota and stage-delay treatments.",
        shared_fifo_semantics="physical_energy_wait_then_optional_donor_veto_with_cancelled_head_wakeup",
        token_timing_scope="actual_final_layer_decode_group_joins_with_failed_prefix_coverage",
        stage_delay_scope="fixed_before_stage_evaluation_including_local_stages",
    )
    common.write(output / "metadata.json", metadata)
    return cfg, env, templates, arrivals, metadata, binding


def verify_request_identities(path, cfg, env, templates, arrivals, task, *, limit=None):
    """Reconstruct immutable request fields without using output summary counts."""
    records = common.rows(path)
    by_id = {int(r["request_id"]): r for r in records}
    common.require(len(records) == len(by_id) == len(arrivals) and
                   set(by_id) == set(range(len(arrivals))), "Missing or duplicate request records")
    for rid, arrival in enumerate(arrivals):
        template = templates[arrival.template_index]
        expected = {
            "request_id": rid, "arrival_s": arrival.arrival_s,
            "deadline_s": arrival.arrival_s + cfg.deadline_s,
            "source_node": arrival.source_node, "home_provider": env.node(arrival.source_node).provider,
            "template_id": template.template_id, "trace_id": template.trace_id,
            "stages_total": len(template.stages),
            "kv_bytes": (template.prompt_tokens + template.decode_tokens) *
                        int(cfg.raw["memory"]["kv_bytes_per_context_token"]),
        }
        common.require(all(by_id[rid][k] == str(v) for k, v in expected.items()),
                       "Immutable request field differs from generated input")
    identity = common.identity_digest(records)
    if limit is None:
        common.require(identity == task["expected_request_identity_sha256"],
                       "Request identity differs from the fixed study input")
    return identity
