from __future__ import annotations

import json
import math
import pathlib
from collections import Counter, defaultdict, deque
from typing import Any

from .common import LEGACY_POLICIES, SUPPORTED_POLICIES, RELEASE_ID, atomic_write_json, canonical_row_stream_sha256, gzip_csv_stream_sha256, read_gzip_csv_rows, require, sha256_file, sha256_json
from .config import load_config
from .engine import COMMON_BASE_FLOPS_PER_TOKEN, EXPERT_FLOPS_PER_TOKEN, MODEL_DIM, VOCAB_SIZE, EPS as RUNTIME_EPS
from .environment import Network, apply_arrival_source_scenario, build_environment, filter_arrival_stream, generate_max_arrival_stream, static_memory_rows
from .trace import load_trace_file, validate_trace_compatibility
from .quota import DEFAULT_INFORMATION

TOL = 1e-7
ENERGY_TOL = 2e-6
BATTERY_TIMESTAMP_TOL_S = 2e-6
BATTERY_TIME_EPS_S = 1e-10
ACTIVE_MINIMUM_TIE_TOL_WH = 1e-9
DEADLINE_START_EPS_S = RUNTIME_EPS


def deadline_start_infeasible(now_s: float, duration_s: float, post_service_delay_s: float, deadline_s: float) -> bool:
    """Runtime/spec semantic predicate; intentionally independent of reconstruction TOL."""
    return now_s + duration_s + post_service_delay_s > deadline_s + DEADLINE_START_EPS_S


def F(value: Any, name: str = "value") -> float:
    try:
        result = float(value)
    except Exception as exc:
        raise RuntimeError(f"Invalid {name}: {value!r}") from exc
    require(math.isfinite(result), f"Nonfinite {name}")
    return result


def I(value: Any, name: str = "value") -> int:
    try:
        return int(value)
    except Exception as exc:
        raise RuntimeError(f"Invalid integer {name}: {value!r}") from exc


def P(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split("-") if item != "")


def _same_float(left: Any, right: Any, message: str, tolerance: float = TOL) -> None:
    require(abs(F(left) - F(right)) <= tolerance, message)


def _record_active_minimum_candidate(
    minimum_wh: float,
    minimum_time_s: float | None,
    timestamp_energy_wh: float,
    candidate_wh: float,
    candidate_time_s: float,
) -> tuple[float, float, float]:
    """Independent deterministic active-minimum evidence update.

    The exact minimum energy always advances.  The timestamp remains the
    earliest durable boundary within the tie band, unless cumulative energy
    improvement moves the exact minimum more than that band below the timestamp
    anchor.
    """
    if candidate_wh < minimum_wh:
        minimum_wh = candidate_wh
    if math.isinf(timestamp_energy_wh):
        minimum_time_s = candidate_time_s
        timestamp_energy_wh = minimum_wh
    elif timestamp_energy_wh - minimum_wh > ACTIVE_MINIMUM_TIE_TOL_WH:
        minimum_time_s = candidate_time_s
        timestamp_energy_wh = minimum_wh
    require(minimum_time_s is not None, "Active minimum timestamp missing")
    return minimum_wh, minimum_time_s, timestamp_energy_wh


def _linear_reserve_crossing(start_s: float, finish_s: float, start_energy_wh: float, finish_energy_wh: float, reserve_wh: float, net_power_w: float) -> float | None:
    """Return the exact first crossing of the reserve in a constant-power interval."""
    if start_energy_wh < reserve_wh:
        return start_s
    if finish_energy_wh < reserve_wh and net_power_w < -1e-12:
        crossing = start_s + (start_energy_wh - reserve_wh) * 3600.0 / (-net_power_w)
        return min(finish_s, max(start_s, crossing))
    return None


def _json_normalize(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


def common_flops(stage) -> float:
    work = COMMON_BASE_FLOPS_PER_TOKEN * stage.token_count
    if stage.phase == "decode":
        work += 4 * MODEL_DIM * max(1, stage.context_start_tokens) * stage.token_count
        if stage.layer_id == 31:
            work += 2 * MODEL_DIM * VOCAB_SIZE * stage.token_count
    return work


def _validate_requests(cfg, env, templates, arrivals, requests, transactions, jobs) -> dict[str, Any]:
    require(len(requests) == len(arrivals), "Request/arrival count mismatch")
    request_map = {I(row["request_id"]): row for row in requests}
    require(set(request_map) == set(range(len(arrivals))), "Request IDs must be contiguous from zero")
    tx_by_request: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in transactions:
        tx_by_request[I(row["request_id"])].append(row)
    jobs_by_request: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in jobs:
        jobs_by_request[I(row["request_id"])].append(row)

    valid_failures = {
        "request_deadline",
        "operation_cannot_finish_before_deadline",
        "kv_memory_infeasible",
        "exact_expert_unavailable_in_allowed_scope",
        "late_completion",
        "no_admissible_expert_pair",
        "control_delay_exceeds_deadline",
        "foreign_energy_guard_at_execution",
        "local_backlog_guard_at_execution",
    }
    for request_id, arrival in enumerate(arrivals):
        row = request_map[request_id]
        template = templates[arrival.template_index]
        expected_deadline = arrival.arrival_s + cfg.deadline_s
        _same_float(row["arrival_s"], arrival.arrival_s, f"Request arrival mismatch {request_id}")
        _same_float(row["deadline_s"], expected_deadline, f"Request deadline mismatch {request_id}")
        require(I(row["source_node"]) == arrival.source_node, f"Request source mismatch {request_id}")
        require(I(row["home_provider"]) == env.node(arrival.source_node).provider, f"Request home provider mismatch {request_id}")
        require(I(row["template_id"]) == arrival.template_index, f"Request template mismatch {request_id}")
        require(row["trace_id"] == template.trace_id, f"Request trace ID mismatch {request_id}")
        expected_kv = (template.prompt_tokens + template.decode_tokens) * int(cfg.raw["memory"]["kv_bytes_per_context_token"])
        require(I(row["kv_bytes"]) == expected_kv, f"Request KV size mismatch {request_id}")
        require(I(row["kv_released"]) == 1, f"Request KV was not released {request_id}")
        require(row["status"] in ("completed", "failed"), f"Invalid request status {request_id}")
        completion = F(row["completion_s"], f"request {request_id} completion")
        latency = F(row["latency_s"], f"request {request_id} latency")
        _same_float(latency, completion - arrival.arrival_s, f"Request latency mismatch {request_id}")
        require(arrival.arrival_s - TOL <= completion <= expected_deadline + TOL, f"Request completion outside arrival/deadline {request_id}")

        completed_transactions = sorted(tx_by_request.get(request_id, []), key=lambda item: I(item["stage_index"]))
        observed_stages = [I(item["stage_index"]) for item in completed_transactions]
        require(observed_stages == list(range(len(observed_stages))), f"Noncontiguous completed stages {request_id}")
        require(I(row["stages_completed"]) == len(completed_transactions), f"Completed-stage count mismatch {request_id}")
        require(I(row["stages_total"]) == len(template.stages), f"Total-stage count mismatch {request_id}")
        if row["status"] == "completed":
            require(row["failure_reason"] == "", f"Completed request has failure reason {request_id}")
            require(len(completed_transactions) == len(template.stages), f"Completed request missing stages {request_id}")
            expected_completion = F(completed_transactions[-1]["join_s"]) if completed_transactions else arrival.arrival_s
            _same_float(completion, expected_completion, f"Completed request time is not final join {request_id}")
        else:
            reason = row["failure_reason"]
            require(reason in valid_failures, f"Unknown failure reason {request_id}: {reason}")
            if reason == "request_deadline":
                _same_float(completion, expected_deadline, f"Deadline failure time mismatch {request_id}")
            elif reason == "kv_memory_infeasible":
                _same_float(completion, arrival.arrival_s, f"KV failure time mismatch {request_id}")
                require(not jobs_by_request.get(request_id), f"KV-infeasible request created jobs {request_id}")
            elif reason == "operation_cannot_finish_before_deadline":
                candidates = [
                    job for job in jobs_by_request.get(request_id, [])
                    if job["status"] == "cancelled"
                    and job["cancel_s"] != ""
                    and abs(F(job["cancel_s"]) - completion) <= TOL
                    and deadline_start_infeasible(completion, F(job["duration_s"]), F(job.get("post_service_delay_s", 0)), expected_deadline)
                ]
                require(candidates, f"Deadline-start rejection lacks an infeasible head job {request_id}")
    return {"requests_checked": len(requests)}


def _validate_queue_events(queue_events, jobs) -> dict[str, Any]:
    require([I(row["event_sequence"]) for row in queue_events] == list(range(len(queue_events))), "Queue event sequence is not contiguous")
    job_map = {row["job_id"]: row for row in jobs}
    require(len(job_map) == len(jobs), "Duplicate job IDs")
    states: dict[tuple[str, int], deque[str]] = defaultdict(deque)
    enqueue_seen: set[str] = set()
    terminal_seen: set[str] = set()
    maxima = {"compute": 0, "link": 0}
    for event in queue_events:
        key = (event["server_type"], I(event["server_id"]))
        require(key[0] in maxima, f"Invalid queue server type {key}")
        job_id = event["job_id"]
        require(job_id in job_map, f"Queue event references unknown job {job_id}")
        job = job_map[job_id]
        require(job["server_type"] == key[0] and I(job["server_id"]) == key[1], f"Queue event server mismatch {job_id}")
        _same_float(event["time_s"], job["enqueue_s"] if event["event"] == "enqueue" else (job["start_s"] if event["event"] == "start" else job["cancel_s"]), f"Queue event time mismatch {job_id}")
        queue = states[key]
        if event["event"] == "enqueue":
            require(job_id not in enqueue_seen, f"Duplicate queue enqueue {job_id}")
            enqueue_seen.add(job_id)
            queue.append(job_id)
        elif event["event"] in ("start", "cancel_dead_request"):
            require(queue and queue[0] == job_id, f"Strict FIFO head mismatch {key}: expected {queue[0] if queue else None}, got {job_id}")
            queue.popleft()
            require(job_id not in terminal_seen, f"Duplicate queue terminal event {job_id}")
            terminal_seen.add(job_id)
            if event["event"] == "start":
                require(job["status"] == "completed", f"Started job not completed {job_id}")
            else:
                require(job["status"] == "cancelled", f"Cancelled queue event for non-cancelled job {job_id}")
        elif event["event"] == "cancel_request":
            require(job_id in queue, f"Cancellation references a job not present in queue {job_id}")
            queue.remove(job_id)
            require(job_id not in terminal_seen, f"Duplicate queue terminal event {job_id}")
            terminal_seen.add(job_id)
            require(job["status"] == "cancelled", f"Cancelled queue event for non-cancelled job {job_id}")
        else:
            raise RuntimeError(f"Unknown queue event {event['event']}")
        require(I(event["queue_depth_after"]) == len(queue), f"Queue depth mismatch after {event['event']} {job_id}")
        maxima[key[0]] = max(maxima[key[0]], len(queue))
    require(enqueue_seen == set(job_map), "Every job must have exactly one queue enqueue event")
    require(terminal_seen == set(job_map), "Every job must leave its FIFO queue exactly once")
    require(all(not queue for queue in states.values()), "Nonempty terminal FIFO queue in event replay")
    return {"event_count": len(queue_events), "max_compute_queue": maxima["compute"], "max_link_queue": maxima["link"]}


def _validate_jobs_and_activities(cfg, env, requests, jobs, activities) -> dict[str, Any]:
    request_map = {I(row["request_id"]): row for row in requests}
    require(len({I(row["fifo_sequence"]) for row in jobs}) == len(jobs), "Duplicate FIFO sequence")
    require(sorted(I(row["fifo_sequence"]) for row in jobs) == list(range(len(jobs))), "FIFO sequence must be contiguous")
    job_map = {row["job_id"]: row for row in jobs}
    activity_map = {row["job_id"]: row for row in activities}
    require(len(activity_map) == len(activities), "Duplicate activity job IDs")
    require(set(activity_map) <= set(job_map), "Activity references unknown job")
    require(set(activity_map) == {job_id for job_id, row in job_map.items() if row["status"] == "completed"}, "Completed job/activity relation is not one-to-one")
    network = Network(env.links, len(env.nodes))
    by_server: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for job in jobs:
        request_id = I(job["request_id"])
        require(request_id in request_map, f"Job references unknown request {request_id}")
        require(job["status"] in ("completed", "cancelled"), f"Nonterminal job {job['job_id']}")
        if job["status"] == "completed":
            require(job["job_id"] in activity_map, f"Completed job lacks activity {job['job_id']}")
            require(job["start_s"] != "" and job["finish_s"] != "" and job["cancel_s"] == "", f"Invalid completed timestamps {job['job_id']}")
            start, finish = F(job["start_s"]), F(job["finish_s"])
            duration, tail = F(job["duration_s"]), F(job.get("post_service_delay_s", 0))
            _same_float(finish - start, duration, f"Job duration mismatch {job['job_id']}")
            require(start + TOL >= F(job["enqueue_s"]), f"Job starts before enqueue {job['job_id']}")
            require(finish + tail <= F(request_map[request_id]["deadline_s"]) + TOL, f"Completed operation or propagation exceeds deadline {job['job_id']}")
            activity = activity_map[job["job_id"]]
            for key in ("request_id", "stage_index", "branch_id", "kind", "server_type", "server_id", "fifo_sequence"):
                require(str(activity[key]) == str(job[key]), f"Activity/job lineage mismatch {job['job_id']}:{key}")
            for key in ("enqueue_s", "start_s", "finish_s", "duration_s", "post_service_delay_s"):
                _same_float(activity[key], job[key], f"Activity/job time mismatch {job['job_id']}:{key}")
            if job["server_type"] == "link":
                link = network.by_id[I(job["server_id"])]
                _same_float(tail, link.propagation_s, f"Link propagation tail mismatch {job['job_id']}")
            else:
                _same_float(tail, 0.0, f"Compute job has propagation tail {job['job_id']}")
            by_server[(job["server_type"], I(job["server_id"]))].append(job)
        else:
            require(job["job_id"] not in activity_map, f"Cancelled job has activity {job['job_id']}")
            require(job["cancel_s"] != "" and job["start_s"] == "" and job["finish_s"] == "", f"Invalid cancelled timestamps {job['job_id']}")
    for key, rows in by_server.items():
        rows.sort(key=lambda row: F(row["start_s"]))
        for first, second in zip(rows, rows[1:]):
            require(F(second["start_s"]) >= F(first["finish_s"]) - TOL, f"Resource overlap {key}")
    return {"jobs_checked": len(jobs), "activities_checked": len(activities), "servers_checked": len(by_server)}


def _replay_battery(cfg, env, activities, battery_rows, final_s) -> dict[str, Any]:
    battery = cfg.raw["battery"]
    background = float(battery["background_power_w"])
    tx_power = float(battery["tx_power_w"])
    rx_power = float(battery["rx_power_w"])
    reserve_fraction = float(battery["reserve_fraction"])
    runtime_tolerance = float(battery["runtime_energy_tolerance_wh"])
    crossing_time_tolerance = float(battery["crossing_time_tolerance_s"])
    orbit = float(battery["orbit_period_s"])
    eclipse = float(battery["eclipse_fraction"])
    intervals: dict[int, list[tuple[float, float, float, str]]] = defaultdict(list)
    for row in activities:
        start, finish = F(row["start_s"]), F(row["finish_s"])
        if row["server_type"] == "compute":
            node = I(row["compute_node"])
            intervals[node].append((start, finish, env.node(node).compute_power_w, "compute"))
        else:
            intervals[I(row["sender"])].append((start, finish, tx_power, "tx"))
            intervals[I(row["receiver"])].append((start, finish, rx_power, "rx"))
    observed = {I(row["node"]): row for row in battery_rows}
    require(set(observed) == set(range(len(env.nodes))), "Battery node set mismatch")
    minimum_margin = math.inf
    minimum_active_margin = math.inf
    nodes_below_reserve = 0
    for node in env.nodes:
        rows = intervals[node.node]
        bounds = {0.0, final_s}
        for start, finish, _, _ in rows:
            bounds.add(start)
            bounds.add(finish)
        time = 0.0
        while time < final_s - BATTERY_TIME_EPS_S:
            local = (time + node.sunlight_phase_s) % orbit
            sunlight_end = orbit * (1 - eclipse)
            delta = sunlight_end - local if local < sunlight_end else orbit - local
            if delta <= 1e-12:
                delta = orbit * eclipse if local < sunlight_end else sunlight_end
            time = min(final_s, time + delta)
            bounds.add(time)
        times = sorted(bounds)
        energy = node.battery_capacity_wh * node.initial_soc
        minimum = energy
        minimum_time = 0.0
        active_minimum = math.inf
        active_minimum_time: float | None = None
        active_timestamp_energy = math.inf
        first_below: float | None = None
        solar_energy = 0.0
        background_energy = 0.0
        for start, finish in zip(times, times[1:]):
            midpoint = (start + finish) / 2
            solar = node.solar_power_w if (midpoint + node.sunlight_phase_s) % orbit < orbit * (1 - eclipse) else 0.0
            active_power = sum(value for left, right, value, _ in rows if left <= midpoint < right)
            dt = finish - start
            start_energy = energy
            if active_power > 1e-12:
                active_minimum, active_minimum_time, active_timestamp_energy = _record_active_minimum_candidate(
                    active_minimum,
                    active_minimum_time,
                    active_timestamp_energy,
                    start_energy,
                    start,
                )
            net_power = solar - background - active_power
            energy = min(node.battery_capacity_wh, start_energy + net_power * dt / 3600)
            reserve_wh = node.battery_capacity_wh * reserve_fraction
            if first_below is None:
                first_below = _linear_reserve_crossing(start, finish, start_energy, energy, reserve_wh, net_power)
            solar_energy += solar * dt / 3600
            background_energy += background * dt / 3600
            if energy < minimum:
                minimum, minimum_time = energy, finish
            if active_power > 1e-12:
                active_minimum, active_minimum_time, active_timestamp_energy = _record_active_minimum_candidate(
                    active_minimum,
                    active_minimum_time,
                    active_timestamp_energy,
                    energy,
                    finish,
                )
            require(energy >= -runtime_tolerance, f"Independent physical battery depletion node {node.node}")
            if active_power > 1e-12:
                require(energy >= reserve_wh - runtime_tolerance, f"Independent active-operation reserve violation node {node.node}")
        reserve_wh = node.battery_capacity_wh * reserve_fraction
        row = observed[node.node]
        require(I(row["provider"]) == node.provider, f"Battery provider mismatch node {node.node}")
        _same_float(row["final_energy_wh"], energy, f"Final battery mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["minimum_energy_wh"], minimum, f"Minimum battery mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["minimum_energy_time_s"], minimum_time, f"Minimum battery time mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["reserve_wh"], reserve_wh, f"Reserve mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["minimum_reserve_margin_wh"], minimum - reserve_wh, f"Reserve margin mismatch node {node.node}", ENERGY_TOL)
        expected_first = "" if first_below is None else first_below
        require((row["first_below_reserve_time_s"] == "" and expected_first == "") or abs(F(row["first_below_reserve_time_s"]) - F(expected_first)) <= crossing_time_tolerance,
                f"First below-reserve time mismatch node {node.node}")
        if math.isinf(active_minimum):
            require(row["minimum_active_energy_wh"] == "" and row["minimum_active_energy_time_s"] == "" and row["minimum_active_reserve_margin_wh"] == "",
                    f"Unexpected active battery metrics node {node.node}")
        else:
            _same_float(row["minimum_active_energy_wh"], active_minimum, f"Active minimum mismatch node {node.node}", ENERGY_TOL)
            _same_float(row["minimum_active_energy_time_s"], active_minimum_time, f"Active minimum time mismatch node {node.node}", BATTERY_TIMESTAMP_TOL_S)
            _same_float(row["minimum_active_reserve_margin_wh"], active_minimum - reserve_wh, f"Active reserve margin mismatch node {node.node}", ENERGY_TOL)
            minimum_active_margin = min(minimum_active_margin, active_minimum - reserve_wh)
        compute_energy = sum(power * (finish - start) / 3600 for start, finish, power, kind in rows if kind == "compute")
        tx_energy = sum(power * (finish - start) / 3600 for start, finish, power, kind in rows if kind == "tx")
        rx_energy = sum(power * (finish - start) / 3600 for start, finish, power, kind in rows if kind == "rx")
        _same_float(row["compute_energy_wh"], compute_energy, f"Compute energy mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["tx_energy_wh"], tx_energy, f"TX energy mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["rx_energy_wh"], rx_energy, f"RX energy mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["background_energy_wh"], background_energy, f"Background energy mismatch node {node.node}", ENERGY_TOL)
        _same_float(row["solar_energy_wh"], solar_energy, f"Solar energy mismatch node {node.node}", ENERGY_TOL)
        minimum_margin = min(minimum_margin, minimum - reserve_wh)
        nodes_below_reserve += int(minimum < reserve_wh - runtime_tolerance)
    return {
        "nodes_replayed": len(env.nodes),
        "minimum_margin_wh": minimum_margin,
        "minimum_active_margin_wh": "" if math.isinf(minimum_active_margin) else minimum_active_margin,
        "nodes_below_reserve_count": nodes_below_reserve,
    }


def _validate_lineage(cfg, env, templates, requests, transactions, decisions, activities, policy: str) -> dict[str, Any]:
    network = Network(env.links, len(env.nodes))
    request_map = {I(row["request_id"]): row for row in requests}
    decision_map: dict[tuple[int, int, int], dict[str, str]] = {}
    for row in decisions:
        key = (I(row["request_id"]), I(row["stage_index"]), I(row["branch_id"]))
        require(key not in decision_map, f"Duplicate decision {key}")
        require(key[0] in request_map and key[2] in (0, 1), f"Invalid decision key {key}")
        request = request_map[key[0]]
        template = templates[I(request["template_id"])]
        require(0 <= key[1] < len(template.stages), f"Decision stage outside trace {key}")
        stage = template.stages[key[1]]
        identity = stage.identity_keys[key[2]]
        require(row["expert_identity"] == identity, f"Decision expert mismatch {key}")
        target = I(row["actual_target_node_posthoc"])
        provider = I(row["selected_provider"])
        home = I(request["home_provider"])
        source = I(request["source_node"])
        require(I(row["home_provider"]) == home, f"Decision home provider mismatch {key}")
        require(env.node(target).provider == provider and target in env.placement[identity], f"Illegal exact replica {key}")
        if policy == "provider_local_fifo":
            require(provider == home, f"Provider-local policy selected remote provider {key}")
        forward, return_path = P(row["forward_path"]), P(row["return_path"])
        require(forward[0] == source and forward[-1] == target and return_path == tuple(reversed(forward)), f"Decision path semantics {key}")
        network.path_links(forward)
        if provider == home:
            require(row["quote_id"] == "" and row["quote_ingress_node"] == "" and row["quote_time_s"] == "", f"Local decision contains remote quote {key}")
            require(I(row["quote_target_exposed"]) == 0, f"Local quote exposure flag mismatch {key}")
            require(all(env.node(node).provider == home for node in forward), f"Local path exits home provider {key}")
        else:
            require(policy in SUPPORTED_POLICIES and policy != "provider_local_fifo", f"Remote decision under non-federated policy {key}")
            require(row["quote_id"] != "" and I(row["quote_target_exposed"]) == 0, f"Remote quote privacy mismatch {key}")
            ingress = I(row["quote_ingress_node"])
            require(ingress in forward and env.node(ingress).provider == provider, f"Remote ingress mismatch {key}")
            provider_sequence = [env.node(node).provider for node in forward]
            transitions = [(left, right) for left, right in zip(provider_sequence, provider_sequence[1:]) if left != right]
            require(transitions == [(home, provider)], f"Remote path must cross exactly one direct physical provider boundary {key}: {transitions}")
            require(provider_sequence.index(provider) == forward.index(ingress), f"Quote ingress is not the first remote-provider node {key}")
            require(all(owner == home for owner in provider_sequence[:forward.index(ingress)]), f"Remote path exposes third-provider transit before ingress {key}")
            require(all(owner == provider for owner in provider_sequence[forward.index(ingress):]), f"Remote path exits selected provider after ingress {key}")
            if policy in ("federated_quota_protected_fifo", "federated_quota_locality_guarded_fifo"):
                quote_age = F(row["decision_time_s"]) - F(row["quote_time_s"])
                ttl = float(cfg.raw.get("revision", {}).get("information", {}).get("quote_ttl_s", DEFAULT_INFORMATION["quote_ttl_s"]))
                require(-TOL <= quote_age <= ttl + TOL, f"Cached quote outside validity window {key}")
            else:
                _same_float(row["quote_time_s"], row["decision_time_s"], f"Quote/decision time mismatch {key}")
        if request_map[key[0]]["status"] == "completed" or I(request_map[key[0]]["stages_completed"]) > key[1]:
            require(F(row["decision_time_s"]) <= F(request["deadline_s"]) + TOL, f"Decision after deadline {key}")
        decision_map[key] = row

    activities_by_branch: dict[tuple[int, int, int], list[dict[str, str]]] = defaultdict(list)
    common_by_stage: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    for row in activities:
        request_id, stage_index, branch = I(row["request_id"]), I(row["stage_index"]), I(row["branch_id"])
        require(request_id in request_map, f"Activity refers to unknown request {request_id}")
        template = templates[I(request_map[request_id]["template_id"])]
        require(0 <= stage_index < len(template.stages), f"Activity stage outside trace {(request_id, stage_index)}")
        if branch == -1:
            require(row["kind"] == "common_compute", "Invalid common activity")
            common_by_stage[(request_id, stage_index)].append(row)
        else:
            require(branch in (0, 1), "Invalid branch ID")
            activities_by_branch[(request_id, stage_index, branch)].append(row)

    transaction_keys: set[tuple[int, int]] = set()
    for transaction in transactions:
        request_id, stage_index = I(transaction["request_id"]), I(transaction["stage_index"])
        key2 = (request_id, stage_index)
        require(key2 not in transaction_keys, f"Duplicate transaction {key2}")
        transaction_keys.add(key2)
        request = request_map[request_id]
        template = templates[I(request["template_id"])]
        require(0 <= stage_index < len(template.stages), f"Transaction stage outside trace {key2}")
        stage = template.stages[stage_index]
        require(I(transaction["logical_group_index"]) == stage.logical_group_index, f"Transaction logical group mismatch {key2}")
        require(I(transaction["layer_id"]) == stage.layer_id and transaction["phase"] == stage.phase, f"Transaction layer/phase mismatch {key2}")
        require(I(transaction["expert_a"]) == stage.expert_ids[0] and I(transaction["expert_b"]) == stage.expert_ids[1], f"Transaction expert mismatch {key2}")
        source = I(request["source_node"])
        common_rows = common_by_stage[key2]
        require(len(common_rows) == 1 and I(common_rows[0]["compute_node"]) == source, f"Common compute lineage {key2}")
        common = common_rows[0]
        expected_common = common_flops(stage) / (env.node(source).compute_gflops * 1e9)
        _same_float(common["duration_s"], expected_common, f"Common C/f mismatch {key2}", 2e-9)
        for field in ("common_enqueue_s", "common_start_s", "common_finish_s"):
            activity_field = field.replace("common_", "")
            _same_float(transaction[field], common[activity_field], f"Transaction common timestamp mismatch {key2}:{field}")
        branch_completion: list[float] = []
        for branch in (0, 1):
            key = (request_id, stage_index, branch)
            require(key in decision_map, f"Missing decision {key}")
            decision = decision_map[key]
            control_delay = (
                float(cfg.raw.get("revision", {}).get("information", {}).get("control_round_trip_s", DEFAULT_INFORMATION["control_round_trip_s"]))
                if policy in ("federated_quota_protected_fifo", "federated_quota_locality_guarded_fifo") and env.provider_count > 1
                else 0.0
            )
            _same_float(decision["decision_time_s"], F(common["finish_s"]) + control_delay,
                        f"Decision time differs from common completion plus stated coordination delay {key}")
            target = I(decision["actual_target_node_posthoc"])
            provider = I(decision["selected_provider"])
            require(I(transaction["provider_a" if branch == 0 else "provider_b"]) == provider, f"Transaction provider mismatch {key}")
            require(I(transaction["target_a" if branch == 0 else "target_b"]) == target, f"Transaction target mismatch {key}")
            forward, return_path = P(decision["forward_path"]), P(decision["return_path"])
            rows = sorted(activities_by_branch[key], key=lambda row: I(row["fifo_sequence"]))
            experts = [row for row in rows if row["kind"] == "expert_compute"]
            links = [row for row in rows if row["kind"] == "tx_rx"]
            require(len(experts) == 1 and I(experts[0]["compute_node"]) == target, f"Expert execution lineage {key}")
            expected_expert = EXPERT_FLOPS_PER_TOKEN * stage.token_count / (env.node(target).compute_gflops * 1e9)
            _same_float(experts[0]["duration_s"], expected_expert, f"Expert C/f mismatch {key}", 2e-9)
            expected_edges = list(zip(forward, forward[1:])) + list(zip(return_path, return_path[1:]))
            require([(I(row["sender"]), I(row["receiver"])) for row in links] == expected_edges, f"Hop-by-hop edge mismatch {key}")
            forward_count = len(forward) - 1
            ready = F(decision["decision_time_s"])
            for index, link_row in enumerate(links[:forward_count]):
                edge = expected_edges[index]
                link = network.by_key[(min(edge), max(edge))]
                _same_float(link_row["enqueue_s"], ready, f"Forward enqueue causality {key}:{index}")
                _same_float(link_row["duration_s"], stage.hidden_state_bytes * 8 / (link.bandwidth_mbps * 1e6), f"Forward serialization duration {key}:{index}", 2e-9)
                _same_float(link_row["post_service_delay_s"], link.propagation_s, f"Forward propagation {key}:{index}")
                ready = F(link_row["finish_s"]) + link.propagation_s
            _same_float(experts[0]["enqueue_s"], ready, f"Expert enqueue causality {key}")
            ready = F(experts[0]["finish_s"])
            for offset, link_row in enumerate(links[forward_count:]):
                edge = expected_edges[forward_count + offset]
                link = network.by_key[(min(edge), max(edge))]
                _same_float(link_row["enqueue_s"], ready, f"Return enqueue causality {key}:{offset}")
                _same_float(link_row["duration_s"], stage.hidden_state_bytes * 8 / (link.bandwidth_mbps * 1e6), f"Return serialization duration {key}:{offset}", 2e-9)
                _same_float(link_row["post_service_delay_s"], link.propagation_s, f"Return propagation {key}:{offset}")
                ready = F(link_row["finish_s"]) + link.propagation_s
            branch_completion.append(ready)
            _same_float(transaction["branch_a_complete_s" if branch == 0 else "branch_b_complete_s"], ready, f"Branch completion mismatch {key}")
        expected_join = max(branch_completion)
        _same_float(transaction["join_s"], expected_join, f"Exact top-2 join mismatch {key2}")
    return {
        "transactions_checked": len(transactions),
        "decisions_checked": len(decisions),
        "activities_checked": len(activities),
    }


def _reconstruct_max_kv(requests, jobs) -> int:
    jobs_by_request: dict[int, list[dict[str, str]]] = defaultdict(list)
    for job in jobs:
        jobs_by_request[I(job["request_id"])].append(job)
    events: list[tuple[float, int, int, int]] = []
    for request in requests:
        request_id = I(request["request_id"])
        if request["failure_reason"] == "kv_memory_infeasible":
            continue
        source, kv = I(request["source_node"]), I(request["kv_bytes"])
        events.append((F(request["arrival_s"]), 1, source, kv))
        release = F(request["completion_s"])
        for job in jobs_by_request.get(request_id, []):
            terminal = job["finish_s"] if job["status"] == "completed" else job["cancel_s"]
            if terminal != "":
                release = max(release, F(terminal))
        events.append((release, 0, source, -kv))
    used: dict[int, int] = defaultdict(int)
    maximum = 0
    for _, _, source, delta in sorted(events):
        used[source] += delta
        require(used[source] >= 0, "Independent KV accounting became negative")
        maximum = max(maximum, used[source])
    require(all(value == 0 for value in used.values()), "Independent KV accounting did not release all memory")
    return maximum


# ---------------------------------------------------------------------------
# Bounded-memory strict validator
# ---------------------------------------------------------------------------
import csv as _csv
import gzip as _gzip
import hashlib as _hashlib
import os as _os
import sqlite3 as _sqlite3
import tempfile as _tempfile
import time as _time
import shutil as _shutil

from .common import canonical_json_bytes as _canonical_json_bytes
from .engine import STREAM_FIELDS as _STREAM_FIELDS


def _q(identifier: str) -> str:
    require(identifier.replace('_', '').isalnum(), f'Unsafe SQL identifier: {identifier!r}')
    return '"' + identifier + '"'


class _DiskStreams:
    def __init__(self, policy_dir: pathlib.Path, scratch_root: str | pathlib.Path | None = None):
        self.policy_dir = pathlib.Path(policy_dir)
        configured_root = scratch_root or _os.environ.get('FEDMOE_VALIDATOR_TMP_ROOT')
        if configured_root:
            base = pathlib.Path(configured_root).resolve()
            base.mkdir(parents=True, exist_ok=True)
            self.temp_dir = pathlib.Path(_tempfile.mkdtemp(prefix='fedmoe_validator_', dir=str(base)))
        else:
            self.temp_dir = pathlib.Path(_tempfile.mkdtemp(prefix='fedmoe_validator_'))
        self.db_path = self.temp_dir / 'streams.sqlite3'
        self.connection = _sqlite3.connect(self.db_path)
        self.connection.row_factory = _sqlite3.Row
        self.connection.execute('PRAGMA journal_mode=OFF')
        self.connection.execute('PRAGMA synchronous=OFF')
        self.connection.execute('PRAGMA temp_store=FILE')
        self.connection.execute('PRAGMA cache_size=-32768')
        self.stats: dict[str, dict[str, Any]] = {}
        self.peak_database_bytes = 0

    def close(self) -> None:
        try:
            self.connection.close()
        finally:
            _shutil.rmtree(self.temp_dir, ignore_errors=True)

    def ingest(self, name: str) -> None:
        path = self.policy_dir / f'{name}.csv.gz'
        require(path.is_file(), f'Missing stream {path}')
        with _gzip.open(path, 'rt', encoding='utf-8', newline='') as handle:
            reader = _csv.DictReader(handle)
            expected = tuple(_STREAM_FIELDS[name])
            require(tuple(reader.fieldnames or ()) == expected, f'Stream schema mismatch {name}')
            columns = ','.join(f'{_q(field)} TEXT NOT NULL' for field in expected)
            self.connection.execute(f'CREATE TABLE {_q(name)} (row_index INTEGER PRIMARY KEY, {columns})')
            placeholders = ','.join('?' for _ in range(len(expected) + 1))
            insert = f'INSERT INTO {_q(name)} VALUES ({placeholders})'
            digest = _hashlib.sha256()
            batch = []
            count = 0
            for count, row in enumerate(reader, start=1):
                normalized = {field: row[field] for field in expected}
                digest.update(_canonical_json_bytes(normalized))
                digest.update(b'\n')
                batch.append((count - 1, *(normalized[field] for field in expected)))
                if len(batch) >= 5000:
                    self.connection.executemany(insert, batch)
                    batch.clear()
            if batch:
                self.connection.executemany(insert, batch)
            self.connection.commit()
        self.stats[name] = {
            'row_count': count,
            'semantic_sha256': digest.hexdigest(),
            'compressed_bytes': path.stat().st_size,
        }
        self.peak_database_bytes = max(self.peak_database_bytes, self.db_path.stat().st_size)

    def create_indexes(self) -> None:
        statements = (
            'CREATE UNIQUE INDEX request_id_uq ON requests(request_id)',
            'CREATE UNIQUE INDEX transaction_key_uq ON transactions(request_id,stage_index)',
            'CREATE INDEX transaction_request_idx ON transactions(request_id,stage_index)',
            'CREATE UNIQUE INDEX decision_key_uq ON decisions(request_id,stage_index,branch_id)',
            'CREATE INDEX decision_request_idx ON decisions(request_id,stage_index,branch_id)',
            'CREATE UNIQUE INDEX activity_job_uq ON activities(job_id)',
            'CREATE INDEX activity_request_idx ON activities(request_id,stage_index,branch_id,fifo_sequence)',
            'CREATE INDEX activity_compute_time_idx ON activities(server_type,compute_node,start_s,finish_s)',
            'CREATE INDEX activity_sender_time_idx ON activities(server_type,sender,start_s,finish_s)',
            'CREATE INDEX activity_receiver_time_idx ON activities(server_type,receiver,start_s,finish_s)',
            'CREATE INDEX activity_server_fifo_idx ON activities(server_type,server_id,fifo_sequence)',
            'CREATE UNIQUE INDEX job_id_uq ON jobs(job_id)',
            'CREATE UNIQUE INDEX job_fifo_uq ON jobs(fifo_sequence)',
            'CREATE INDEX job_request_idx ON jobs(request_id)',
            'CREATE UNIQUE INDEX queue_sequence_uq ON queue_events(event_sequence)',
            'CREATE INDEX queue_job_idx ON queue_events(job_id)',
            'CREATE UNIQUE INDEX battery_node_uq ON battery(node)',
        )
        for statement in statements:
            self.connection.execute(statement)
        self.connection.commit()
        self.peak_database_bytes = max(self.peak_database_bytes, self.db_path.stat().st_size)

    def rows(self, table: str, where: str = '', params: tuple[Any, ...] = (), order: str = '') -> list[dict[str, str]]:
        sql = f'SELECT * FROM {_q(table)}'
        if where:
            sql += ' WHERE ' + where
        if order:
            sql += ' ORDER BY ' + order
        return [dict(row) | {} for row in self.connection.execute(sql, params)]

    def iter_sql(self, sql: str, params: tuple[Any, ...] = ()):
        for row in self.connection.execute(sql, params):
            yield dict(row)

    def scalar(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        row = self.connection.execute(sql, params).fetchone()
        require(row is not None, f'Query returned no row: {sql}')
        return row[0]


def _strip_row_index(row: dict[str, str]) -> dict[str, str]:
    row.pop('row_index', None)
    return row


def _db_requests(db: _DiskStreams, cfg, env, templates, arrivals) -> tuple[dict[int, dict[str, str]], dict[str, Any]]:
    requests = [_strip_row_index(row) for row in db.rows('requests')]
    require(len(requests) == len(arrivals), 'Request/arrival count mismatch')
    request_map = {I(row['request_id']): row for row in requests}
    require(set(request_map) == set(range(len(arrivals))), 'Request IDs must be contiguous from zero')
    valid_failures = {'request_deadline', 'operation_cannot_finish_before_deadline', 'kv_memory_infeasible', 'exact_expert_unavailable_in_allowed_scope', 'late_completion',
                      'no_admissible_expert_pair', 'control_delay_exceeds_deadline',
                      'foreign_energy_guard_at_execution', 'local_backlog_guard_at_execution'}
    for request_id, arrival in enumerate(arrivals):
        row = request_map[request_id]
        template = templates[arrival.template_index]
        deadline = arrival.arrival_s + cfg.deadline_s
        _same_float(row['arrival_s'], arrival.arrival_s, f'Request arrival mismatch {request_id}')
        _same_float(row['deadline_s'], deadline, f'Request deadline mismatch {request_id}')
        require(I(row['source_node']) == arrival.source_node, f'Request source mismatch {request_id}')
        require(I(row['home_provider']) == env.node(arrival.source_node).provider, f'Request home provider mismatch {request_id}')
        require(I(row['template_id']) == arrival.template_index, f'Request template mismatch {request_id}')
        require(row['trace_id'] == template.trace_id, f'Request trace ID mismatch {request_id}')
        expected_kv = (template.prompt_tokens + template.decode_tokens) * int(cfg.raw['memory']['kv_bytes_per_context_token'])
        require(I(row['kv_bytes']) == expected_kv and I(row['kv_released']) == 1, f'Request KV mismatch {request_id}')
        require(row['status'] in ('completed', 'failed'), f'Invalid request status {request_id}')
        completion = F(row['completion_s'])
        _same_float(row['latency_s'], completion - arrival.arrival_s, f'Request latency mismatch {request_id}')
        require(arrival.arrival_s - TOL <= completion <= deadline + TOL, f'Request completion outside deadline {request_id}')
        stages = [I(value[0]) for value in db.connection.execute('SELECT stage_index FROM transactions WHERE request_id=? ORDER BY CAST(stage_index AS INTEGER)', (str(request_id),))]
        require(stages == list(range(len(stages))), f'Noncontiguous completed stages {request_id}')
        require(I(row['stages_completed']) == len(stages), f'Completed-stage count mismatch {request_id}')
        require(I(row['stages_total']) == len(template.stages), f'Total-stage count mismatch {request_id}')
        if row['status'] == 'completed':
            require(row['failure_reason'] == '' and len(stages) == len(template.stages), f'Completed request mismatch {request_id}')
            expected_completion = arrival.arrival_s if not stages else F(db.scalar('SELECT join_s FROM transactions WHERE request_id=? ORDER BY CAST(stage_index AS INTEGER) DESC LIMIT 1', (str(request_id),)))
            _same_float(completion, expected_completion, f'Completed request final join mismatch {request_id}')
        else:
            reason = row['failure_reason']
            require(reason in valid_failures, f'Unknown failure reason {request_id}: {reason}')
            if reason == 'request_deadline':
                _same_float(completion, deadline, f'Deadline failure mismatch {request_id}')
            elif reason == 'kv_memory_infeasible':
                _same_float(completion, arrival.arrival_s, f'KV failure mismatch {request_id}')
                require(I(db.scalar('SELECT COUNT(*) FROM jobs WHERE request_id=?', (str(request_id),))) == 0, f'KV-infeasible request created jobs {request_id}')
            elif reason == 'operation_cannot_finish_before_deadline':
                cancelled = db.connection.execute(
                    "SELECT duration_s,post_service_delay_s FROM jobs WHERE request_id=? AND status='cancelled' AND cancel_s!='' AND ABS(CAST(cancel_s AS REAL)-?)<=?",
                    (str(request_id), completion, TOL),
                ).fetchall()
                count = sum(
                    deadline_start_infeasible(completion, F(job['duration_s']), F(job['post_service_delay_s']), deadline)
                    for job in cancelled
                )
                require(count > 0, f'Deadline-start rejection lacks infeasible head job {request_id}')
    return request_map, {'requests_checked': len(requests)}


def _db_queues(db: _DiskStreams) -> dict[str, Any]:
    count = I(db.scalar('SELECT COUNT(*) FROM queue_events'))
    if count:
        require(I(db.scalar('SELECT MIN(CAST(event_sequence AS INTEGER)) FROM queue_events')) == 0, 'Queue sequence minimum mismatch')
        require(I(db.scalar('SELECT MAX(CAST(event_sequence AS INTEGER)) FROM queue_events')) == count - 1, 'Queue sequence maximum mismatch')
    jobs = I(db.scalar('SELECT COUNT(*) FROM jobs'))
    orphan_queue = db.connection.execute('SELECT q.job_id FROM queue_events q LEFT JOIN jobs j ON q.job_id=j.job_id WHERE j.job_id IS NULL LIMIT 1').fetchone()
    require(orphan_queue is None, 'Queue event references unknown job')
    bad = db.connection.execute("SELECT job_id FROM queue_events GROUP BY job_id HAVING SUM(CASE WHEN event='enqueue' THEN 1 ELSE 0 END)!=1 OR SUM(CASE WHEN event IN ('start','cancel_dead_request','cancel_request') THEN 1 ELSE 0 END)!=1 LIMIT 1").fetchone()
    require(bad is None and I(db.scalar("SELECT COUNT(*) FROM queue_events WHERE event='enqueue'")) == jobs, 'Each job must enter and leave one FIFO')
    states: dict[tuple[str, int], deque[str]] = defaultdict(deque)
    maxima = {'compute': 0, 'link': 0}
    sql = '''SELECT q.*,j.server_type AS j_server_type,j.server_id AS j_server_id,j.enqueue_s AS j_enqueue_s,j.start_s AS j_start_s,j.cancel_s AS j_cancel_s,j.status AS j_status
             FROM queue_events q JOIN jobs j ON q.job_id=j.job_id ORDER BY CAST(q.event_sequence AS INTEGER)'''
    for row in db.iter_sql(sql):
        key = (row['server_type'], I(row['server_id']))
        require(key[0] in maxima, f'Invalid queue server type {key}')
        require(row['j_server_type'] == key[0] and I(row['j_server_id']) == key[1], f'Queue server mismatch {row["job_id"]}')
        expected_time = row['j_enqueue_s'] if row['event'] == 'enqueue' else (row['j_start_s'] if row['event'] == 'start' else row['j_cancel_s'])
        _same_float(row['time_s'], expected_time, f'Queue event time mismatch {row["job_id"]}')
        queue = states[key]
        if row['event'] == 'enqueue':
            queue.append(row['job_id'])
        elif row['event'] in ('start', 'cancel_dead_request'):
            require(queue and queue[0] == row['job_id'], f'Strict FIFO head mismatch {key}')
            queue.popleft()
            require((row['event'] == 'start' and row['j_status'] == 'completed') or (row['event'] != 'start' and row['j_status'] == 'cancelled'), f'Queue terminal status mismatch {row["job_id"]}')
        elif row['event'] == 'cancel_request':
            require(row['job_id'] in queue and row['j_status'] == 'cancelled', f'Invalid request cancellation {row["job_id"]}')
            queue.remove(row['job_id'])
        else:
            raise RuntimeError(f'Unknown queue event {row["event"]}')
        require(I(row['queue_depth_after']) == len(queue), f'Queue depth mismatch {row["job_id"]}')
        maxima[key[0]] = max(maxima[key[0]], len(queue))
    require(all(not queue for queue in states.values()), 'Nonempty terminal FIFO')
    return {'event_count': count, 'max_compute_queue': maxima['compute'], 'max_link_queue': maxima['link']}


def _db_jobs(db: _DiskStreams, env) -> dict[str, Any]:
    jobs = I(db.scalar('SELECT COUNT(*) FROM jobs'))
    activities = I(db.scalar('SELECT COUNT(*) FROM activities'))
    orphan_activity = db.connection.execute('SELECT a.job_id FROM activities a LEFT JOIN jobs j ON a.job_id=j.job_id WHERE j.job_id IS NULL LIMIT 1').fetchone()
    require(orphan_activity is None, 'Activity references unknown job')
    completed_jobs = I(db.scalar("SELECT COUNT(*) FROM jobs WHERE status='completed'"))
    require(activities == completed_jobs, 'Every completed job must have exactly one activity and cancelled jobs must have none')
    if jobs:
        require(I(db.scalar('SELECT MIN(CAST(fifo_sequence AS INTEGER)) FROM jobs')) == 0 and I(db.scalar('SELECT MAX(CAST(fifo_sequence AS INTEGER)) FROM jobs')) == jobs - 1, 'FIFO sequence must be contiguous')
    network = Network(env.links, len(env.nodes))
    sql = '''SELECT j.*,r.deadline_s AS request_deadline,a.job_id AS a_job_id,a.request_id AS a_request_id,a.stage_index AS a_stage_index,a.branch_id AS a_branch_id,a.kind AS a_kind,a.server_type AS a_server_type,a.server_id AS a_server_id,a.enqueue_s AS a_enqueue_s,a.start_s AS a_start_s,a.finish_s AS a_finish_s,a.duration_s AS a_duration_s,a.post_service_delay_s AS a_tail,a.fifo_sequence AS a_fifo
             FROM jobs j JOIN requests r ON j.request_id=r.request_id LEFT JOIN activities a ON j.job_id=a.job_id ORDER BY CAST(j.fifo_sequence AS INTEGER)'''
    seen = 0
    for row in db.iter_sql(sql):
        seen += 1
        require(row['status'] in ('completed', 'cancelled'), f'Nonterminal job {row["job_id"]}')
        if row['status'] == 'completed':
            require(row['a_job_id'] is not None and row['start_s'] != '' and row['finish_s'] != '' and row['cancel_s'] == '', f'Completed job timestamps {row["job_id"]}')
            start, finish, duration, tail = F(row['start_s']), F(row['finish_s']), F(row['duration_s']), F(row['post_service_delay_s'])
            _same_float(finish - start, duration, f'Job duration mismatch {row["job_id"]}')
            require(start + TOL >= F(row['enqueue_s']) and finish + tail <= F(row['request_deadline']) + TOL, f'Job timing/deadline mismatch {row["job_id"]}')
            pairs = (('request_id','a_request_id'),('stage_index','a_stage_index'),('branch_id','a_branch_id'),('kind','a_kind'),('server_type','a_server_type'),('server_id','a_server_id'),('fifo_sequence','a_fifo'))
            for left, right in pairs:
                require(str(row[left]) == str(row[right]), f'Activity/job lineage mismatch {row["job_id"]}:{left}')
            for left, right in (('enqueue_s','a_enqueue_s'),('start_s','a_start_s'),('finish_s','a_finish_s'),('duration_s','a_duration_s'),('post_service_delay_s','a_tail')):
                _same_float(row[left], row[right], f'Activity/job time mismatch {row["job_id"]}:{left}')
            if row['server_type'] == 'link':
                _same_float(tail, network.by_id[I(row['server_id'])].propagation_s, f'Link tail mismatch {row["job_id"]}')
            else:
                _same_float(tail, 0.0, f'Compute tail mismatch {row["job_id"]}')
        else:
            require(row['a_job_id'] is None and row['cancel_s'] != '' and row['start_s'] == '' and row['finish_s'] == '', f'Cancelled job mismatch {row["job_id"]}')
    require(seen == jobs, 'Job iteration count mismatch')
    previous: dict[tuple[str, int], float] = {}
    for row in db.iter_sql("SELECT server_type,server_id,start_s,finish_s FROM jobs WHERE status='completed' ORDER BY server_type,CAST(server_id AS INTEGER),CAST(start_s AS REAL)"):
        key = (row['server_type'], I(row['server_id']))
        if key in previous:
            require(F(row['start_s']) >= previous[key] - TOL, f'Resource overlap {key}')
        previous[key] = F(row['finish_s'])
    return {'jobs_checked': jobs, 'activities_checked': activities, 'servers_checked': len(previous)}


def _next_sun_boundary(node, orbit: float, eclipse: float, time_s: float) -> float:
    local = (time_s + node.sunlight_phase_s) % orbit
    sunlight_end = orbit * (1 - eclipse)
    delta = sunlight_end - local if local < sunlight_end else orbit - local
    if delta <= BATTERY_TIME_EPS_S:
        delta = orbit * eclipse if local < sunlight_end else sunlight_end
    return time_s + delta



def _independent_compositional_admission_for_node(db: _DiskStreams, cfg, node) -> dict[str, Any]:
    # Validator-owned replay of every operation admission on one satellite.
    battery = cfg.raw['battery']
    background = float(battery['background_power_w'])
    tx_power = float(battery['tx_power_w'])
    rx_power = float(battery['rx_power_w'])
    orbit = float(battery['orbit_period_s'])
    eclipse = float(battery['eclipse_fraction'])
    reserve = node.battery_capacity_wh * float(battery['reserve_fraction'])
    guard = float(battery['operation_admission_guard_wh'])
    tolerance = float(battery['runtime_energy_tolerance_wh'])

    sql = '''SELECT t,event_order,activity_id,finish_s,power_w FROM (
               SELECT CAST(start_s AS REAL) AS t,1 AS event_order,job_id AS activity_id,CAST(finish_s AS REAL) AS finish_s,? AS power_w
                 FROM activities WHERE server_type='compute' AND compute_node=?
               UNION ALL
               SELECT CAST(finish_s AS REAL),0,job_id,CAST(finish_s AS REAL),?
                 FROM activities WHERE server_type='compute' AND compute_node=?
               UNION ALL
               SELECT CAST(start_s AS REAL),1,job_id || ':tx',CAST(finish_s AS REAL),?
                 FROM activities WHERE server_type='link' AND sender=?
               UNION ALL
               SELECT CAST(finish_s AS REAL),0,job_id || ':tx',CAST(finish_s AS REAL),?
                 FROM activities WHERE server_type='link' AND sender=?
               UNION ALL
               SELECT CAST(start_s AS REAL),1,job_id || ':rx',CAST(finish_s AS REAL),?
                 FROM activities WHERE server_type='link' AND receiver=?
               UNION ALL
               SELECT CAST(finish_s AS REAL),0,job_id || ':rx',CAST(finish_s AS REAL),?
                 FROM activities WHERE server_type='link' AND receiver=?
             ) ORDER BY t,event_order,activity_id'''
    params = (
        node.compute_power_w, str(node.node), node.compute_power_w, str(node.node),
        tx_power, str(node.node), tx_power, str(node.node),
        rx_power, str(node.node), rx_power, str(node.node),
    )
    cursor = db.connection.execute(sql, params)
    row = cursor.fetchone()
    energy = node.battery_capacity_wh * node.initial_soc
    time_s = 0.0
    active: dict[str, tuple[float, float]] = {}
    admission_groups = 0
    admitted_operations = 0
    minimum_guard_margin = math.inf

    def sunlit(mid: float) -> bool:
        return (mid + node.sunlight_phase_s) % orbit < orbit * (1 - eclipse)

    def advance(current_energy: float, start_s: float, finish_s: float, loads: dict[str, tuple[float, float]]) -> tuple[float, float]:
        minimum = current_energy
        t = start_s
        while t < finish_s - BATTERY_TIME_EPS_S:
            bounds = [finish_s, _next_sun_boundary(node, orbit, eclipse, t)]
            bounds.extend(load_finish for load_finish, _ in loads.values() if load_finish > t + BATTERY_TIME_EPS_S)
            end = min(bounds)
            mid = (t + end) / 2
            solar = node.solar_power_w if sunlit(mid) else 0.0
            load_power = sum(power for load_finish, power in loads.values() if load_finish > mid + BATTERY_TIME_EPS_S)
            current_energy = min(
                node.battery_capacity_wh,
                current_energy + (solar - background - load_power) * (end - t) / 3600.0,
            )
            minimum = min(minimum, current_energy)
            t = end
        return current_energy, minimum

    while row is not None:
        event_time = F(row['t'])
        require(event_time + BATTERY_TIME_EPS_S >= time_s, f'Retrograde admission replay node {node.node}')
        energy, _ = advance(energy, time_s, event_time, active)
        time_s = event_time
        group = []
        while row is not None and abs(F(row['t']) - event_time) <= BATTERY_TIME_EPS_S:
            group.append(row)
            row = cursor.fetchone()
        for event in group:
            if I(event['event_order']) == 0:
                active.pop(str(event['activity_id']), None)
        candidates: dict[str, tuple[float, float]] = {}
        for event in group:
            if I(event['event_order']) == 1:
                aid = str(event['activity_id'])
                require(aid not in active and aid not in candidates, f'Duplicate admission activity {aid}')
                candidates[aid] = (F(event['finish_s']), F(event['power_w']))
        if candidates:
            combined = dict(active)
            combined.update(candidates)
            horizon = max(finish for finish, _ in combined.values())
            _, predicted_minimum = advance(energy, event_time, horizon, combined)
            margin = predicted_minimum - reserve - guard
            require(
                margin >= -tolerance,
                f'Independent compositional admission violation node {node.node} time {event_time}: margin={margin}',
            )
            minimum_guard_margin = min(minimum_guard_margin, margin)
            admission_groups += 1
            admitted_operations += len(candidates)
            active.update(candidates)
    return {
        'admission_groups_checked': admission_groups,
        'operations_admitted_checked': admitted_operations,
        'minimum_predicted_guard_margin_wh': '' if math.isinf(minimum_guard_margin) else minimum_guard_margin,
    }


def _db_battery(db: _DiskStreams, cfg, env, final_s: float) -> dict[str, Any]:
    battery = cfg.raw['battery']
    background, tx_power, rx_power = map(float, (battery['background_power_w'], battery['tx_power_w'], battery['rx_power_w']))
    reserve_fraction, orbit, eclipse = map(float, (battery['reserve_fraction'], battery['orbit_period_s'], battery['eclipse_fraction']))
    runtime_tolerance = float(battery['runtime_energy_tolerance_wh'])
    crossing_time_tolerance = float(battery['crossing_time_tolerance_s'])
    observed = {I(row['node']): _strip_row_index(row) for row in db.rows('battery')}
    require(set(observed) == set(range(len(env.nodes))), 'Battery node set mismatch')
    minimum_margin = math.inf
    minimum_active_margin = math.inf
    below = 0
    admission_groups = 0
    admitted_operations = 0
    minimum_predicted_guard_margin = math.inf
    for node in env.nodes:
        admission = _independent_compositional_admission_for_node(db, cfg, node)
        admission_groups += int(admission['admission_groups_checked'])
        admitted_operations += int(admission['operations_admitted_checked'])
        if admission['minimum_predicted_guard_margin_wh'] != '':
            minimum_predicted_guard_margin = min(minimum_predicted_guard_margin, float(admission['minimum_predicted_guard_margin_wh']))
        params = (str(node.node), str(node.node), str(node.node), str(node.node), str(node.node), str(node.node))
        sql = '''SELECT t,SUM(delta) AS delta FROM (
                   SELECT CAST(start_s AS REAL) AS t, ? AS delta FROM activities WHERE server_type='compute' AND compute_node=?
                   UNION ALL SELECT CAST(finish_s AS REAL), -? FROM activities WHERE server_type='compute' AND compute_node=?
                   UNION ALL SELECT CAST(start_s AS REAL), ? FROM activities WHERE server_type='link' AND sender=?
                   UNION ALL SELECT CAST(finish_s AS REAL), -? FROM activities WHERE server_type='link' AND sender=?
                   UNION ALL SELECT CAST(start_s AS REAL), ? FROM activities WHERE server_type='link' AND receiver=?
                   UNION ALL SELECT CAST(finish_s AS REAL), -? FROM activities WHERE server_type='link' AND receiver=?
                 ) GROUP BY t ORDER BY t'''
        cursor = db.connection.execute(sql, (node.compute_power_w, str(node.node), node.compute_power_w, str(node.node), tx_power, str(node.node), tx_power, str(node.node), rx_power, str(node.node), rx_power, str(node.node)))
        next_event = cursor.fetchone()
        t = 0.0
        power = 0.0
        energy = node.battery_capacity_wh * node.initial_soc
        minimum, minimum_time = energy, 0.0
        active_minimum, active_time = math.inf, None
        active_timestamp_energy = math.inf
        first_below = None
        solar_energy = background_energy = 0.0
        while t < final_s - BATTERY_TIME_EPS_S:
            event_time = final_s if next_event is None else min(final_s, F(next_event['t']))
            sun_time = min(final_s, _next_sun_boundary(node, orbit, eclipse, t))
            end = min(event_time, sun_time, final_s)
            if end > t + BATTERY_TIME_EPS_S:
                mid = (t + end) / 2
                solar = node.solar_power_w if (mid + node.sunlight_phase_s) % orbit < orbit * (1 - eclipse) else 0.0
                dt = end - t
                start_energy = energy
                if power > 1e-12:
                    active_minimum, active_time, active_timestamp_energy = _record_active_minimum_candidate(
                        active_minimum,
                        active_time,
                        active_timestamp_energy,
                        start_energy,
                        t,
                    )
                net_power = solar - background - power
                energy = min(node.battery_capacity_wh, start_energy + net_power * dt / 3600)
                reserve = node.battery_capacity_wh * reserve_fraction
                if first_below is None:
                    first_below = _linear_reserve_crossing(t, end, start_energy, energy, reserve, net_power)
                solar_energy += solar * dt / 3600
                background_energy += background * dt / 3600
                if energy < minimum:
                    minimum, minimum_time = energy, end
                if power > 1e-12:
                    active_minimum, active_time, active_timestamp_energy = _record_active_minimum_candidate(
                        active_minimum,
                        active_time,
                        active_timestamp_energy,
                        energy,
                        end,
                    )
                require(energy >= -runtime_tolerance, f'Independent physical depletion node {node.node}')
                if power > 1e-12:
                    require(energy >= reserve - runtime_tolerance, f'Independent active reserve violation node {node.node}')
                t = end
            if next_event is not None and abs(F(next_event['t']) - t) <= BATTERY_TIME_EPS_S:
                power += F(next_event['delta'])
                next_event = cursor.fetchone()
            elif end <= t + BATTERY_TIME_EPS_S and t < final_s:
                t = min(final_s, t + BATTERY_TIME_EPS_S)
        row = observed[node.node]
        reserve = node.battery_capacity_wh * reserve_fraction
        require(I(row['provider']) == node.provider, f'Battery provider mismatch {node.node}')
        for key, value in (('final_energy_wh',energy),('minimum_energy_wh',minimum),('minimum_energy_time_s',minimum_time),('reserve_wh',reserve),('minimum_reserve_margin_wh',minimum-reserve),('background_energy_wh',background_energy),('solar_energy_wh',solar_energy)):
            _same_float(row[key], value, f'Battery mismatch {node.node}:{key}', ENERGY_TOL)
        expected_first = '' if first_below is None else first_below
        require((row['first_below_reserve_time_s'] == '' and expected_first == '') or abs(F(row['first_below_reserve_time_s']) - F(expected_first)) <= crossing_time_tolerance, f'First below mismatch {node.node}')
        if math.isinf(active_minimum):
            require(row['minimum_active_energy_wh'] == '' and row['minimum_active_energy_time_s'] == '' and row['minimum_active_reserve_margin_wh'] == '', f'Unexpected active metrics {node.node}')
        else:
            _same_float(row['minimum_active_energy_wh'], active_minimum, f'Active minimum mismatch {node.node}', ENERGY_TOL)
            _same_float(row['minimum_active_energy_time_s'], active_time, f'Active time mismatch {node.node}', BATTERY_TIMESTAMP_TOL_S)
            _same_float(row['minimum_active_reserve_margin_wh'], active_minimum-reserve, f'Active margin mismatch {node.node}', ENERGY_TOL)
            minimum_active_margin = min(minimum_active_margin, active_minimum-reserve)
        compute_energy = F(db.scalar("SELECT COALESCE(SUM(CAST(duration_s AS REAL)),0) FROM activities WHERE server_type='compute' AND compute_node=?", (str(node.node),))) * node.compute_power_w / 3600
        tx_energy = F(db.scalar("SELECT COALESCE(SUM(CAST(duration_s AS REAL)),0) FROM activities WHERE server_type='link' AND sender=?", (str(node.node),))) * tx_power / 3600
        rx_energy = F(db.scalar("SELECT COALESCE(SUM(CAST(duration_s AS REAL)),0) FROM activities WHERE server_type='link' AND receiver=?", (str(node.node),))) * rx_power / 3600
        _same_float(row['compute_energy_wh'], compute_energy, f'Compute energy mismatch {node.node}', ENERGY_TOL)
        _same_float(row['tx_energy_wh'], tx_energy, f'TX energy mismatch {node.node}', ENERGY_TOL)
        _same_float(row['rx_energy_wh'], rx_energy, f'RX energy mismatch {node.node}', ENERGY_TOL)
        minimum_margin = min(minimum_margin, minimum-reserve)
        below += int(minimum < reserve - runtime_tolerance)
    return {'nodes_replayed': len(env.nodes), 'minimum_margin_wh': minimum_margin, 'minimum_active_margin_wh': '' if math.isinf(minimum_active_margin) else minimum_active_margin, 'nodes_below_reserve_count': below, 'compositional_admission_groups_checked': admission_groups, 'compositional_admitted_operations_checked': admitted_operations, 'minimum_predicted_admission_guard_margin_wh': '' if math.isinf(minimum_predicted_guard_margin) else minimum_predicted_guard_margin}


def _db_lineage(db: _DiskStreams, cfg, env, templates, request_map, policy: str) -> dict[str, Any]:
    total_tx = total_decisions = total_activities = 0
    for request_id in sorted(request_map):
        request = request_map[request_id]
        transactions = [_strip_row_index(row) for row in db.rows('transactions', 'request_id=?', (str(request_id),), 'CAST(stage_index AS INTEGER)')]
        decisions = [_strip_row_index(row) for row in db.rows('decisions', 'request_id=?', (str(request_id),), 'CAST(stage_index AS INTEGER),CAST(branch_id AS INTEGER)')]
        activities = [_strip_row_index(row) for row in db.rows('activities', 'request_id=?', (str(request_id),), 'CAST(fifo_sequence AS INTEGER)')]
        result = _validate_lineage(cfg, env, templates, [request], transactions, decisions, activities, policy)
        total_tx += result['transactions_checked']
        total_decisions += result['decisions_checked']
        total_activities += result['activities_checked']
    return {'transactions_checked': total_tx, 'decisions_checked': total_decisions, 'activities_checked': total_activities}


def _db_max_kv(db: _DiskStreams, request_map) -> int:
    events = []
    for request_id, request in request_map.items():
        if request['failure_reason'] == 'kv_memory_infeasible':
            continue
        release = F(request['completion_s'])
        terminal = db.connection.execute("SELECT MAX(CASE WHEN status='completed' THEN CAST(finish_s AS REAL) ELSE CAST(cancel_s AS REAL) END) FROM jobs WHERE request_id=?", (str(request_id),)).fetchone()[0]
        if terminal is not None:
            release = max(release, F(terminal))
        source, kv = I(request['source_node']), I(request['kv_bytes'])
        events.append((F(request['arrival_s']), 1, source, kv))
        events.append((release, 0, source, -kv))
    used = defaultdict(int)
    maximum = 0
    for _, _, source, delta in sorted(events):
        used[source] += delta
        require(used[source] >= 0, 'Independent KV accounting negative')
        maximum = max(maximum, used[source])
    require(all(value == 0 for value in used.values()), 'Independent KV release mismatch')
    return maximum



def _percentile(values: list[float], q: float):
    if not values:
        return None
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    lo, hi = math.floor(x), math.ceil(x)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (x - lo)


def _summary_semantic_digest_valid(summary: dict[str, Any]) -> bool:
    semantic_source = {
        key: summary[key]
        for key in sorted(summary)
        if key not in (
            'semantic_digest', 'peak_rss_kib', 'simulation_elapsed_wall_s',
            'terminal_job_spool_peak_rows', 'terminal_job_spool_peak_bytes',
            'compact_terminal_job_reorder_peak_memory_bytes',
        )
    }
    return summary.get('semantic_digest') == sha256_json(semantic_source)


def _validate_compact_policy(path, cfg, env, templates, arrivals, metadata, final_s) -> dict[str, Any]:
    """Validate compact sufficient evidence without SQLite or raw event replay.

    Full event-level scientific predicates remain release-gated by the audit/full
    regression suite. This per-production validator verifies deterministic input
    binding, request lifecycle fields, battery summary consistency, compact
    aggregates, provider/node/link accounting, durable-stream commitments and
    absence of accidentally persisted high-volume streams. Omitted streams are
    counted but intentionally not hashed because they cannot be replayed.
    """
    path = pathlib.Path(path)
    policy = path.name
    require(policy in SUPPORTED_POLICIES, f'Unknown policy directory: {policy}')
    summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
    require(summary['policy'] == policy, 'Policy summary/directory mismatch')
    require(summary.get('evidence_mode') == 'compact', 'Compact validator received non-compact policy')
    require(summary.get('evidence_architecture') == 'compact_sufficient_statistics_count_only_high_volume_streams', 'Compact evidence architecture mismatch')
    require(summary.get('terminal_job_ordering_spool') == 'not_applicable_count_only', 'Compact terminal-job ordering architecture mismatch')
    require(I(summary.get('terminal_job_spool_peak_bytes', -1)) == 0, 'Compact mode must not use terminal-job SQLite spool bytes')
    require(I(summary.get('compact_terminal_job_reorder_peak_memory_bytes', -1)) == 0, 'Compact mode must not use terminal-job reorder memory')
    require(_summary_semantic_digest_valid(summary), 'Compact semantic digest mismatch')
    for key, value in metadata.items():
        require(summary.get(key) == value, f'Policy metadata mismatch {policy}:{key}')
    require(summary['resource_discipline'] == 'strict_nonpreemptive_fifo', 'Resource discipline changed')
    require(summary['future_resource_reservations'] is False and summary['rerouting_after_dispatch'] is False, 'Future scheduling/rerouting reintroduced')
    require(summary['information_model'] == 'provider_private_state_remote_compact_quotes', 'Information model changed')
    require(summary['battery_admission_rule'] == 'compositional_latest_active_finish_reserve_guard' and summary['idle_below_reserve_allowed'] is True, 'Battery semantics changed')
    require(summary.get('active_minimum_evidence_rule') == 'durable_active_interval_boundary_exact_energy_hysteretic_time_1e-9_wh', 'Active-minimum semantics changed')
    require(summary['deadline_start_rule'] == 'service_and_propagation_must_finish_by_request_deadline', 'Deadline semantics changed')

    high_volume = ('transactions','decisions','activities','jobs','queue_events')
    for name in high_volume:
        require(not (path / f'{name}.csv.gz').exists(), f'Compact run unexpectedly persisted {name}.csv.gz')
        require(I(summary['stream_compressed_bytes'][name]) == 0, f'Compact durable bytes nonzero for {name}')
        require(I(summary['stream_row_counts'][name]) >= 0, f'Invalid compact row count for {name}')
        require(name not in summary['stream_digests'], f'Compact run must not claim an unreplayable digest for {name}')

    requests = read_gzip_csv_rows(path / 'requests.csv.gz')
    battery = read_gzip_csv_rows(path / 'battery.csv.gz')
    require(canonical_row_stream_sha256(requests) == summary['stream_digests']['requests'], 'Request stream digest mismatch')
    require(canonical_row_stream_sha256(battery) == summary['stream_digests']['battery'], 'Battery stream digest mismatch')
    require(len(requests) == I(summary['stream_row_counts']['requests']) == len(arrivals), 'Compact request count mismatch')
    require(len(battery) == I(summary['stream_row_counts']['battery']) == len(env.nodes), 'Compact battery row count mismatch')
    require((path / 'requests.csv.gz').stat().st_size == I(summary['stream_compressed_bytes']['requests']), 'Request compressed byte count mismatch')
    require((path / 'battery.csv.gz').stat().st_size == I(summary['stream_compressed_bytes']['battery']), 'Battery compressed byte count mismatch')

    request_map = {}
    completed = 0
    failures = Counter()
    latencies = []
    completed_by_provider = Counter()
    requests_by_provider = Counter()
    for row in requests:
        rid = I(row['request_id'])
        require(rid not in request_map and 0 <= rid < len(arrivals), 'Invalid/duplicate request id')
        request_map[rid] = row
        arrival = arrivals[rid]
        template = templates[arrival.template_index]
        _same_float(row['arrival_s'], arrival.arrival_s, f'Arrival mismatch request {rid}', 1e-12)
        _same_float(row['deadline_s'], arrival.arrival_s + cfg.deadline_s, f'Deadline mismatch request {rid}', 1e-12)
        require(I(row['source_node']) == arrival.source_node, f'Source mismatch request {rid}')
        home = env.node(arrival.source_node).provider
        require(I(row['home_provider']) == home, f'Home provider mismatch request {rid}')
        require(row['template_id'] == str(template.template_id) and row['trace_id'] == str(template.trace_id), f'Trace/template mismatch request {rid}')
        require(I(row['stages_total']) == len(template.stages), f'Stage total mismatch request {rid}')
        require(0 <= I(row['stages_completed']) <= I(row['stages_total']), f'Invalid completed-stage count request {rid}')
        expected_kv = (template.prompt_tokens + template.decode_tokens) * int(cfg.raw['memory']['kv_bytes_per_context_token'])
        require(I(row['kv_bytes']) == expected_kv and I(row['kv_released']) == 1, f'KV compact evidence mismatch request {rid}')
        completion = F(row['completion_s'])
        latency = F(row['latency_s'])
        _same_float(latency, completion - F(row['arrival_s']), f'Latency mismatch request {rid}', 1e-9)
        require(completion + TOL >= F(row['arrival_s']) and completion <= final_s + TOL, f'Completion outside horizon request {rid}')
        requests_by_provider[home] += 1
        if row['status'] == 'completed':
            require(row['failure_reason'] == '', f'Completed request has failure reason {rid}')
            require(I(row['stages_completed']) == I(row['stages_total']), f'Completed request missing stages {rid}')
            require(completion <= F(row['deadline_s']) + RUNTIME_EPS + TOL, f'Completed request after deadline {rid}')
            completed += 1
            completed_by_provider[home] += 1
            latencies.append(latency)
        else:
            require(row['status'] == 'failed' and row['failure_reason'] != '', f'Invalid request terminal status {rid}')
            failures[row['failure_reason']] += 1
    require(set(request_map) == set(range(len(arrivals))), 'Compact request ID set incomplete')

    battery_map = {}
    runtime_tol = float(cfg.raw['battery']['runtime_energy_tolerance_wh'])
    reserve_fraction = float(cfg.raw['battery']['reserve_fraction'])
    for row in battery:
        node_id = I(row['node'])
        require(node_id not in battery_map and 0 <= node_id < len(env.nodes), 'Invalid/duplicate battery node')
        battery_map[node_id] = row
        node = env.node(node_id)
        require(I(row['provider']) == node.provider, f'Battery provider mismatch {node_id}')
        reserve = node.battery_capacity_wh * reserve_fraction
        _same_float(row['reserve_wh'], reserve, f'Reserve mismatch {node_id}', ENERGY_TOL)
        final_energy = F(row['final_energy_wh'])
        minimum = F(row['minimum_energy_wh'])
        require(final_energy >= -runtime_tol and minimum >= -runtime_tol, f'Physical depletion in compact battery row {node_id}')
        require(minimum <= final_energy + ENERGY_TOL, f'Battery minimum exceeds final energy {node_id}')
        initial_energy = node.battery_capacity_wh * node.initial_soc
        require(minimum <= initial_energy + ENERGY_TOL, f'Battery minimum exceeds initial energy {node_id}')
        require(final_energy <= node.battery_capacity_wh + ENERGY_TOL and minimum <= node.battery_capacity_wh + ENERGY_TOL, f'Battery capacity exceeded {node_id}')
        minimum_time = F(row['minimum_energy_time_s'])
        require(-TOL <= minimum_time <= final_s + TOL, f'Battery minimum time outside horizon {node_id}')
        active_energy = row['minimum_active_energy_wh']
        active_time = row['minimum_active_energy_time_s']
        active_margin = row['minimum_active_reserve_margin_wh']
        if active_energy == '':
            require(active_time == '' and active_margin == '', f'Partial active-minimum tuple {node_id}')
        else:
            require(active_time != '' and active_margin != '', f'Incomplete active-minimum tuple {node_id}')
            require(F(active_energy) + ENERGY_TOL >= minimum, f'Active minimum below global minimum {node_id}')
            require(-TOL <= F(active_time) <= final_s + TOL, f'Active minimum time outside horizon {node_id}')
            _same_float(active_margin, F(active_energy) - reserve, f'Active minimum margin mismatch {node_id}', ENERGY_TOL)
        first_below = row['first_below_reserve_time_s']
        if minimum < reserve - runtime_tol:
            require(first_below != '', f'Missing first-below-reserve timestamp {node_id}')
        if first_below != '':
            require(-TOL <= F(first_below) <= final_s + TOL, f'First-below-reserve time outside horizon {node_id}')
        _same_float(row['minimum_reserve_margin_wh'], minimum - reserve, f'Battery margin mismatch {node_id}', ENERGY_TOL)
        for key in ('compute_energy_wh','tx_energy_wh','rx_energy_wh','background_energy_wh','solar_energy_wh'):
            require(F(row[key]) >= -ENERGY_TOL, f'Negative energy component {node_id}:{key}')
    require(set(battery_map) == set(range(len(env.nodes))), 'Compact battery node set incomplete')

    paper = json.loads((path / 'paper_summary.json').read_text(encoding='utf-8'))
    require(summary.get('paper_summary_sha256') == sha256_json(paper), 'Paper summary digest mismatch')
    require(I(paper['request_count']) == len(requests), 'Paper request count mismatch')
    require(I(paper['completed_requests']) == completed and I(paper['failed_requests']) == len(requests)-completed, 'Paper completion counts mismatch')
    _same_float(paper['completion_ratio'], completed/max(1,len(requests)), 'Paper completion ratio mismatch', 1e-12)
    require(paper['failure_reasons'] == dict(sorted(failures.items())), 'Paper failure composition mismatch')
    expected_mean = sum(latencies)/len(latencies) if latencies else None
    if expected_mean is None:
        require(paper['success_latency_mean_s'] is None and paper['success_latency_p50_s'] is None and paper['success_latency_p95_s'] is None, 'Unexpected latency aggregates')
    else:
        _same_float(paper['success_latency_mean_s'], expected_mean, 'Paper mean latency mismatch', 1e-12)
        _same_float(paper['success_latency_p50_s'], _percentile(latencies,.50), 'Paper p50 latency mismatch', 1e-12)
        _same_float(paper['success_latency_p95_s'], _percentile(latencies,.95), 'Paper p95 latency mismatch', 1e-12)
    require(I(paper['decision_count']) == I(summary['decision_count']), 'Paper decision count mismatch')
    require(I(paper['cross_provider_branch_count']) == I(summary['cross_provider_branch_count']), 'Paper cross-provider count mismatch')
    _same_float(paper['offload_fraction'], I(summary['cross_provider_branch_count'])/max(1,I(summary['decision_count'])), 'Paper offload fraction mismatch', 1e-12)
    require(I(paper['max_compute_queue']) == I(summary['max_compute_queue']) and I(paper['max_link_queue']) == I(summary['max_link_queue']), 'Paper queue maximum mismatch')
    min_margin = min(F(r['minimum_reserve_margin_wh']) for r in battery)
    _same_float(paper['minimum_battery_margin_wh'], min_margin, 'Paper battery margin mismatch', ENERGY_TOL)
    service_energy = sum(F(r['compute_energy_wh'])+F(r['tx_energy_wh'])+F(r['rx_energy_wh']) for r in battery)
    _same_float(paper['dynamic_service_energy_wh'], service_energy, 'Paper service energy mismatch', ENERGY_TOL)
    if completed:
        _same_float(paper['dynamic_service_energy_per_completed_request_wh'], service_energy / completed,
                    'Paper service energy per completion mismatch', ENERGY_TOL)
    else:
        require(paper['dynamic_service_energy_per_completed_request_wh'] is None,
                'Energy per completed request is undefined when no request completes')

    provider_rows = read_gzip_csv_rows(path / 'provider_summary.csv.gz')
    node_rows = read_gzip_csv_rows(path / 'node_summary.csv.gz')
    link_rows = read_gzip_csv_rows(path / 'link_summary.csv.gz')
    require(len(provider_rows) == cfg.provider_count == I(summary['provider_summary_row_count']), 'Provider summary row count mismatch')
    require(len(node_rows) == len(env.nodes) == I(summary['node_summary_row_count']), 'Node summary row count mismatch')
    require(len(link_rows) == len(env.links) == I(summary['link_summary_row_count']), 'Link summary row count mismatch')

    provider_map = {I(r['provider']): r for r in provider_rows}
    require(set(provider_map) == set(range(cfg.provider_count)), 'Provider summary ID set mismatch')
    require(sum(I(r['request_count']) for r in provider_rows) == len(requests), 'Provider request accounting mismatch')
    require(sum(I(r['completed_requests']) for r in provider_rows) == completed, 'Provider completion accounting mismatch')
    require(sum(I(r['home_branch_count']) for r in provider_rows) == I(summary['decision_count']), 'Provider home-branch accounting mismatch')
    require(sum(I(r['selected_branch_count']) for r in provider_rows) == I(summary['decision_count']), 'Provider selected-branch accounting mismatch')
    require(sum(I(r['offload_in_branch_count']) for r in provider_rows) == I(summary['cross_provider_branch_count']), 'Provider offload-in accounting mismatch')
    require(sum(I(r['offload_out_branch_count']) for r in provider_rows) == I(summary['cross_provider_branch_count']), 'Provider offload-out accounting mismatch')
    for provider, row in provider_map.items():
        require(I(row['request_count']) == requests_by_provider[provider], f'Provider request mismatch {provider}')
        require(I(row['completed_requests']) == completed_by_provider[provider], f'Provider completion mismatch {provider}')
        util = F(row['compute_capacity_time_utilization'])
        idle = F(row['compute_capacity_time_idle_fraction'])
        require(-1e-12 <= util <= 1.0 + 1e-9, f'Provider utilization invalid {provider}')
        _same_float(idle, 1.0-util, f'Provider idle fraction mismatch {provider}', 1e-12)
        bprov=[battery_map[n.node] for n in env.nodes if n.provider==provider]
        _same_float(row['minimum_battery_margin_wh'], min(F(x['minimum_reserve_margin_wh']) for x in bprov), f'Provider battery minimum mismatch {provider}', ENERGY_TOL)
        for key in ('compute_energy_wh','tx_energy_wh','rx_energy_wh'):
            _same_float(row[key], sum(F(x[key]) for x in bprov), f'Provider energy mismatch {provider}:{key}', ENERGY_TOL)

    node_map = {I(r['node']): r for r in node_rows}
    require(set(node_map) == set(range(len(env.nodes))), 'Node summary ID set mismatch')
    for node in env.nodes:
        row=node_map[node.node]
        require(I(row['provider']) == node.provider, f'Node provider mismatch {node.node}')
        _same_float(row['compute_gflops'], node.compute_gflops, f'Node compute capacity mismatch {node.node}', 1e-12)
        busy=F(row['compute_busy_s']); require(busy >= -TOL and busy <= final_s+TOL, f'Node busy time invalid {node.node}')
        _same_float(row['compute_utilization'], busy/max(final_s,1e-30), f'Node utilization mismatch {node.node}', 1e-12)
        require(F(row['compute_wait_mean_s']) >= -TOL and F(row['queue_time_weighted_mean']) >= -TOL, f'Negative node queue/wait metric {node.node}')
        require(0 <= I(row['queue_time_weighted_p95']) <= I(row['queue_max']), f'Invalid node queue p95/max {node.node}')
        require(F(row['queue_time_weighted_mean']) <= I(row['queue_max']) + TOL, f'Node queue mean exceeds max {node.node}')
        b=battery_map[node.node]
        for key in ('final_energy_wh','minimum_energy_wh','minimum_reserve_margin_wh','compute_energy_wh','tx_energy_wh','rx_energy_wh','background_energy_wh','solar_energy_wh'):
            _same_float(row[key], b[key], f'Node/battery compact mismatch {node.node}:{key}', ENERGY_TOL)

    link_map = {I(r['link_id']): r for r in link_rows}
    require(set(link_map) == set(range(len(env.links))), 'Link summary ID set mismatch')
    for link in env.links:
        row=link_map[link.link_id]
        require(I(row['u']) == link.u and I(row['v']) == link.v, f'Link endpoints mismatch {link.link_id}')
        _same_float(row['bandwidth_mbps'], link.bandwidth_mbps, f'Link bandwidth mismatch {link.link_id}', 1e-12)
        busy=F(row['busy_s']); require(busy >= -TOL and busy <= final_s+TOL, f'Link busy time invalid {link.link_id}')
        _same_float(row['utilization'], busy/max(final_s,1e-30), f'Link utilization mismatch {link.link_id}', 1e-12)
        require(F(row['serialized_bytes']) >= -TOL and F(row['wait_mean_s']) >= -TOL and F(row['queue_time_weighted_mean']) >= -TOL, f'Negative link compact metric {link.link_id}')
        require(0 <= I(row['queue_time_weighted_p95']) <= I(row['queue_max']), f'Invalid link queue p95/max {link.link_id}')
        require(F(row['queue_time_weighted_mean']) <= I(row['queue_max']) + TOL, f'Link queue mean exceeds max {link.link_id}')
        expected_bytes = busy * link.bandwidth_mbps * 1_000_000.0 / 8.0
        _same_float(row['serialized_bytes'], expected_bytes, f'Link serialized-byte accounting mismatch {link.link_id}', max(TOL, abs(expected_bytes) * 1e-12))

    # Reconcile provider and paper aggregates against independently retained
    # node/link/battery/request tables. These checks catch corruption of a
    # compact aggregate even when the high-volume source stream is omitted.
    for provider, prow in provider_map.items():
        provider_nodes = [node_map[n.node] for n in env.nodes if n.provider == provider]
        denom = sum(F(r['compute_gflops']) * final_s for r in provider_nodes)
        used = sum(F(r['compute_gflops']) * F(r['compute_busy_s']) for r in provider_nodes)
        expected_util = used / denom if denom else 0.0
        _same_float(prow['compute_capacity_time_utilization'], expected_util, f'Provider utilization reconstruction mismatch {provider}', 1e-12)
        active_margins = [F(battery_map[n.node]['minimum_active_reserve_margin_wh']) for n in env.nodes if n.provider == provider and battery_map[n.node]['minimum_active_reserve_margin_wh'] != '']
        if active_margins:
            _same_float(prow['minimum_active_battery_margin_wh'], min(active_margins), f'Provider active battery minimum mismatch {provider}', ENERGY_TOL)
        else:
            require(prow['minimum_active_battery_margin_wh'] == '', f'Unexpected provider active battery minimum {provider}')

    compute_count = sum(I(r['compute_activity_count']) for r in node_rows)
    compute_wait_total = sum(F(r['compute_wait_mean_s']) * I(r['compute_activity_count']) for r in node_rows)
    link_count = sum(I(r['activity_count']) for r in link_rows)
    link_wait_total = sum(F(r['wait_mean_s']) * I(r['activity_count']) for r in link_rows)
    _same_float(paper['compute_wait_mean_s'], compute_wait_total / max(1, compute_count), 'Paper compute wait mismatch', 1e-12)
    _same_float(paper['link_wait_mean_s'], link_wait_total / max(1, link_count), 'Paper link wait mismatch', 1e-12)
    require(I(paper['max_compute_queue']) == max((I(r['queue_max']) for r in node_rows), default=0), 'Paper compute queue max not derivable from node summaries')
    require(I(paper['max_link_queue']) == max((I(r['queue_max']) for r in link_rows), default=0), 'Paper link queue max not derivable from link summaries')
    active_margins = [F(r['minimum_active_reserve_margin_wh']) for r in battery if r['minimum_active_reserve_margin_wh'] != '']
    expected_active_margin = min(active_margins) if active_margins else ''
    if expected_active_margin == '':
        require(paper['minimum_active_battery_margin_wh'] == '', 'Unexpected paper active battery minimum')
    else:
        _same_float(paper['minimum_active_battery_margin_wh'], expected_active_margin, 'Paper active battery minimum mismatch', ENERGY_TOL)

    att = json.loads((path / 'COMPACT_EVIDENCE_ATTESTATION.json').read_text(encoding='utf-8'))
    require(att['evidence_mode'] == 'compact', 'Compact attestation mode mismatch')
    require(att['durable_streams'] == ['battery','requests'], 'Compact durable-stream set mismatch')
    require(att['digest_only_streams'] == [], 'Compact digest-only stream set must be empty')
    require(att['unpersisted_unhashed_streams'] == sorted(high_volume), 'Compact unpersisted/unhashed stream set mismatch')
    require(att['stream_digests'] == summary['stream_digests'], 'Compact attestation digest mismatch')
    require(summary.get('stream_digest_scope') == 'durable_streams_only', 'Compact stream digest scope mismatch')
    require(summary.get('unpersisted_unhashed_streams') == sorted(high_volume), 'Compact summary omitted-stream declaration mismatch')
    require(I(summary.get('digest_only_row_count', -1)) == 0, 'Compact mode must not report digest-only rows')
    require(I(summary.get('unpersisted_unhashed_row_count', -1)) == sum(I(summary['stream_row_counts'][name]) for name in high_volume), 'Compact omitted-row count mismatch')
    require(att['stream_row_counts'] == summary['stream_row_counts'], 'Compact attestation count mismatch')
    require(att['stream_durable_bytes'] == summary['stream_compressed_bytes'], 'Compact attestation byte mismatch')
    require(att['paper_summary_sha256'] == summary['paper_summary_sha256'], 'Compact paper attestation mismatch')
    aggregate_paths = {
        'provider_summary': path / 'provider_summary.csv.gz',
        'node_summary': path / 'node_summary.csv.gz',
        'link_summary': path / 'link_summary.csv.gz',
    }
    aggregate_digests = {name: gzip_csv_stream_sha256(p) for name, p in aggregate_paths.items()}
    aggregate_bytes = {name: p.stat().st_size for name, p in aggregate_paths.items()}
    require(att.get('aggregate_stream_digests') == aggregate_digests, 'Compact aggregate-stream attestation digest mismatch')
    require(att.get('aggregate_stream_durable_bytes') == aggregate_bytes, 'Compact aggregate-stream attestation byte mismatch')
    require(summary.get('aggregate_stream_digests') == aggregate_digests, 'Summary aggregate-stream digest mismatch')
    require(summary.get('aggregate_stream_durable_bytes') == aggregate_bytes, 'Summary aggregate-stream byte mismatch')

    require(I(summary['request_count']) == len(requests), 'Summary request count mismatch')
    require(I(summary['completed_requests']) == completed and I(summary['failed_requests']) == len(requests)-completed, 'Summary completion count mismatch')
    _same_float(summary['completion_rate'], completed/max(1,len(requests)), 'Summary completion rate mismatch', 1e-12)
    require(I(summary['terminal_kv_bytes']) == 0, 'Summary KV leak')
    require(I(summary['max_kv_used_bytes']) >= 0, 'Invalid summary KV maximum')
    _same_float(summary['minimum_battery_margin_wh'], min_margin, 'Summary battery margin mismatch', ENERGY_TOL)
    require(I(summary['nodes_below_reserve_count']) == sum(F(r['minimum_reserve_margin_wh']) < 0.0 for r in battery), 'Summary below-reserve count mismatch')
    if expected_active_margin == '':
        require(summary['minimum_active_battery_margin_wh'] == '', 'Unexpected summary active battery minimum')
    else:
        _same_float(summary['minimum_active_battery_margin_wh'], expected_active_margin, 'Summary active battery minimum mismatch', ENERGY_TOL)
    if policy == 'provider_local_fifo':
        require(I(summary['cross_provider_branch_count']) == 0, 'Provider-local compact summary contains remote branches')

    return {
        'summary': summary,
        'requests': {'requests_checked': len(requests), 'completed': completed, 'failed': len(requests)-completed},
        'battery': {'nodes_checked': len(battery), 'minimum_margin_wh': min_margin},
        'compact_aggregates': {
            'provider_rows_checked': len(provider_rows), 'node_rows_checked': len(node_rows),
            'link_rows_checked': len(link_rows), 'paper_summary_checked': True,
        },
        'validator': {
            'architecture': 'compact_no_sqlite_sufficient_statistics_validation',
            'database_peak_bytes': 0,
            'stream_row_counts': summary['stream_row_counts'],
            'stream_compressed_bytes': summary['stream_compressed_bytes'],
        },
    }

def _validate_policy(path, cfg, env, templates, arrivals, metadata, final_s, scratch_root=None) -> dict[str, Any]:
    started = _time.monotonic()
    policy = pathlib.Path(path).name
    require(policy in SUPPORTED_POLICIES, f'Unknown policy directory: {policy}')
    summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
    require(summary['policy'] == policy, 'Policy summary/directory mismatch')
    db = _DiskStreams(path, scratch_root=scratch_root)
    try:
        for name in _STREAM_FIELDS:
            db.ingest(name)
        db.create_indexes()
        digests = {name: item['semantic_sha256'] for name, item in db.stats.items()}
        counts = {name: item['row_count'] for name, item in db.stats.items()}
        compressed_bytes = {name: item['compressed_bytes'] for name, item in db.stats.items()}
        require(summary['stream_digests'] == digests, 'Stream digest mismatch')
        require(summary.get('stream_row_counts') == counts, 'Stream row-count summary mismatch')
        require(summary.get('stream_compressed_bytes') == compressed_bytes, 'Compressed stream byte-count mismatch')
        semantic_source = {
            key: summary[key]
            for key in sorted(summary)
            if key not in (
                'semantic_digest',
                'peak_rss_kib',
                'simulation_elapsed_wall_s',
                'terminal_job_spool_peak_rows',
                'terminal_job_spool_peak_bytes',
                'compact_terminal_job_reorder_peak_memory_bytes',
            )
        }
        require(summary['semantic_digest'] == sha256_json(semantic_source), 'Semantic digest mismatch')
        for key, value in metadata.items():
            require(summary.get(key) == value, f'Policy metadata mismatch {policy}:{key}')
        require(summary['resource_discipline'] == 'strict_nonpreemptive_fifo', 'Resource discipline changed')
        require(summary['future_resource_reservations'] is False and summary['rerouting_after_dispatch'] is False, 'Future scheduling/rerouting reintroduced')
        require(summary['information_model'] == 'provider_private_state_remote_compact_quotes', 'Information model changed')
        require(summary['battery_admission_rule'] == 'compositional_latest_active_finish_reserve_guard' and summary['idle_below_reserve_allowed'] is True, 'Battery semantics changed')
        require(summary.get('active_minimum_evidence_rule') == 'durable_active_interval_boundary_exact_energy_hysteretic_time_1e-9_wh', 'Active-minimum evidence semantics changed')
        _same_float(summary['battery_admission_guard_wh'], cfg.raw['battery']['operation_admission_guard_wh'], 'Battery admission guard mismatch', 1e-15)
        _same_float(summary['battery_runtime_energy_tolerance_wh'], cfg.raw['battery']['runtime_energy_tolerance_wh'], 'Battery runtime tolerance mismatch', 1e-15)
        _same_float(summary['battery_crossing_time_tolerance_s'], cfg.raw['battery']['crossing_time_tolerance_s'], 'Battery crossing-time tolerance mismatch', 1e-15)
        require(summary['first_below_reserve_definition'] == 'linear_interpolated_exact_reserve_crossing', 'Battery reserve-crossing definition changed')
        require(summary['deadline_start_rule'] == 'service_and_propagation_must_finish_by_request_deadline', 'Deadline semantics changed')
        require(summary['evidence_architecture'] == 'incremental_gzip_semantic_hash_bounded_live_state', 'Evidence architecture mismatch')
        require(summary['terminal_job_ordering_spool'] == 'temporary_sqlite_sequence_index', 'Terminal-job ordering spool mismatch')
        require(I(summary['peak_rss_kib']) > 0, 'Invalid isolated policy peak RSS diagnostic')
        require(F(summary['simulation_elapsed_wall_s']) >= 0, 'Invalid policy elapsed-time diagnostic')
        require(I(summary['terminal_job_spool_peak_rows']) >= 0 and I(summary['terminal_job_spool_peak_bytes']) >= 0, 'Invalid spool diagnostics')

        # Global foreign-key/anti-join checks ensure that per-request replay cannot
        # silently ignore orphan scientific rows.
        for table in ('transactions', 'decisions', 'activities', 'jobs'):
            orphan = db.connection.execute(
                f'SELECT t.request_id FROM {table} t LEFT JOIN requests r ON t.request_id=r.request_id WHERE r.request_id IS NULL LIMIT 1'
            ).fetchone()
            require(orphan is None, f'{table} contains a row for an unknown request')

        request_map, request_result = _db_requests(db, cfg, env, templates, arrivals)
        queue_result = _db_queues(db)
        job_result = _db_jobs(db, env)
        lineage_result = _db_lineage(db, cfg, env, templates, request_map, policy)
        require(lineage_result['transactions_checked'] == counts['transactions'], 'Not all transactions were reconstructed')
        require(lineage_result['decisions_checked'] == counts['decisions'], 'Not all decisions were reconstructed')
        require(lineage_result['activities_checked'] == counts['activities'], 'Not all activities were reconstructed')
        battery_result = _db_battery(db, cfg, env, final_s)
        max_kv = _db_max_kv(db, request_map)
        completed = sum(row['status'] == 'completed' for row in request_map.values())
        require(I(summary['request_count']) == counts['requests'], 'Summary request count mismatch')
        require(I(summary['completed_requests']) == completed and I(summary['failed_requests']) == counts['requests'] - completed, 'Summary completion counts mismatch')
        _same_float(summary['completion_rate'], completed / max(1, counts['requests']), 'Summary completion rate mismatch', 1e-12)
        require(I(summary['transaction_count']) == counts['transactions'] and I(summary['activity_count']) == counts['activities'] and I(summary['job_count']) == counts['jobs'], 'Summary stream counts mismatch')
        require(I(summary['queue_event_count']) == counts['queue_events'] and I(summary['decision_count']) == counts['decisions'], 'Summary extended counts mismatch')
        cross = I(db.scalar('SELECT COUNT(*) FROM decisions WHERE CAST(selected_provider AS INTEGER)!=CAST(home_provider AS INTEGER)'))
        require(I(summary['cross_provider_branch_count']) == cross, 'Summary cross-provider mismatch')
        if policy == 'provider_local_fifo':
            require(cross == 0, 'Provider-local policy contains cross-provider decisions')
            require(I(db.scalar("SELECT COUNT(*) FROM decisions WHERE quote_id!='' OR quote_ingress_node!='' OR quote_time_s!=''")) == 0, 'Provider-local policy contains remote quote fields')
        require(I(summary['max_compute_queue']) == queue_result['max_compute_queue'] and I(summary['max_link_queue']) == queue_result['max_link_queue'], 'Summary queue maxima mismatch')
        require(I(summary['max_kv_used_bytes']) == max_kv, 'Summary KV maximum mismatch')
        _same_float(summary['minimum_battery_margin_wh'], battery_result['minimum_margin_wh'], 'Summary battery margin mismatch', ENERGY_TOL)
        if battery_result['minimum_active_margin_wh'] == '':
            require(summary['minimum_active_battery_margin_wh'] == '', 'Unexpected active battery margin')
        else:
            _same_float(summary['minimum_active_battery_margin_wh'], battery_result['minimum_active_margin_wh'], 'Summary active battery margin mismatch', ENERGY_TOL)
        require(I(summary['nodes_below_reserve_count']) == battery_result['nodes_below_reserve_count'], 'Summary below-reserve count mismatch')
        require(I(summary['terminal_kv_bytes']) == 0, 'Summary KV leak')
        require(_json_normalize(summary['controller_assignments']) == _json_normalize(env.controllers), 'Summary controller mismatch')
        return {
            'summary': summary,
            'requests': request_result,
            'queues': queue_result,
            'jobs': job_result,
            'lineage': lineage_result,
            'battery': battery_result,
            'max_kv_used_bytes': max_kv,
            'validator': {
                'architecture': 'stream_to_temporary_sqlite_indexed_bounded_memory',
                'database_peak_bytes': db.peak_database_bytes,
                'elapsed_wall_s': _time.monotonic() - started,
                'stream_row_counts': counts,
                'stream_compressed_bytes': compressed_bytes,
            },
        }
    finally:
        db.close()


def _resolve_trace(directory: pathlib.Path, metadata: dict[str, Any], trace_override: str | pathlib.Path | None) -> pathlib.Path:
    candidates: list[pathlib.Path] = []
    if trace_override is not None:
        candidates.append(pathlib.Path(trace_override).resolve())
    stored = pathlib.Path(str(metadata['trace_file']))
    if stored.is_absolute():
        candidates.append(stored)
    else:
        candidates.extend((directory / stored, directory / 'trace' / stored.name, directory.parent / 'trace' / stored.name))
    for candidate in candidates:
        if candidate.is_file() and sha256_file(candidate) == metadata['trace_sha256']:
            return candidate.resolve()
    raise RuntimeError('Trace unavailable or SHA-256 mismatch; supply --trace-override for external-by-hash traces')


def validate_condition(condition_dir, output_report=None, trace_override=None, scratch_root=None):
    directory = pathlib.Path(condition_dir).resolve()
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    require(metadata['release_id'] == RELEASE_ID, 'Release ID mismatch')
    cfg = load_config(directory / 'config.json')
    require(cfg.digest == metadata['config_digest'], 'Config digest mismatch')
    require(metadata['profile'] == cfg.profile, 'Profile metadata mismatch')
    require(metadata['common_random_namespace'] == cfg.common_random_namespace, 'Common-random namespace mismatch')
    require(F(metadata['arrival_horizon_s']) == cfg.arrival_horizon_s and F(metadata['final_horizon_s']) == cfg.safety_horizon_s, 'Horizon metadata mismatch')
    require(I(metadata['provider_count']) == cfg.provider_count, 'Provider count mismatch')
    require(metadata.get('policy_process_isolation') is True, 'Policy runs were not isolated in separate processes')
    env = build_environment(cfg, I(metadata['seed']))
    for key, value in (
        ('resource_hash', env.resource_hash),
        ('physical_resource_hash', env.physical_resource_hash),
        ('compute_resource_hash', env.compute_resource_hash),
        ('link_resource_hash', env.link_resource_hash),
        ('battery_resource_hash', env.battery_resource_hash),
        ('provider_membership_hash', env.provider_membership_hash),
        ('placement_hash', env.placement_hash),
        ('controller_hash', env.controller_hash),
    ):
        require(metadata[key] == value, f'{key} mismatch')
    require(I(metadata['node_count']) == len(env.nodes), 'Node count mismatch')
    require(metadata['provider_by_node'] == [node.provider for node in env.nodes], 'Provider membership metadata mismatch')
    require(_json_normalize(metadata['controller_assignment']) == _json_normalize(env.controllers), 'Controller assignment mismatch')
    expected_bandwidth_classification = 'geometric_intra_plane_vs_inter_plane' if cfg.raw['topology']['mode'] == 'ring_planes' else 'explicit_link_configuration'
    require(metadata['bandwidth_classification'] == expected_bandwidth_classification, 'Bandwidth classification metadata mismatch')
    require(metadata.get('battery_admission_rule') == 'compositional_latest_active_finish_reserve_guard', 'Battery admission semantic mismatch')
    require(metadata.get('active_minimum_evidence_rule') == 'durable_active_interval_boundary_exact_energy_hysteretic_time_1e-9_wh', 'Active-minimum evidence semantic mismatch')
    require(metadata.get('scenario', {}) == cfg.raw.get('scenario', {}), 'Scenario metadata mismatch')

    trace = _resolve_trace(directory, metadata, trace_override)
    templates, profile = load_trace_file(trace, strict_full_layer=True)
    compatibility = validate_trace_compatibility(cfg, templates, profile)
    require(compatibility == metadata['trace_compatibility'], 'Trace/config compatibility record mismatch')

    def profile_without_location(value):
        return {key: item for key, item in value.items() if key != 'trace_file'}

    require(profile_without_location(metadata['trace_profile']) == profile_without_location(profile), 'Metadata trace profile mismatch')
    require(profile_without_location(json.loads((directory / 'trace_audit.json').read_text(encoding='utf-8'))) == profile_without_location(profile), 'Trace audit mismatch')
    require(json.loads((directory / 'static_memory.json').read_text(encoding='utf-8')) == static_memory_rows(cfg, env), 'Static memory mismatch')
    expected_resources = _json_normalize({
        'nodes': [node.__dict__ for node in env.nodes],
        'links': [link.__dict__ for link in env.links],
        'placement': env.placement,
        'controllers': env.controllers,
    })
    require(json.loads((directory / 'resource_tables.json').read_text(encoding='utf-8')) == expected_resources, 'Resource table mismatch')

    arrival_rows = read_gzip_csv_rows(directory / 'arrivals.csv.gz')
    require(len(arrival_rows) == I(metadata['request_count']), 'Arrival count mismatch')
    require(canonical_row_stream_sha256(arrival_rows) == metadata['arrival_stream_digest'], 'Arrival digest mismatch')
    all_expected_arrivals = filter_arrival_stream(
        generate_max_arrival_stream(cfg, I(metadata['seed']), len(templates), len(env.nodes)),
        F(metadata['rate_rpm']),
        F(cfg.raw['experiment']['max_rate_rpm']),
    )
    all_expected_arrivals = apply_arrival_source_scenario(cfg, I(metadata['seed']), env, all_expected_arrivals)
    expected_arrivals = all_expected_arrivals
    if metadata.get('max_requests') is not None:
        requested = I(metadata['max_requests'])
        require(len(all_expected_arrivals) >= requested, f'Insufficient generated arrivals for requested prefix: generated={len(all_expected_arrivals)} requested={requested}')
        expected_arrivals = all_expected_arrivals[:requested]
        require(len(expected_arrivals) == requested, 'Requested arrival prefix length mismatch')
    expected_rows = [{key: str(value) for key, value in row.__dict__.items()} for row in expected_arrivals]
    require(arrival_rows == expected_rows, 'Arrival stream deterministic mismatch')

    policy_names = tuple(metadata.get('policies', LEGACY_POLICIES))
    require(policy_names and len(set(policy_names)) == len(policy_names), 'Invalid metadata policy set')
    require(all(policy in SUPPORTED_POLICIES for policy in policy_names), 'Unsupported metadata policy')
    require(list(policy_names) == list(cfg.raw['experiment'].get('policies', LEGACY_POLICIES)), 'Config/metadata policy-set mismatch')
    evidence_mode = metadata.get('evidence_mode', 'full')
    require(evidence_mode in ('full', 'compact'), f'Unsupported condition evidence mode: {evidence_mode}')
    validator = _validate_compact_policy if evidence_mode == 'compact' else _validate_policy
    policies = {
        policy: (
            validator(directory / policy, cfg, env, templates, expected_arrivals, metadata, cfg.safety_horizon_s)
            if evidence_mode == 'compact'
            else validator(directory / policy, cfg, env, templates, expected_arrivals, metadata, cfg.safety_horizon_s, scratch_root=scratch_root)
        )
        for policy in policy_names
    }
    condition_summary = json.loads((directory / 'condition_summary.json').read_text(encoding='utf-8'))
    require(condition_summary == {policy: policies[policy]['summary'] for policy in policy_names}, 'Condition summary mismatch')
    reference_policy = policy_names[0]
    for policy in policy_names[1:]:
        for key in (
            'config_digest', 'resource_hash', 'physical_resource_hash', 'provider_membership_hash',
            'arrival_stream_digest', 'trace_sha256', 'seed', 'rate_rpm', 'request_count', 'max_requests',
        ):
            require(policies[reference_policy]['summary'][key] == policies[policy]['summary'][key], f'Policy fairness mismatch {policy}:{key}')
    if cfg.provider_count == 1:
        for policy in policy_names[1:]:
            require(
                policies[reference_policy]['summary']['stream_digests'] == policies[policy]['summary']['stream_digests'],
                f'One-provider scientific streams must be identical: {policy}',
            )
            for key in (
                'request_count', 'completed_requests', 'failed_requests', 'completion_rate', 'transaction_count',
                'activity_count', 'job_count', 'queue_event_count', 'decision_count', 'cross_provider_branch_count',
                'max_compute_queue', 'max_link_queue', 'max_kv_used_bytes', 'minimum_battery_margin_wh',
                'minimum_active_battery_margin_wh', 'nodes_below_reserve_count', 'terminal_kv_bytes',
            ):
                require(policies[reference_policy]['summary'][key] == policies[policy]['summary'][key], f'One-provider equivalence mismatch {policy}:{key}')

    if output_report:
        report_path = pathlib.Path(output_report).resolve()
        condition_reference = _os.path.relpath(directory, report_path.parent)
    else:
        report_path = None
        condition_reference = '.'
    report = {
        'status': 'passed',
        'condition_dir': condition_reference,
        'condition_dir_reference_base': 'validation_report_parent' if report_path else 'caller_supplied_condition_dir',
        'metadata': metadata,
        'policies': policies,
        'validated_scientific_fields': ([
            'deterministic input/resource/arrival binding',
            'compact request lifecycle fields and deadlines',
            'battery summary consistency and physical non-depletion',
            'paper/provider/node/link sufficient-statistic accounting',
            'row-count consistency for omitted high-volume streams (no event replay or stream hashes)',
            'absence of persisted high-volume streams',
        ] if evidence_mode == 'compact' else [
            'request lifecycle and deadlines',
            'exact top-2 transaction and branch lineage',
            'provider-local and federated policy semantics',
            'job/activity one-to-one referential integrity',
            'strict FIFO queue replay',
            'compute/link timing and physical paths',
            'battery and energy reconstruction',
            'KV reservation/release reconstruction',
            'stream semantic hashes, row counts, and compressed byte counts',
            'resource, provider membership, controller, placement, trace, and arrival reconstruction',
            'condition and policy summary scientific fields',
        ]),
        'validation_architecture': ('compact_no_sqlite_sufficient_statistics_validation' if evidence_mode == 'compact' else 'stream_to_temporary_sqlite_indexed_bounded_memory'),
        'non_reconstructed_diagnostics': (
            [
                'transaction/decision/activity/job/queue streams are count-only and are neither persisted nor hashed in compact mode',
                'event-level FIFO/path/battery reconstruction remains release-gated by full/audit regression mode',
                'policy peak_rss_kib',
                'policy simulation_elapsed_wall_s',
            ]
            if evidence_mode == 'compact'
            else [
                'policy peak_rss_kib (process-isolated but externally measured value is not reconstructed from scientific streams)',
                'policy simulation_elapsed_wall_s',
                'terminal_job_spool_peak_rows',
                'terminal_job_spool_peak_bytes',
                'validator elapsed_wall_s and temporary database peak bytes',
            ]
        ),
    }
    if report_path:
        atomic_write_json(report_path, report)
        report_path.with_name('CONDITION_VALIDATION_COMPLETE').write_text('complete\n', encoding='utf-8')
    return report
