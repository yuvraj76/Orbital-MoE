from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any

from .common import CASE_STUDY_POLICIES, SUPPORTED_POLICIES, require, sha256_json
from .quota import DEFAULT_INFORMATION, DEFAULT_QUOTA

SUPPORTED_PROFILES = {
    "small_oracle",
    "small_full_layer_compatibility",
    "iridium_66_provider_sweep",
}
PRODUCTION_PROVIDER_PLANE_MAPS: dict[int, list[int]] = {
    1: [0, 0, 0, 0, 0, 0],
    2: [0, 0, 0, 1, 1, 1],
    3: [0, 0, 1, 1, 2, 2],
    6: [0, 1, 2, 3, 4, 5],
}


@dataclass(frozen=True)
class StudyConfig:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.raw["name"])

    @property
    def profile(self) -> str:
        return str(self.raw["profile"])

    @property
    def provider_count(self) -> int:
        return strict_integer(self.raw["providers"]["count"], "providers.count", minimum=1)

    @property
    def arrival_horizon_s(self) -> float:
        return float(self.raw["experiment"]["arrival_horizon_s"])

    @property
    def deadline_s(self) -> float:
        return float(self.raw["experiment"]["deadline_s"])

    @property
    def safety_horizon_s(self) -> float:
        return self.arrival_horizon_s + self.deadline_s

    @property
    def common_random_namespace(self) -> str:
        return str(self.raw["experiment"]["common_random_namespace"])

    @property
    def digest(self) -> str:
        return sha256_json(self.raw)


@dataclass(frozen=True)
class StudySuite:
    path: pathlib.Path
    raw: dict[str, Any]
    configs: tuple[pathlib.Path, ...]

    @property
    def provider_counts(self) -> tuple[int, ...]:
        return tuple(strict_integer(value, "suite.provider_counts[]", minimum=1) for value in self.raw["provider_counts"])

    @property
    def digest(self) -> str:
        return sha256_json(self.raw)

    @property
    def worker_count(self) -> int:
        return strict_integer(self.raw.get("worker_count", 4), "suite.worker_count", minimum=1)

    @property
    def scaling_request_counts(self) -> tuple[int, ...]:
        return tuple(strict_integer(value, "suite.scaling_request_counts[]", minimum=1) for value in self.raw["scaling_request_counts"])

    @property
    def preflight_rates_rpm(self) -> tuple[float, ...]:
        return tuple(_finite(value, "suite.preflight_rates_rpm[]") for value in self.raw["preflight_rates_rpm"])


def strict_integer(value: Any, name: str, minimum: int | None = None, maximum: int | None = None) -> int:
    require(not isinstance(value, bool), f"{name} must be an integer, not boolean")
    require(isinstance(value, int), f"{name} must be an integer")
    result = value
    if minimum is not None:
        require(result >= minimum, f"{name} must be >= {minimum}")
    if maximum is not None:
        require(result <= maximum, f"{name} must be <= {maximum}")
    return result


def _finite(value: Any, name: str) -> float:
    require(not isinstance(value, bool), f"{name} must be numeric, not boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be numeric") from exc
    require(math.isfinite(result), f"{name} must be finite")
    return result


def _positive_range(value: Any, name: str, *, lower_inclusive: float | None = None) -> tuple[float, float]:
    require(isinstance(value, list) and len(value) == 2, f"{name} must be [low, high]")
    low, high = _finite(value[0], f"{name}.low"), _finite(value[1], f"{name}.high")
    if lower_inclusive is None:
        require(low > 0, f"{name}.low must be positive")
    else:
        require(low >= lower_inclusive, f"{name}.low is below its allowed minimum")
    require(high >= low, f"{name} must satisfy high >= low")
    return low, high


def _connected(nodes: set[int], edges: list[tuple[int, int]]) -> bool:
    if not nodes:
        return False
    adjacency = {node: set() for node in nodes}
    for u, v in edges:
        if u in nodes and v in nodes:
            adjacency[u].add(v)
            adjacency[v].add(u)
    seen: set[int] = set()
    stack = [min(nodes)]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(adjacency[node] - seen)
    return seen == nodes


def load_config(path: str | pathlib.Path) -> StudyConfig:
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    require(isinstance(raw, dict), "Configuration root must be an object")
    cfg = StudyConfig(raw)
    validate_config(cfg)
    return cfg


def load_suite(path: str | pathlib.Path) -> StudySuite:
    suite_path = pathlib.Path(path).resolve()
    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    require(isinstance(raw, dict), "Study suite root must be an object")
    require(raw.get("profile") == "iridium_66_provider_sweep", "Unsupported study suite profile")
    provider_counts = raw.get("provider_counts")
    require(isinstance(provider_counts, list), "suite.provider_counts must be a list")
    parsed_counts = [strict_integer(value, "suite.provider_counts[]", minimum=1) for value in provider_counts]
    require(parsed_counts == [1, 2, 3, 6], "The validated production sweep must use provider counts [1,2,3,6]")
    config_values = raw.get("configs")
    require(isinstance(config_values, list) and len(config_values) == len(parsed_counts), "suite.configs must contain one config per provider count")
    configs = tuple((suite_path.parent / str(value)).resolve() for value in config_values)
    loaded = [load_config(path_item) for path_item in configs]
    require([item.provider_count for item in loaded] == parsed_counts, "Suite config/provider-count order mismatch")
    namespaces = {item.common_random_namespace for item in loaded}
    require(len(namespaces) == 1, "Provider sweep configs must share one common-random namespace")
    base_experiment = {
        key: loaded[0].raw["experiment"][key]
        for key in ("arrival_horizon_s", "deadline_s", "max_rate_rpm", "rates_rpm", "seeds", "common_random_namespace")
    }
    for item in loaded[1:]:
        require(
            {key: item.raw["experiment"][key] for key in base_experiment} == base_experiment,
            "Provider sweep configs must use identical experiment settings",
        )
        for section in ("compute", "battery", "memory", "model"):
            require(item.raw[section] == loaded[0].raw[section], f"Provider sweep {section} settings must be identical")
        topology_without_partition = {key: value for key, value in item.raw["topology"].items() if key != "provider_by_plane"}
        reference_topology = {key: value for key, value in loaded[0].raw["topology"].items() if key != "provider_by_plane"}
        require(topology_without_partition == reference_topology, "Provider sweep physical topology settings must be identical")
    scaling = raw.get("scaling_request_counts")
    require(isinstance(scaling, list) and scaling, "suite.scaling_request_counts must be nonempty")
    parsed_scaling = [strict_integer(value, "suite.scaling_request_counts[]", minimum=1) for value in scaling]
    require(parsed_scaling == [1, 4, 8, 16, 32], "The validated scaling ladder must be [1,4,8,16,32]")
    rates = raw.get("preflight_rates_rpm")
    require(isinstance(rates, list) and rates, "suite.preflight_rates_rpm must be nonempty")
    parsed_rates = [_finite(value, "suite.preflight_rates_rpm[]") for value in rates]
    require(parsed_rates == [0.5, 1.0, 8.0, 10.0, 12.0], "The validated preflight rates must be [0.5,1.0,8.0,10.0,12.0] rpm")
    require(raw.get("baseline_preflight_rates_rpm") == [0.5, 1.0], "Baseline preflight rates mismatch")
    require(raw.get("stress_preflight_rates_rpm") == [8.0, 10.0, 12.0], "Stress preflight rates mismatch")
    require(strict_integer(raw.get("production_allocation_count"), "suite.production_allocation_count") == 4, "Production uses four allocations")
    require(strict_integer(raw.get("physical_lanes_per_allocation"), "suite.physical_lanes_per_allocation") == 4, "Production uses four physical-core lanes per allocation")
    require(strict_integer(raw.get("production_lane_count"), "suite.production_lane_count") == 16, "Production uses sixteen physical-core lanes")
    maximum = float(loaded[0].raw["experiment"]["max_rate_rpm"])
    require(all(0 < value <= maximum for value in parsed_rates), "Preflight rates must lie in (0,max_rate]")
    require(strict_integer(raw.get("worker_count", 4), "suite.worker_count", minimum=1) == 4, "The validated production matrix uses exactly four allocations")
    return StudySuite(suite_path, raw, configs)


def validate_config(cfg: StudyConfig) -> None:
    raw = cfg.raw
    for section in ("name", "profile", "topology", "providers", "compute", "battery", "memory", "model", "experiment"):
        require(section in raw, f"Missing config section {section}")

    require(cfg.name.strip() != "", "Configuration name must be nonempty")
    require(cfg.profile in SUPPORTED_PROFILES, f"Unsupported validated profile: {cfg.profile}")
    provider_count = cfg.provider_count

    providers = raw["providers"]
    require(isinstance(providers, dict), "providers must be an object")
    require(providers.get("controller_selection") == "unweighted_hop_medoid", "Controller selection must be unweighted_hop_medoid")
    require(providers.get("remote_information") == "compact_service_quote", "Remote information must be compact_service_quote")
    require(providers.get("cooperation_scope") == "physical_boundary_peers", "Cooperation scope must be physical_boundary_peers")
    require(_finite(providers.get("control_delay_s", 0.0), "providers.control_delay_s") == 0.0, "Control delay is abstracted and must be zero")
    require(_finite(providers.get("control_energy_j", 0.0), "providers.control_energy_j") == 0.0, "Control energy is abstracted and must be zero")

    topology = raw["topology"]
    require(isinstance(topology, dict), "topology must be an object")
    mode = topology.get("mode")
    require(mode in ("explicit", "ring_planes"), "Unsupported topology mode")
    default_propagation = _finite(topology.get("propagation_s", 0.003), "topology.propagation_s")
    require(default_propagation >= 0, "Propagation delay must be nonnegative")

    assignment: list[int]
    edges: list[tuple[int, int]] = []
    if mode == "explicit":
        require(cfg.profile in {"small_oracle", "small_full_layer_compatibility"}, "Explicit topology is supported only for small validation profiles")
        assignment_raw = topology.get("provider_by_node")
        require(isinstance(assignment_raw, list) and 2 <= len(assignment_raw) <= 8, "Small explicit topology requires 2-8 nodes")
        assignment = [strict_integer(value, "topology.provider_by_node[]", minimum=0, maximum=provider_count - 1) for value in assignment_raw]
        links = topology.get("links")
        require(isinstance(links, list) and links, "Explicit topology requires links")
        seen_edges: set[tuple[int, int]] = set()
        for index, row in enumerate(links):
            require(isinstance(row, dict), f"topology.links[{index}] must be an object")
            u = strict_integer(row.get("u"), f"topology.links[{index}].u", minimum=0, maximum=len(assignment) - 1)
            v = strict_integer(row.get("v"), f"topology.links[{index}].v", minimum=0, maximum=len(assignment) - 1)
            require(u != v, f"Self-link at index {index}")
            key = (min(u, v), max(u, v))
            require(key not in seen_edges, f"Duplicate physical link {key}")
            seen_edges.add(key)
            edges.append((u, v))
            if "bandwidth_mbps" in row:
                require(_finite(row["bandwidth_mbps"], f"topology.links[{index}].bandwidth_mbps") > 0, f"Link bandwidth must be positive at index {index}")
            else:
                _positive_range(row.get("bandwidth_range_mbps", topology.get("bandwidth_range_mbps")), f"topology.links[{index}].bandwidth_range_mbps")
            propagation = _finite(row.get("propagation_s", default_propagation), f"topology.links[{index}].propagation_s")
            require(propagation >= 0, f"Link propagation must be nonnegative at index {index}")
    else:
        require(cfg.profile == "iridium_66_provider_sweep", "Ring-plane topology is supported only for the 66-satellite production profile")
        planes = strict_integer(topology.get("num_planes"), "topology.num_planes", minimum=2)
        satellites = strict_integer(topology.get("satellites_per_plane"), "topology.satellites_per_plane", minimum=2)
        require((planes, satellites) == (6, 11), "Validated production topology must be 6 planes x 11 satellites")
        require(provider_count in PRODUCTION_PROVIDER_PLANE_MAPS, "Validated production provider count must be one of 1,2,3,6")
        by_plane_raw = topology.get("provider_by_plane")
        require(isinstance(by_plane_raw, list) and len(by_plane_raw) == planes, "Invalid provider_by_plane")
        by_plane = [strict_integer(value, "topology.provider_by_plane[]", minimum=0, maximum=provider_count - 1) for value in by_plane_raw]
        require(by_plane == PRODUCTION_PROVIDER_PLANE_MAPS[provider_count], "Production provider partition must use the validated balanced contiguous mapping")
        _positive_range(topology["intra_plane_bandwidth_mbps"], "topology.intra_plane_bandwidth_mbps")
        _positive_range(topology["inter_plane_bandwidth_mbps"], "topology.inter_plane_bandwidth_mbps")
        assignment = [by_plane[plane] for plane in range(planes) for _ in range(satellites)]
        edge_set: set[tuple[int, int]] = set()
        for plane in range(planes):
            for sat in range(satellites):
                u = plane * satellites + sat
                edge_set.add((min(u, plane * satellites + (sat + 1) % satellites), max(u, plane * satellites + (sat + 1) % satellites)))
                v = ((plane + 1) % planes) * satellites + sat
                edge_set.add((min(u, v), max(u, v)))
        edges = sorted(edge_set)

    require(set(assignment) == set(range(provider_count)), "Every configured provider must own at least one satellite")
    all_nodes = set(range(len(assignment)))
    require(_connected(all_nodes, edges), "Physical topology must be connected")
    for provider in range(provider_count):
        local_nodes = {node for node, owner in enumerate(assignment) if owner == provider}
        require(_connected(local_nodes, edges), f"Provider {provider} induced subgraph must be connected")
    provider_graph_edges = {
        tuple(sorted((assignment[u], assignment[v])))
        for u, v in edges
        if assignment[u] != assignment[v]
    }
    require(_connected(set(range(provider_count)), list(provider_graph_edges)) if provider_count > 1 else True, "Provider boundary graph must be connected")

    compute = raw["compute"]
    require(_finite(compute["nominal_gflops"], "compute.nominal_gflops") > 0, "Nominal compute capacity must be positive")
    require(_finite(compute["active_power_w"], "compute.active_power_w") >= 0, "Compute power must be nonnegative")
    heterogeneity = compute["heterogeneity"]
    require(isinstance(heterogeneity.get("enabled"), bool), "compute.heterogeneity.enabled must be boolean")
    low = _finite(heterogeneity["low_multiplier"], "compute.heterogeneity.low_multiplier")
    high = _finite(heterogeneity["high_multiplier"], "compute.heterogeneity.high_multiplier")
    require(0 < low <= high, "Invalid compute heterogeneity range")

    battery = raw["battery"]
    _positive_range(battery["capacity_wh"], "battery.capacity_wh")
    initial_low, initial_high = _positive_range(battery["initial_soc"], "battery.initial_soc", lower_inclusive=0.0)
    reserve = _finite(battery["reserve_fraction"], "battery.reserve_fraction")
    require(0 < reserve < 1, "Invalid reserve fraction")
    require(reserve <= initial_low <= initial_high <= 1, "Initial SoC must lie in [reserve_fraction, 1]")
    _positive_range(battery["solar_power_w"], "battery.solar_power_w", lower_inclusive=0.0)
    for key in ("background_power_w", "tx_power_w", "rx_power_w"):
        require(_finite(battery[key], f"battery.{key}") >= 0, f"battery.{key} must be nonnegative")
    require(_finite(battery.get("recheck_s", 1.0), "battery.recheck_s") > 0, "Battery recheck interval must be positive")
    admission_guard = _finite(battery.get("operation_admission_guard_wh"), "battery.operation_admission_guard_wh")
    runtime_tolerance = _finite(battery.get("runtime_energy_tolerance_wh"), "battery.runtime_energy_tolerance_wh")
    crossing_time_tolerance = _finite(battery.get("crossing_time_tolerance_s"), "battery.crossing_time_tolerance_s")
    require(admission_guard > 0, "Battery operation-admission guard must be positive")
    require(runtime_tolerance > 0, "Battery runtime energy tolerance must be positive")
    require(crossing_time_tolerance > 0, "Battery crossing-time tolerance must be positive")
    require(admission_guard >= 10 * runtime_tolerance, "Battery admission guard must be at least ten times the runtime tolerance")
    require(admission_guard <= min(battery["capacity_wh"]) * 1e-4, "Battery admission guard is too large relative to capacity")
    eclipse = _finite(battery["eclipse_fraction"], "battery.eclipse_fraction")
    require(0 <= eclipse < 1, "Invalid eclipse fraction")
    require(_finite(battery["orbit_period_s"], "battery.orbit_period_s") > 0, "Invalid orbit period")

    memory = raw["memory"]
    strict_integer(memory["capacity_bytes"], "memory.capacity_bytes", minimum=1)
    strict_integer(memory["kv_bytes_per_context_token"], "memory.kv_bytes_per_context_token", minimum=0)

    model = raw["model"]
    layers = strict_integer(model["layers"], "model.layers", minimum=1)
    experts = strict_integer(model["experts_per_layer"], "model.experts_per_layer", minimum=2)
    require(strict_integer(model["top_k"], "model.top_k", minimum=1) == 2, "Exact top-2 is required")
    strict_integer(model["common_weight_bytes"], "model.common_weight_bytes", minimum=0)
    strict_integer(model["expert_weight_bytes"], "model.expert_weight_bytes", minimum=0)
    if cfg.profile == "iridium_66_provider_sweep":
        require(strict_integer(model.get("expert_weight_storage_bits"), "model.expert_weight_storage_bits", minimum=1) == 4, "The provider sweep assumes 4-bit weights; expert_weight_bytes separately specifies the assumed resident-memory allocation")
    if cfg.profile in {"small_full_layer_compatibility", "iridium_66_provider_sweep"}:
        require((layers, experts) == (32, 8), "Full-layer profiles require 32 layers and 8 experts per layer")
    else:
        require(layers <= 2 and experts == 2, "small_oracle profile supports 1-2 layers and exactly 2 experts")

    experiment = raw["experiment"]
    horizon = _finite(experiment["arrival_horizon_s"], "experiment.arrival_horizon_s")
    deadline = _finite(experiment["deadline_s"], "experiment.deadline_s")
    require(horizon > 0 and deadline > 0, "Invalid experiment horizons")
    require(math.isfinite(horizon + deadline), "Combined experiment horizon must be finite")
    namespace = experiment.get("common_random_namespace")
    require(isinstance(namespace, str) and namespace.strip(), "experiment.common_random_namespace must be a nonempty string")
    max_rate = _finite(experiment["max_rate_rpm"], "experiment.max_rate_rpm")
    require(max_rate > 0, "Maximum request rate must be positive")
    rates = experiment["rates_rpm"]
    require(isinstance(rates, list) and rates, "Experiment rates must be nonempty")
    parsed_rates = [_finite(value, "experiment.rates_rpm[]") for value in rates]
    require(all(0 < value <= max_rate for value in parsed_rates), "Experiment rates must lie in (0, max_rate]")
    require(len(set(parsed_rates)) == len(parsed_rates), "Experiment rates must be unique")
    seeds = experiment["seeds"]
    require(isinstance(seeds, list) and seeds, "Experiment seeds must be nonempty")
    parsed_seeds = [strict_integer(value, "experiment.seeds[]", minimum=0) for value in seeds]
    require(len(set(parsed_seeds)) == len(parsed_seeds), "Experiment seeds must be unique")

    policies = experiment.get("policies")
    if policies is not None:
        require(isinstance(policies, list) and policies, "experiment.policies must be a nonempty list")
        require(len(set(policies)) == len(policies), "experiment.policies must be unique")
        require(all(policy in SUPPORTED_POLICIES for policy in policies), "experiment.policies contains an unsupported policy")
        if cfg.profile == "iridium_66_provider_sweep" and raw.get("scenario") is not None and 'revision' not in raw:
            require(tuple(policies) == CASE_STUDY_POLICIES, "Case-study scenario configs must use the four canonical policies")

    revision = raw.get('revision', {})
    require(isinstance(revision, dict), 'revision must be an object')
    quota_raw = revision.get('quota', {})
    information_raw = revision.get('information', {})
    require(isinstance(quota_raw, dict), 'revision.quota must be an object')
    require(isinstance(information_raw, dict), 'revision.information must be an object')
    require(set(quota_raw) <= set(DEFAULT_QUOTA), 'Unknown revision.quota field')
    require(set(information_raw) <= set(DEFAULT_INFORMATION), 'Unknown revision.information field')
    quota = {**DEFAULT_QUOTA, **quota_raw}
    information = {**DEFAULT_INFORMATION, **information_raw}
    fraction = _finite(quota['foreign_compute_fraction'], 'revision.quota.foreign_compute_fraction')
    require(0 <= fraction <= 1, 'Foreign compute fraction must lie in [0,1]')
    require(_finite(quota['burst_window_s'], 'revision.quota.burst_window_s') > 0, 'Quota burst window must be positive')
    require(_finite(quota['local_backlog_limit_s'], 'revision.quota.local_backlog_limit_s') >= 0, 'Local backlog limit must be nonnegative')
    guard = _finite(quota['foreign_energy_guard_fraction'], 'revision.quota.foreign_energy_guard_fraction')
    require(0 <= guard < 1 - reserve, 'Foreign energy guard must leave a feasible reserve fraction')
    refresh = _finite(information['cache_refresh_s'], 'revision.information.cache_refresh_s')
    ttl = _finite(information['quote_ttl_s'], 'revision.information.quote_ttl_s')
    require(refresh >= 0 and ttl >= 0, 'Quote refresh and lifetime must be nonnegative')
    require(refresh == 0 or ttl > 0, 'Cached information requires a positive quote lifetime')
    require(_finite(information['control_round_trip_s'], 'revision.information.control_round_trip_s') >= 0, 'Control delay must be nonnegative')
    strict_integer(information['control_message_bytes'], 'revision.information.control_message_bytes', minimum=0)

    scenario = raw.get("scenario", {})
    require(isinstance(scenario, dict), "scenario must be an object")
    bandwidth_multiplier = _finite(scenario.get("bandwidth_multiplier", 1.0), "scenario.bandwidth_multiplier")
    require(bandwidth_multiplier > 0, "scenario.bandwidth_multiplier must be positive")

    demand = scenario.get("provider_demand")
    if demand is not None:
        require(isinstance(demand, dict), "scenario.provider_demand must be an object")
        require(cfg.provider_count > 1, "Provider-demand skew requires more than one provider")
        strict_integer(demand.get("hotspot_provider"), "scenario.provider_demand.hotspot_provider", minimum=0, maximum=cfg.provider_count - 1)
        hotspot_share = _finite(demand.get("hotspot_share"), "scenario.provider_demand.hotspot_share")
        require(1.0 / cfg.provider_count <= hotspot_share <= 1.0, "Hotspot share must lie in [balanced_share,1]")

    energy = scenario.get("energy_imbalance")
    if energy is not None:
        require(isinstance(energy, dict), "scenario.energy_imbalance must be an object")
        strict_integer(energy.get("provider"), "scenario.energy_imbalance.provider", minimum=0, maximum=cfg.provider_count - 1)
        usable = _finite(energy.get("initial_usable_energy_multiplier"), "scenario.energy_imbalance.initial_usable_energy_multiplier")
        require(0.0 <= usable <= 1.0, "Initial usable-energy multiplier must lie in [0,1]")
