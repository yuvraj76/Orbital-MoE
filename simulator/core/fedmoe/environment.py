from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, replace
from typing import Iterable

from .common import require, sha256_json, stable_int_seed
from .config import StudyConfig


@dataclass(frozen=True)
class NodeSpec:
    node: int
    provider: int
    compute_gflops: float
    compute_power_w: float
    memory_capacity_bytes: int
    battery_capacity_wh: float
    initial_soc: float
    solar_power_w: float
    sunlight_phase_s: float


@dataclass(frozen=True)
class LinkSpec:
    link_id: int
    u: int
    v: int
    kind: str
    bandwidth_mbps: float
    propagation_s: float

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.u, self.v), max(self.u, self.v))


@dataclass(frozen=True)
class EnvironmentSpec:
    seed: int
    config_digest: str
    nodes: tuple[NodeSpec, ...]
    links: tuple[LinkSpec, ...]
    placement: dict[str, tuple[int, ...]]
    controllers: dict[int, int]
    resource_hash: str
    physical_resource_hash: str
    compute_resource_hash: str
    link_resource_hash: str
    battery_resource_hash: str
    provider_membership_hash: str
    placement_hash: str
    controller_hash: str

    def node(self, node_id: int) -> NodeSpec:
        return self.nodes[node_id]

    @property
    def provider_count(self) -> int:
        return 1 + max(node.provider for node in self.nodes)


@dataclass(frozen=True)
class ArrivalRecord:
    max_stream_index: int
    arrival_s: float
    retain_mark: float
    source_node: int
    template_index: int


class Network:
    def __init__(self, links: Iterable[LinkSpec], node_count: int):
        self.links = tuple(links)
        self.node_count = node_count
        self.by_key = {link.key: link for link in self.links}
        self.by_id = {link.link_id: link for link in self.links}
        self.adj: dict[int, list[tuple[int, LinkSpec]]] = {node: [] for node in range(node_count)}
        for link in self.links:
            require(link.u in self.adj and link.v in self.adj, "Invalid link endpoint")
            self.adj[link.u].append((link.v, link))
            self.adj[link.v].append((link.u, link))
        for rows in self.adj.values():
            rows.sort(key=lambda item: item[0])
        self.cache: dict[tuple[object, ...], tuple[int, ...]] = {}

    def shortest_path(
        self,
        source: int,
        target: int,
        payload_bytes: int,
        allowed_nodes: set[int] | None = None,
    ) -> tuple[int, ...]:
        key = (source, target, int(payload_bytes), None if allowed_nodes is None else tuple(sorted(allowed_nodes)))
        if key in self.cache:
            return self.cache[key]
        if source == target:
            return (source,)
        if allowed_nodes is not None:
            require(source in allowed_nodes and target in allowed_nodes, "Path endpoint outside provider")
        dist = {source: 0.0}
        parent: dict[int, int] = {}
        heap = [(0.0, source)]
        while heap:
            value, node = heapq.heappop(heap)
            if value != dist.get(node):
                continue
            if node == target:
                break
            for nxt, link in self.adj[node]:
                if allowed_nodes is not None and nxt not in allowed_nodes:
                    continue
                cost = payload_bytes * 8 / (link.bandwidth_mbps * 1e6) + link.propagation_s
                candidate = value + cost
                old = dist.get(nxt, math.inf)
                if candidate < old - 1e-15 or (abs(candidate - old) <= 1e-15 and node < parent.get(nxt, 10**9)):
                    dist[nxt] = candidate
                    parent[nxt] = node
                    heapq.heappush(heap, (candidate, nxt))
        require(target in parent, f"No path {source}->{target}")
        path = [target]
        while path[-1] != source:
            path.append(parent[path[-1]])
        result = tuple(reversed(path))
        self.cache[key] = result
        return result

    def path_links(self, path: tuple[int, ...]) -> tuple[LinkSpec, ...]:
        return tuple(self.by_key[(min(left, right), max(left, right))] for left, right in zip(path, path[1:]))


def _topology(cfg: StudyConfig, seed: int) -> tuple[list[int], list[LinkSpec]]:
    topology = cfg.raw["topology"]
    # The provider-count sweep intentionally keeps physical link samples fixed.
    rng = random.Random(stable_int_seed("links", seed, cfg.common_random_namespace))
    propagation = float(topology.get("propagation_s", 0.003))
    bandwidth_multiplier = float(cfg.raw.get("scenario", {}).get("bandwidth_multiplier", 1.0))
    links: list[LinkSpec] = []
    if topology["mode"] == "explicit":
        assignment = list(topology["provider_by_node"])
        for index, row in enumerate(topology["links"]):
            u, v = row["u"], row["v"]
            kind = str(row.get("kind", "explicit"))
            if "bandwidth_mbps" in row:
                bandwidth = float(row["bandwidth_mbps"]) * bandwidth_multiplier
            else:
                low, high = map(float, row.get("bandwidth_range_mbps", topology.get("bandwidth_range_mbps", [400, 600])))
                bandwidth = rng.uniform(low, high) * bandwidth_multiplier
            links.append(LinkSpec(index, u, v, kind, bandwidth, float(row.get("propagation_s", propagation))))
    else:
        planes = topology["num_planes"]
        satellites = topology["satellites_per_plane"]
        by_plane = list(topology["provider_by_plane"])
        assignment = [by_plane[node // satellites] for node in range(planes * satellites)]
        edges: dict[tuple[int, int], tuple[str, float]] = {}
        intra_low, intra_high = map(float, topology["intra_plane_bandwidth_mbps"])
        inter_low, inter_high = map(float, topology["inter_plane_bandwidth_mbps"])
        for plane in range(planes):
            for satellite in range(satellites):
                u = plane * satellites + satellite
                v = plane * satellites + (satellite + 1) % satellites
                edges[(min(u, v), max(u, v))] = ("intra_plane", rng.uniform(intra_low, intra_high) * bandwidth_multiplier)
        for plane in range(planes):
            next_plane = (plane + 1) % planes
            for satellite in range(satellites):
                u = plane * satellites + satellite
                v = next_plane * satellites + satellite
                edges[(min(u, v), max(u, v))] = ("inter_plane", rng.uniform(inter_low, inter_high) * bandwidth_multiplier)
        links = [
            LinkSpec(index, endpoints[0], endpoints[1], values[0], values[1], propagation)
            for index, (endpoints, values) in enumerate(sorted(edges.items()))
        ]
    require(len(set(link.key for link in links)) == len(links), "Duplicate links")
    network = Network(links, len(assignment))
    require(all(network.adj[node] for node in network.adj), "Isolated node")
    network.shortest_path(0, len(assignment) - 1, 1)
    return assignment, links


def provider_nodes(env: EnvironmentSpec, provider: int) -> tuple[int, ...]:
    return tuple(node.node for node in env.nodes if node.provider == provider)


def boundary_links(env: EnvironmentSpec, left: int, right: int) -> tuple[LinkSpec, ...]:
    return tuple(
        link
        for link in env.links
        if {env.node(link.u).provider, env.node(link.v).provider} == {left, right}
    )


def _hop_distances(network: Network, source: int, allowed: set[int]) -> dict[int, int]:
    distances = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for nxt, _ in network.adj[node]:
            if nxt not in allowed or nxt in distances:
                continue
            distances[nxt] = distances[node] + 1
            queue.append(nxt)
    require(set(distances) == allowed, "Provider subgraph is disconnected")
    return distances


def _controllers(network: Network, assignment: list[int], provider_count: int) -> dict[int, int]:
    result: dict[int, int] = {}
    for provider in range(provider_count):
        nodes = [node for node, owner in enumerate(assignment) if owner == provider]
        require(nodes, f"Provider {provider} has no nodes")
        allowed = set(nodes)
        candidates = []
        for candidate in nodes:
            total_hops = sum(_hop_distances(network, candidate, allowed).values())
            candidates.append((total_hops, candidate))
        result[provider] = min(candidates)[1]
    return result


def build_environment(cfg: StudyConfig, seed: int) -> EnvironmentSpec:
    assignment, links = _topology(cfg, seed)
    node_count = len(assignment)
    compute = cfg.raw["compute"]
    compute_rng = random.Random(stable_int_seed("compute", seed, cfg.common_random_namespace))
    heterogeneity = compute["heterogeneity"]
    capacities = [
        float(compute["nominal_gflops"])
        * (
            compute_rng.uniform(float(heterogeneity["low_multiplier"]), float(heterogeneity["high_multiplier"]))
            if heterogeneity.get("enabled", True)
            else 1.0
        )
        for _ in range(node_count)
    ]
    battery = cfg.raw["battery"]
    battery_rng = random.Random(stable_int_seed("battery", seed, cfg.common_random_namespace))
    capacity_low, capacity_high = map(float, battery["capacity_wh"])
    soc_low, soc_high = map(float, battery["initial_soc"])
    solar_low, solar_high = map(float, battery["solar_power_w"])
    orbit = float(battery["orbit_period_s"])
    nodes = tuple(
        NodeSpec(
            node=node,
            provider=assignment[node],
            compute_gflops=capacities[node],
            compute_power_w=float(compute["active_power_w"]),
            memory_capacity_bytes=cfg.raw["memory"]["capacity_bytes"],
            battery_capacity_wh=battery_rng.uniform(capacity_low, capacity_high),
            initial_soc=battery_rng.uniform(soc_low, soc_high),
            solar_power_w=battery_rng.uniform(solar_low, solar_high),
            sunlight_phase_s=battery_rng.uniform(0, orbit),
        )
        for node in range(node_count)
    )
    energy_scenario = cfg.raw.get("scenario", {}).get("energy_imbalance")
    if energy_scenario is not None:
        constrained_provider = int(energy_scenario["provider"])
        multiplier = float(energy_scenario["initial_usable_energy_multiplier"])
        reserve_fraction = float(battery["reserve_fraction"])
        # 100% is an exact identity so the nominal C endpoint is physically
        # byte-paired with the baseline rather than merely numerically close.
        if multiplier != 1.0:
            nodes = tuple(
                replace(
                    node,
                    initial_soc=reserve_fraction + multiplier * (node.initial_soc - reserve_fraction),
                ) if node.provider == constrained_provider else node
                for node in nodes
            )
    network = Network(links, node_count)
    controllers = _controllers(network, assignment, cfg.provider_count)
    nodes_by_provider = {
        provider: [node for node, owner in enumerate(assignment) if owner == provider]
        for provider in range(cfg.provider_count)
    }
    provider_partition_hash = sha256_json({"assignment": assignment, "provider_count": cfg.provider_count})
    for provider in nodes_by_provider:
        random.Random(stable_int_seed("placement", seed, provider, provider_partition_hash)).shuffle(nodes_by_provider[provider])
    placement: dict[str, tuple[int, ...]] = {}
    layers = cfg.raw["model"]["layers"]
    experts = cfg.raw["model"]["experts_per_layer"]
    for layer in range(layers):
        for expert in range(experts):
            identity_index = layer * experts + expert
            placement[f"L{layer}E{expert}"] = tuple(
                nodes_by_provider[provider][(identity_index + 3 * provider) % len(nodes_by_provider[provider])]
                for provider in range(cfg.provider_count)
            )

    compute_rows = [
        {
            "node": node.node,
            "compute_gflops": node.compute_gflops,
            "compute_power_w": node.compute_power_w,
            "memory_capacity_bytes": node.memory_capacity_bytes,
        }
        for node in nodes
    ]
    battery_rows = [
        {
            "node": node.node,
            "battery_capacity_wh": node.battery_capacity_wh,
            "initial_soc": node.initial_soc,
            "solar_power_w": node.solar_power_w,
            "sunlight_phase_s": node.sunlight_phase_s,
        }
        for node in nodes
    ]
    hashes = {
        "compute": sha256_json(compute_rows),
        "links": sha256_json([link.__dict__ for link in links]),
        "battery": sha256_json(battery_rows),
        "provider_membership": sha256_json(assignment),
        "placement": sha256_json(placement),
        "controllers": sha256_json(controllers),
    }
    physical_resource_hash = sha256_json({key: hashes[key] for key in ("compute", "links", "battery")})
    resource_hash = sha256_json(
        {
            "physical_resource_hash": physical_resource_hash,
            "provider_membership": hashes["provider_membership"],
            "placement": hashes["placement"],
            "controllers": hashes["controllers"],
        }
    )
    environment = EnvironmentSpec(
        seed=seed,
        config_digest=cfg.digest,
        nodes=nodes,
        links=tuple(links),
        placement=placement,
        controllers=controllers,
        resource_hash=resource_hash,
        physical_resource_hash=physical_resource_hash,
        compute_resource_hash=hashes["compute"],
        link_resource_hash=hashes["links"],
        battery_resource_hash=hashes["battery"],
        provider_membership_hash=hashes["provider_membership"],
        placement_hash=hashes["placement"],
        controller_hash=hashes["controllers"],
    )
    infeasible = [row for row in static_memory_rows(cfg, environment) if not row["static_memory_feasible"]]
    require(not infeasible, f"Static model placement exceeds memory on nodes {[row['node'] for row in infeasible[:10]]}")
    return environment


def static_memory_rows(cfg: StudyConfig, env: EnvironmentSpec) -> list[dict[str, object]]:
    counts = [0] * len(env.nodes)
    for replicas in env.placement.values():
        for node in replicas:
            counts[node] += 1
    common = cfg.raw["model"]["common_weight_bytes"]
    expert = cfg.raw["model"]["expert_weight_bytes"]
    rows: list[dict[str, object]] = []
    for node in env.nodes:
        static = common + counts[node.node] * expert
        rows.append(
            {
                "node": node.node,
                "provider": node.provider,
                "expert_replica_count": counts[node.node],
                "static_model_bytes": static,
                "memory_capacity_bytes": node.memory_capacity_bytes,
                "static_headroom_bytes": node.memory_capacity_bytes - static,
                "static_memory_feasible": int(static <= node.memory_capacity_bytes),
            }
        )
    return rows


def generate_max_arrival_stream(cfg: StudyConfig, seed: int, template_count: int, node_count: int) -> list[ArrivalRecord]:
    experiment = cfg.raw["experiment"]
    max_rate = float(experiment["max_rate_rpm"])
    horizon = float(experiment["arrival_horizon_s"])
    rng = random.Random(stable_int_seed("arrivals", seed, cfg.common_random_namespace))
    time_s = 0.0
    rows: list[ArrivalRecord] = []
    while True:
        time_s += rng.expovariate(max_rate / 60.0)
        if time_s >= horizon:
            break
        rows.append(
            ArrivalRecord(
                max_stream_index=len(rows),
                arrival_s=time_s,
                retain_mark=rng.random(),
                source_node=rng.randrange(node_count),
                template_index=rng.randrange(template_count),
            )
        )
    return rows


def filter_arrival_stream(rows: Iterable[ArrivalRecord], rate: float, max_rate: float) -> list[ArrivalRecord]:
    require(0 < rate <= max_rate, "Invalid rate")
    threshold = rate / max_rate
    return [row for row in rows if row.retain_mark <= threshold]


def apply_arrival_source_scenario(
    cfg: StudyConfig,
    seed: int,
    env: EnvironmentSpec,
    rows: Iterable[ArrivalRecord],
) -> list[ArrivalRecord]:
    """Apply only the configured provider-origin distribution to an existing arrival stream.

    Arrival times, thinning marks, and trace-template choices are unchanged.  The
    source override uses an independent deterministic RNG so bandwidth/energy
    sweeps remain exactly paired with the same arrivals.  A balanced share is an
    identity transform with the same source-node realizations.
    """
    values = list(rows)
    demand = cfg.raw.get("scenario", {}).get("provider_demand")
    if demand is None:
        return values
    provider_count = cfg.provider_count
    hotspot = int(demand["hotspot_provider"])
    share = float(demand["hotspot_share"])
    if abs(share - 1.0 / provider_count) <= 1e-15:
        return values
    nodes_by_provider = {provider: provider_nodes(env, provider) for provider in range(provider_count)}
    other_share = (1.0 - share) / (provider_count - 1)
    weights = [share if provider == hotspot else other_share for provider in range(provider_count)]
    rng = random.Random(stable_int_seed("arrival_provider_demand", seed, cfg.common_random_namespace, provider_count, hotspot, share))
    result: list[ArrivalRecord] = []
    for row in values:
        mark = rng.random()
        cumulative = 0.0
        selected = provider_count - 1
        for provider, weight in enumerate(weights):
            cumulative += weight
            if mark < cumulative:
                selected = provider
                break
        local_nodes = nodes_by_provider[selected]
        source = local_nodes[rng.randrange(len(local_nodes))]
        result.append(replace(row, source_node=source))
    return result
