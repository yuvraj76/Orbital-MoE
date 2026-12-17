from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, replace
from typing import Protocol

from .common import require, sha256_json
from .environment import EnvironmentSpec, LinkSpec, Network, NodeSpec, boundary_links, provider_nodes
from .quota import ForeignWorkBudget


class Estimator(Protocol):
    now: float

    def estimate_compute_finish(self, node: int, workload_flops: float, ready_s: float) -> float: ...

    def estimate_path_finish(self, path: tuple[int, ...], payload_bytes: int, ready_s: float) -> float: ...

    def estimate_operation_battery(self, node: int, start_s: float, duration_s: float, power_w: float) -> bool: ...

    def estimate_foreign_operation_battery(self, node: int, start_s: float, duration_s: float, power_w: float, guard_fraction: float) -> bool: ...

    def local_home_backlog_s(self, node: int, provider: int) -> float: ...


@dataclass(frozen=True)
class ProviderPrivateSpec:
    """State physically available to one provider controller.

    It contains no remote node, remote internal link, remote battery, or remote queue data.
    The simulation kernel owns the global EnvironmentSpec separately.
    """

    provider: int
    controller_node: int
    nodes: tuple[NodeSpec, ...]
    internal_links: tuple[LinkSpec, ...]
    placement: dict[str, tuple[int, ...]]

    @property
    def node_ids(self) -> tuple[int, ...]:
        return tuple(node.node for node in self.nodes)

    def node(self, node_id: int) -> NodeSpec:
        for node in self.nodes:
            if node.node == node_id:
                return node
        raise RuntimeError(f"Provider {self.provider} attempted remote node-state access: {node_id}")


class LocalProviderView:
    """Capability-limited dynamic view of only one provider's queues and batteries."""

    def __init__(self, estimator: Estimator, local_nodes: set[int], provider: int):
        self._estimator = estimator
        self._nodes = frozenset(local_nodes)
        self.provider = provider

    @property
    def now(self) -> float:
        return self._estimator.now

    def estimate_compute_finish(self, node: int, workload_flops: float, ready_s: float) -> float:
        require(node in self._nodes, "Controller attempted remote compute-state access")
        return self._estimator.estimate_compute_finish(node, workload_flops, ready_s)

    def estimate_path_finish(self, path: tuple[int, ...], payload_bytes: int, ready_s: float) -> float:
        require(path and all(node in self._nodes for node in path), "Controller attempted remote path-state access")
        return self._estimator.estimate_path_finish(path, payload_bytes, ready_s)

    def estimate_operation_battery(self, node: int, start_s: float, duration_s: float, power_w: float) -> bool:
        require(node in self._nodes, "Controller attempted remote battery-state access")
        return self._estimator.estimate_operation_battery(node, start_s, duration_s, power_w)

    def estimate_foreign_operation_battery(self, node: int, start_s: float, duration_s: float, power_w: float, guard_fraction: float) -> bool:
        require(node in self._nodes, "Controller attempted remote battery-state access")
        return self._estimator.estimate_foreign_operation_battery(node, start_s, duration_s, power_w, guard_fraction)

    def home_backlog_s(self, node: int) -> float:
        require(node in self._nodes, "Controller attempted remote home-backlog access")
        return self._estimator.local_home_backlog_s(node, self.provider)


@dataclass(frozen=True)
class RemoteProviderQuote:
    quote_id: str
    provider: int
    ingress_node: int
    expert_identity: str
    estimated_internal_delay_s: float
    battery_feasible: bool
    quote_time_s: float

    def public_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class InternalAssignment:
    quote_id: str
    provider: int
    ingress_node: int
    target_node: int
    forward_path: tuple[int, ...]
    return_path: tuple[int, ...]
    expert_identity: str


@dataclass(frozen=True)
class ProviderChoice:
    provider: int
    target_node: int | None
    quote: RemoteProviderQuote | None
    estimated_finish_s: float
    battery_feasible: bool
    local_forward_path: tuple[int, ...] | None = None
    local_return_path: tuple[int, ...] | None = None
    home_path_to_gateway: tuple[int, ...] | None = None
    home_gateway: int | None = None
    remote_ingress: int | None = None


class ProviderController:
    """Autonomous provider controller holding only provider-private static state."""

    def __init__(self, private: ProviderPrivateSpec, global_node_count: int, quota_settings: dict | None = None, information_settings: dict | None = None):
        self.provider = private.provider
        self.controller_node = private.controller_node
        self.nodes = private.node_ids
        self.node_set = frozenset(self.nodes)
        self.node_specs = {node.node: node for node in private.nodes}
        self.network = Network(private.internal_links, global_node_count)
        self.assignments: dict[str, InternalAssignment] = {}
        self._quote_counter = 0
        self.replicas = {identity: tuple(replicas) for identity, replicas in private.placement.items()}
        self.quota_settings = quota_settings
        self.information_settings = information_settings
        self.admission_stats = Counter()
        self.quote_cache: OrderedDict[tuple, tuple[RemoteProviderQuote, InternalAssignment]] = OrderedDict()
        self.foreign_budget = None if quota_settings is None else ForeignWorkBudget(
            sum(node.compute_gflops * 1e9 for node in private.nodes),
            float(quota_settings['foreign_compute_fraction']),
            float(quota_settings['burst_window_s']),
        )

    def local_view(self, estimator: Estimator) -> LocalProviderView:
        return LocalProviderView(estimator, set(self.node_set), self.provider)

    def _node(self, node_id: int) -> NodeSpec:
        require(node_id in self.node_specs, "Controller attempted remote node-state access")
        return self.node_specs[node_id]

    def select_local(
        self,
        state: LocalProviderView,
        source: int,
        identity: str,
        payload: int,
        workload: float,
        ready: float,
    ) -> ProviderChoice | None:
        require(source in self.node_set, "Local selection source outside provider")
        rows = []
        for target in self.replicas.get(identity, ()):
            path = self.network.shortest_path(source, target, payload, set(self.node_set))
            arrival = state.estimate_path_finish(path, payload, ready)
            finish_compute = state.estimate_compute_finish(target, workload, arrival)
            finish = state.estimate_path_finish(tuple(reversed(path)), payload, finish_compute)
            node = self._node(target)
            duration = workload / (node.compute_gflops * 1e9)
            start_estimate = max(arrival, finish_compute - duration)
            safe = state.estimate_operation_battery(target, start_estimate, duration, node.compute_power_w)
            rows.append((not safe, finish, target, path, safe))
        if not rows:
            return None
        _, finish, target, path, safe = min(rows)
        return ProviderChoice(
            provider=self.provider,
            target_node=target,
            quote=None,
            estimated_finish_s=finish,
            battery_feasible=safe,
            local_forward_path=path,
            local_return_path=tuple(reversed(path)),
        )

    def quote(
        self,
        state: LocalProviderView,
        ingress: int,
        identity: str,
        payload: int,
        workload: float,
        expected_ingress: float,
        requesting_provider: int | None = None,
    ) -> RemoteProviderQuote | None:
        require(ingress in self.node_set, "Ingress outside provider")
        # A quote delivered to one peer is not free information at another.
        # The controller stores broker-side templates for logically per-peer
        # caches; creating a new consumption handle is simulation bookkeeping.
        cache_key = (requesting_provider, ingress, identity, payload, workload)
        if self.information_settings is not None:
            refresh = float(self.information_settings['cache_refresh_s'])
            ttl = float(self.information_settings['quote_ttl_s'])
            # Insertion order is sample-generation order (cache hits do not
            # move entries).  Expiry is therefore amortized O(1), and nominal
            # fresh-information runs do not retain a cache at all.
            while self.quote_cache:
                first_key = next(iter(self.quote_cache))
                if state.now - self.quote_cache[first_key][0].quote_time_s < ttl - 1e-10:
                    break
                self.quote_cache.popitem(last=False)
                self.admission_stats['expired_cached_quotes'] += 1
            cached = self.quote_cache.get(cache_key)
            if cached is not None and refresh > 0:
                sample, assignment = cached
                age = state.now - sample.quote_time_s
                require(age >= -1e-10, 'Quote cache time moved backwards')
                if age >= ttl - 1e-10:
                    self.admission_stats['expired_cached_quotes'] += 1
                elif age < refresh - 1e-10:
                    # A cached advertisement is reusable; its consumption handle
                    # is not.  Clone a private assignment for every invocation.
                    quote_id = self._new_quote_id(ingress, identity, state.now, sample.estimated_internal_delay_s)
                    self.assignments[quote_id] = replace(assignment, quote_id=quote_id)
                    self.admission_stats['cached_quote_uses'] += 1
                    self.admission_stats['stale_cached_quote_uses'] += int(age > 1e-10)
                    self.admission_stats['cached_quote_age_sum_s'] += max(0.0, age)
                    self.admission_stats['maximum_cached_quote_age_s'] = max(self.admission_stats['maximum_cached_quote_age_s'], age)
                    return replace(sample, quote_id=quote_id)
            self.admission_stats['fresh_quote_queries'] += 1
        rows = []
        for target in self.replicas.get(identity, ()):
            path = self.network.shortest_path(ingress, target, payload, set(self.node_set))
            arrival = state.estimate_path_finish(path, payload, expected_ingress)
            finish_compute = state.estimate_compute_finish(target, workload, arrival)
            finish = state.estimate_path_finish(tuple(reversed(path)), payload, finish_compute)
            node = self._node(target)
            duration = workload / (node.compute_gflops * 1e9)
            start_estimate = max(arrival, finish_compute - duration)
            safe = state.estimate_operation_battery(target, start_estimate, duration, node.compute_power_w)
            rows.append((not safe, finish, target, path, safe))
        if not rows:
            return None
        _, finish, target, path, safe = min(rows)
        quote_id = self._new_quote_id(ingress, identity, state.now, finish)
        require(quote_id not in self.assignments, "Remote quote ID collision")
        self.assignments[quote_id] = InternalAssignment(
            quote_id=quote_id,
            provider=self.provider,
            ingress_node=ingress,
            target_node=target,
            forward_path=path,
            return_path=tuple(reversed(path)),
            expert_identity=identity,
        )
        quote = RemoteProviderQuote(
            quote_id=quote_id,
            provider=self.provider,
            ingress_node=ingress,
            expert_identity=identity,
            estimated_internal_delay_s=finish - expected_ingress,
            battery_feasible=safe,
            quote_time_s=state.now,
        )
        if self.information_settings is not None and float(self.information_settings['cache_refresh_s']) > 0:
            self.quote_cache.pop(cache_key, None)
            self.quote_cache[cache_key] = (quote, self.assignments[quote_id])
        return quote

    def _new_quote_id(self, ingress: int, identity: str, now: float, finish: float) -> str:
        quote_counter = self._quote_counter
        self._quote_counter += 1
        return sha256_json({
            'provider': self.provider, 'ingress': ingress, 'identity': identity,
            'quote_time': now, 'counter': quote_counter, 'finish': finish,
        })[:24]

    def foreign_guard_reason(self, state: LocalProviderView, target: int, workload: float, ready: float) -> str | None:
        """A provider-private recheck; callers receive only a reason code."""
        require(self.quota_settings is not None, 'Foreign guards require quota settings')
        node = self._node(target)
        if state.home_backlog_s(target) > float(self.quota_settings['local_backlog_limit_s']) + 1e-10:
            return 'local_backlog_guard'
        duration = workload / (node.compute_gflops * 1e9)
        finish = state.estimate_compute_finish(target, workload, ready)
        start = max(ready, finish - duration)
        if not state.estimate_foreign_operation_battery(
            target, start, duration, node.compute_power_w,
            float(self.quota_settings['foreign_energy_guard_fraction']),
        ):
            return 'foreign_energy_guard'
        return None

    def reserve_quote(self, state: LocalProviderView, quote: RemoteProviderQuote, reservation_id: str,
                      payload: int, workload: float, expected_ingress: float) -> str | None:
        require(self.foreign_budget is not None, 'Foreign admission requires a budget')
        require(quote.quote_id in self.assignments, 'Admission quote has no private assignment')
        self.admission_stats['admission_revalidations'] += 1
        ttl = float(self.information_settings['quote_ttl_s'])
        if state.now - quote.quote_time_s > ttl + 1e-10:
            reason = 'quote_expired_at_admission'
        else:
            assignment = self.assignments[quote.quote_id]
            ready = state.estimate_path_finish(assignment.forward_path, payload, expected_ingress)
            reason = self.foreign_guard_reason(state, assignment.target_node, workload, ready)
        if reason is None:
            reason = self.foreign_budget.reserve(reservation_id, workload, state.now)
        if reason is not None:
            self.admission_stats['rejected_' + reason] += 1
        else:
            self.admission_stats['provisional_reservations'] += 1
        return reason

    def consume(self, quote_id: str) -> InternalAssignment:
        require(quote_id in self.assignments, "Unknown quote")
        return self.assignments.pop(quote_id)

    def discard(self, quote_id: str) -> None:
        self.assignments.pop(quote_id, None)


class FederationDirectory:
    """Simulation-kernel quote broker; it is not a global decision controller."""

    def __init__(self, env: EnvironmentSpec, network: Network, quota_settings: dict | None = None, information_settings: dict | None = None):
        self._env = env
        self._network = network
        node_count = len(env.nodes)
        self._controllers: dict[int, ProviderController] = {}
        for provider in range(env.provider_count):
            local_nodes = tuple(node for node in env.nodes if node.provider == provider)
            local_ids = {node.node for node in local_nodes}
            internal_links = tuple(link for link in env.links if link.u in local_ids and link.v in local_ids)
            local_placement = {
                identity: tuple(node for node in replicas if node in local_ids)
                for identity, replicas in env.placement.items()
            }
            private = ProviderPrivateSpec(
                provider=provider,
                controller_node=env.controllers[provider],
                nodes=local_nodes,
                internal_links=internal_links,
                placement=local_placement,
            )
            self._controllers[provider] = ProviderController(private, node_count, quota_settings, information_settings)

    def controller(self, provider: int) -> ProviderController:
        return self._controllers[provider]

    def remote_choices(
        self,
        estimator: Estimator,
        home: int,
        source: int,
        remote: int,
        identity: str,
        payload: int,
        workload: float,
        ready: float,
    ) -> tuple[ProviderChoice, ...]:
        """Return only compact quote and public boundary data to the home decision path."""
        choices = []
        home_controller = self.controller(home)
        home_view = home_controller.local_view(estimator)
        remote_controller = self.controller(remote)
        remote_view = remote_controller.local_view(estimator)
        for link in boundary_links(self._env, home, remote):
            home_gateway, remote_ingress = (
                (link.u, link.v) if self._env.node(link.u).provider == home else (link.v, link.u)
            )
            home_path = home_controller.network.shortest_path(
                source, home_gateway, payload, set(home_controller.node_set)
            )
            to_gateway = home_view.estimate_path_finish(home_path, payload, ready)
            # Only this physical boundary link is public to its two endpoint providers.
            at_ingress = estimator.estimate_path_finish((home_gateway, remote_ingress), payload, to_gateway)
            quote = remote_controller.quote(
                remote_view, remote_ingress, identity, payload, workload, at_ingress,
                **({'requesting_provider': home} if remote_controller.information_settings is not None else {}),
            )
            if quote is None:
                continue
            after_remote = at_ingress + quote.estimated_internal_delay_s
            back_home = estimator.estimate_path_finish((remote_ingress, home_gateway), payload, after_remote)
            finish = home_view.estimate_path_finish(tuple(reversed(home_path)), payload, back_home)
            choices.append(
                ProviderChoice(
                    provider=remote,
                    target_node=None,
                    quote=quote,
                    estimated_finish_s=finish,
                    battery_feasible=quote.battery_feasible,
                    home_path_to_gateway=home_path,
                    home_gateway=home_gateway,
                    remote_ingress=remote_ingress,
                )
            )
        return tuple(choices)

    def materialize_remote_assignment(
        self, choice: ProviderChoice
    ) -> tuple[InternalAssignment, tuple[int, ...], tuple[int, ...]]:
        """Kernel-only materialization after the home controller selects a compact quote."""
        require(choice.quote is not None, "Remote choice lacks quote")
        assignment = self.controller(choice.provider).consume(choice.quote.quote_id)
        require(choice.home_path_to_gateway is not None, "Remote choice lacks home path")
        require(choice.home_gateway is not None and choice.remote_ingress is not None, "Remote boundary missing")
        require(assignment.ingress_node == choice.remote_ingress, "Quote/assignment ingress mismatch")
        forward = choice.home_path_to_gateway + (choice.remote_ingress,) + assignment.forward_path[1:]
        return_path = assignment.return_path + (choice.home_gateway,) + tuple(reversed(choice.home_path_to_gateway))[1:]
        return assignment, forward, return_path
