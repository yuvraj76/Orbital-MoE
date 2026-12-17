from __future__ import annotations
import heapq, itertools, json, math, pathlib, random, resource, sqlite3, time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any
from .common import (
    RELEASE_ID, SUPPORTED_POLICIES, CountOnlyRowSink, IncrementalGzipCsvWriter,
    atomic_write_json, gzip_csv_stream_sha256, require, sha256_json, stable_int_seed, write_gzip_csv,
)
from .config import StudyConfig
from .controllers import FederationDirectory, ProviderChoice
from .environment import ArrivalRecord, EnvironmentSpec, Network, static_memory_rows
from .trace import Stage, TraceTemplate
from .quota import DEFAULT_INFORMATION, DEFAULT_QUOTA
EXPERT_FLOPS_PER_TOKEN = 352321536.0
COMMON_BASE_FLOPS_PER_TOKEN = 84246528.0
MODEL_DIM = 4096
VOCAB_SIZE = 32000
EPS = 1e-10
ACTIVE_MINIMUM_TIE_TOL_WH = 1e-9
PRIORITY = {'SERVER_COMPLETE': 0, 'LINK_ARRIVAL': 1, 'SERVER_TRY': 2, 'BRANCH_COMPLETE': 3, 'JOIN': 4, 'FEDERATION_CONTROL_COMPLETE': 5, 'REQUEST_ARRIVAL': 6, 'DEADLINE': 8, 'SAFETY_HORIZON': 9}
QUOTA_POLICY = 'federated_quota_protected_fifo'
SELECTIVE_QUOTA_POLICY = 'federated_quota_locality_guarded_fifo'
QUOTA_POLICIES = frozenset((QUOTA_POLICY, SELECTIVE_QUOTA_POLICY))


def random_feasible_choice_index(count: int, environment_seed: int, namespace: str, request_id: int, stage_index: int) -> int:
    """Reproducible policy-local random draw; physical RNG streams are untouched."""
    require(count > 0, 'Random feasible choice requires at least one candidate')
    rng = random.Random(stable_int_seed(
        'federated_random_feasible_fifo', environment_seed, namespace, request_id, stage_index,
    ))
    return rng.randrange(count)

def provider_choice_pairs(left_choices: list[ProviderChoice], right_choices: list[ProviderChoice]) -> list[tuple]:
    """Enumerate provider pairs in deterministic queue and deadline order."""
    return [
        (
            (not left.battery_feasible) + (not right.battery_feasible),
            max(left.estimated_finish_s, right.estimated_finish_s),
            left.estimated_finish_s + right.estimated_finish_s,
            left.provider, right.provider, left, right,
        )
        for left in left_choices for right in right_choices
    ]


def provider_pair_dispatch_feasible(row: tuple, deadline_s: float) -> bool:
    left, right = row[-2], row[-1]
    return (
        left.battery_feasible and right.battery_feasible
        and max(left.estimated_finish_s, right.estimated_finish_s) <= deadline_s + EPS
    )


def local_first_requires_remote(left_choices: list[ProviderChoice], right_choices: list[ProviderChoice], deadline_s: float) -> bool:
    if not left_choices or not right_choices:
        return True
    return not any(provider_pair_dispatch_feasible(row, deadline_s) for row in provider_choice_pairs(left_choices, right_choices))


def deterministic_provider_pair_key(row: tuple) -> tuple:
    """Concrete gateway tie-breaks independent of gateway enumeration order."""
    def concrete(choice: ProviderChoice) -> tuple:
        return (
            -1 if choice.target_node is None else choice.target_node,
            -1 if choice.home_gateway is None else choice.home_gateway,
            -1 if choice.remote_ingress is None else choice.remote_ingress,
            choice.local_forward_path or (), choice.home_path_to_gateway or (),
        )
    return row[:5] + (concrete(row[-2]), concrete(row[-1]))


def canonical_provider_pairs(pairs: list[tuple]) -> list[tuple]:
    """One deterministic best gateway pair for each pair of provider IDs."""
    grouped = {}
    for row in pairs:
        key = (row[-2].provider, row[-1].provider)
        previous = grouped.get(key)
        if previous is None or deterministic_provider_pair_key(row) < deterministic_provider_pair_key(previous):
            grouped[key] = row
    return [grouped[key] for key in sorted(grouped)]


def select_provider_pair(policy: str, pairs: list[tuple], deadline_s: float, environment_seed: int, namespace: str, request_id: int, stage_index: int) -> tuple:
    """Select a Top-2 provider pair using the policy's feasibility and ranking rules."""
    require(pairs, 'Provider-pair selection requires candidates')
    if policy == 'federated_local_first_fifo':
        feasible = [row for row in pairs if provider_pair_dispatch_feasible(row, deadline_s)]
        return min(feasible if feasible else pairs, key=lambda row: row[:5])
    if policy in ('federated_random_feasible_fifo', 'federated_random_gateway_legacy_fifo'):
        feasible = [row for row in pairs if provider_pair_dispatch_feasible(row, deadline_s)]
        if feasible:
            if policy == 'federated_random_feasible_fifo':
                feasible = canonical_provider_pairs(feasible)
            return feasible[random_feasible_choice_index(len(feasible), environment_seed, namespace, request_id, stage_index)]
        return min(pairs, key=lambda row: row[:5])
    return min(pairs, key=lambda row: row[:5])

STREAM_FIELDS = {
    'requests': ('request_id', 'arrival_s', 'deadline_s', 'source_node', 'home_provider', 'template_id', 'trace_id', 'status', 'failure_reason', 'completion_s', 'latency_s', 'stages_completed', 'stages_total', 'kv_bytes', 'kv_released'),
    'transactions': ('request_id', 'stage_index', 'logical_group_index', 'layer_id', 'phase', 'expert_a', 'expert_b', 'provider_a', 'provider_b', 'target_a', 'target_b', 'common_enqueue_s', 'common_start_s', 'common_finish_s', 'branch_a_complete_s', 'branch_b_complete_s', 'join_s'),
    'decisions': ('request_id', 'stage_index', 'branch_id', 'home_provider', 'selected_provider', 'expert_identity', 'quote_id', 'quote_ingress_node', 'quote_time_s', 'quote_target_exposed', 'decision_time_s', 'actual_target_node_posthoc', 'forward_path', 'return_path'),
    'activities': ('job_id', 'request_id', 'stage_index', 'branch_id', 'kind', 'server_type', 'server_id', 'sender', 'receiver', 'compute_node', 'enqueue_s', 'start_s', 'finish_s', 'duration_s', 'post_service_delay_s', 'fifo_sequence'),
    'jobs': ('job_id', 'request_id', 'stage_index', 'branch_id', 'kind', 'server_type', 'server_id', 'enqueue_s', 'start_s', 'finish_s', 'cancel_s', 'duration_s', 'post_service_delay_s', 'status', 'fifo_sequence'),
    'queue_events': ('event_sequence', 'time_s', 'server_type', 'server_id', 'event', 'job_id', 'job_fifo_sequence', 'queue_depth_after'),
    'battery': ('node', 'provider', 'final_energy_wh', 'minimum_energy_wh', 'minimum_energy_time_s', 'reserve_wh', 'minimum_reserve_margin_wh', 'minimum_active_energy_wh', 'minimum_active_energy_time_s', 'minimum_active_reserve_margin_wh', 'first_below_reserve_time_s', 'compute_energy_wh', 'tx_energy_wh', 'rx_energy_wh', 'background_energy_wh', 'solar_energy_wh'),
}


class PolicyEvidence:
    """Bounded-memory evidence sink with full-audit and compact-production modes.

    ``full`` persists scientific event streams and a creation-order
    terminal-job spool. ``compact`` persists only request and battery rows while
    retaining row counts and online paper-facing aggregates for high-volume
    streams. Exact row hashing is confined to full/audit mode. Both modes use
    the same simulation decisions.
    """

    FULL_STREAMS = frozenset(STREAM_FIELDS)
    COMPACT_DURABLE_STREAMS = frozenset(('requests', 'battery'))

    def __init__(self, output_dir: pathlib.Path, policy: str, env: EnvironmentSpec,
                 checkpoint_every_events: int = 10000, mode: str = 'compact'):
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.policy = policy
        self.env = env
        self.mode = str(mode)
        require(self.mode in ('full', 'compact'), f'Unsupported evidence mode: {self.mode}')
        durable = self.FULL_STREAMS if self.mode == 'full' else self.COMPACT_DURABLE_STREAMS
        self.writers = {
            name: (
                IncrementalGzipCsvWriter(self.output_dir / f'{name}.csv.gz', fields)
                if name in durable else CountOnlyRowSink(fields)
            )
            for name, fields in STREAM_FIELDS.items()
        }
        self.checkpoint_every_events = max(1, int(checkpoint_every_events))
        self.terminal_job_spool_path = self.output_dir / '.terminal_jobs.sqlite'
        self.terminal_job_spool = None
        if self.mode == 'full':
            self.terminal_job_spool = sqlite3.connect(self.terminal_job_spool_path)
            self.terminal_job_spool.execute('PRAGMA journal_mode=DELETE')
            self.terminal_job_spool.execute('PRAGMA synchronous=FULL')
            self.terminal_job_spool.execute('CREATE TABLE pending_jobs (sequence INTEGER PRIMARY KEY, row_json TEXT NOT NULL)')
        self.terminal_job_next_sequence = 0
        self.terminal_job_seen = 0
        self.terminal_job_sequence_sum = 0
        self.terminal_job_sequence_sum_squares = 0
        self.terminal_job_sequence_xor = 0
        self.terminal_job_pending_rows = 0
        self.terminal_job_pending_memory_bytes = 0
        self.terminal_job_peak_rows = 0
        self.terminal_job_peak_bytes = 0
        self.terminal_job_reorder_peak_memory_bytes = 0
        self.events_processed = 0
        self.requests_arrived = 0
        self.requests_completed = 0
        self.requests_failed = 0
        self.stages_completed = 0
        self.cross_provider_branches = 0
        self.started_wall_s = time.monotonic()
        self.closed = False

        # Compact sufficient statistics. These are updated in both modes so
        # audit/full and compact runs can be compared exactly.
        self.failure_reasons = Counter()
        self.success_latencies = []
        self.request_count_by_provider = Counter()
        self.completed_count_by_provider = Counter()
        self.decision_count = 0
        self.home_branch_count = Counter()
        self.selected_branch_count = Counter()
        self.offload_in_branch_count = Counter()
        self.offload_out_branch_count = Counter()
        self.compute_busy_s = defaultdict(float)
        self.link_busy_s = defaultdict(float)
        self.compute_wait_s = defaultdict(float)
        self.compute_activity_count = Counter()
        self.link_wait_s = defaultdict(float)
        self.link_activity_count = Counter()
        self.queue_state = {}

    def _aggregate(self, stream: str, row: dict[str, Any]) -> None:
        if stream == 'requests':
            provider = int(row['home_provider'])
            self.request_count_by_provider[provider] += 1
            if row['status'] == 'completed':
                self.completed_count_by_provider[provider] += 1
                if row['latency_s'] not in ('', None):
                    self.success_latencies.append(float(row['latency_s']))
            else:
                self.failure_reasons[str(row['failure_reason'])] += 1
        elif stream == 'decisions':
            home = int(row['home_provider'])
            selected = int(row['selected_provider'])
            self.decision_count += 1
            self.home_branch_count[home] += 1
            self.selected_branch_count[selected] += 1
            if home != selected:
                self.offload_out_branch_count[home] += 1
                self.offload_in_branch_count[selected] += 1
        elif stream == 'activities':
            duration = float(row['finish_s']) - float(row['start_s'])
            wait = float(row['start_s']) - float(row['enqueue_s'])
            require(duration >= -EPS and wait >= -EPS, 'Negative activity duration/wait in compact aggregation')
            if row['server_type'] == 'compute':
                node = int(row['compute_node'])
                self.compute_busy_s[node] += max(0.0, duration)
                self.compute_wait_s[node] += max(0.0, wait)
                self.compute_activity_count[node] += 1
            else:
                link_id = int(row['server_id'])
                self.link_busy_s[link_id] += max(0.0, duration)
                self.link_wait_s[link_id] += max(0.0, wait)
                self.link_activity_count[link_id] += 1
        elif stream == 'queue_events':
            key = (str(row['server_type']), int(row['server_id']))
            now = float(row['time_s'])
            depth = int(row['queue_depth_after'])
            state = self.queue_state.setdefault(key, {
                'last_t': 0.0, 'depth': 0, 'area': 0.0,
                'duration_by_depth': defaultdict(float), 'max': 0,
            })
            require(now + EPS >= state['last_t'], 'Retrograde queue evidence')
            dt = max(0.0, now - state['last_t'])
            state['area'] += dt * state['depth']
            state['duration_by_depth'][state['depth']] += dt
            state['last_t'] = now
            state['depth'] = depth
            state['max'] = max(state['max'], depth)

    def write(self, stream: str, row: dict[str, Any]) -> None:
        self._aggregate(stream, row)
        self.writers[stream].write(row)

    def _terminal_spool_bytes(self) -> int:
        if self.mode != 'full':
            return 0
        total = 0
        for suffix in ('', '-journal', '-wal', '-shm'):
            path = pathlib.Path(str(self.terminal_job_spool_path) + suffix)
            if path.is_file():
                total += path.stat().st_size
        return total

    def write_terminal_job(self, sequence: int, row: dict[str, Any]) -> None:
        self.terminal_job_seen += 1
        self.terminal_job_sequence_sum += sequence
        self.terminal_job_sequence_sum_squares += sequence * sequence
        self.terminal_job_sequence_xor ^= sequence
        require(sequence >= self.terminal_job_next_sequence, 'Terminal job sequence already written')
        if self.mode != 'full':
            # Compact production intentionally does not retain or hash terminal
            # job rows.  Their paper-facing effects are already captured online
            # by bounded sufficient statistics, while exact creation-order job
            # evidence remains available in full/audit mode.  Counting terminal
            # rows immediately avoids any completion-vs-creation reorder buffer.
            self.write('jobs', row)
            return
        if sequence == self.terminal_job_next_sequence:
            self.write('jobs', row)
            self.terminal_job_next_sequence += 1
        else:
            payload = json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            self.terminal_job_spool.execute(
                'INSERT INTO pending_jobs(sequence,row_json) VALUES (?,?)',
                (sequence, payload),
            )
            self.terminal_job_pending_rows += 1
            self.terminal_job_peak_rows = max(self.terminal_job_peak_rows, self.terminal_job_pending_rows)
        while True:
            found = self.terminal_job_spool.execute(
                'SELECT row_json FROM pending_jobs WHERE sequence=?',
                (self.terminal_job_next_sequence,),
            ).fetchone()
            if found is None:
                break
            self.terminal_job_spool.execute(
                'DELETE FROM pending_jobs WHERE sequence=?',
                (self.terminal_job_next_sequence,),
            )
            self.terminal_job_pending_rows -= 1
            self.write('jobs', json.loads(found[0]))
            self.terminal_job_next_sequence += 1

    def row_counts(self) -> dict[str, int]:
        return {name: writer.row_count for name, writer in self.writers.items()}

    def durable_bytes(self) -> dict[str, int]:
        return {name: writer.durable_bytes for name, writer in self.writers.items()}

    def checkpoint(self, sim: 'Simulator', force: bool = False) -> None:
        if self.closed:
            return
        if not force and self.events_processed % self.checkpoint_every_events:
            return
        if self.terminal_job_spool is not None:
            self.terminal_job_spool.commit()
            self.terminal_job_peak_bytes = max(self.terminal_job_peak_bytes, self._terminal_spool_bytes())
        for writer in self.writers.values():
            writer.checkpoint()
        live_compute = sum(len(server.queue) + int(server.active is not None) for server in sim.compute.values())
        live_links = sum(len(server.queue) + int(server.active is not None) for server in sim.links.values())
        rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        payload = {
            'release_id': RELEASE_ID,
            'policy': self.policy,
            'evidence_mode': self.mode,
            'simulation_time_s': sim.now,
            'events_processed': self.events_processed,
            'requests_arrived': self.requests_arrived,
            'requests_completed': self.requests_completed,
            'requests_failed': self.requests_failed,
            'stages_completed': self.stages_completed,
            'live_requests': len(sim.requests),
            'live_jobs': len(sim.jobs),
            'live_compute_jobs': live_compute,
            'live_link_jobs': live_links,
            'pending_events': len(sim.events),
            'pending_terminal_job_spool_rows': self.terminal_job_pending_rows,
            'pending_terminal_job_buffer_bytes': self.terminal_job_pending_memory_bytes,
            'peak_terminal_job_spool_rows': self.terminal_job_peak_rows,
            'terminal_job_spool_bytes': self._terminal_spool_bytes(),
            'max_compute_queue': sim.max_compute_queue,
            'max_link_queue': sim.max_link_queue,
            'peak_rss_kib': rss_kib,
            'elapsed_wall_s': time.monotonic() - self.started_wall_s,
            'stream_row_counts': self.row_counts(),
            'stream_durable_bytes': self.durable_bytes(),
        }
        atomic_write_json(self.output_dir / 'PROGRESS.json', payload)

    def close(self, sim: 'Simulator') -> dict[str, dict[str, Any]]:
        require(not self.closed, 'Evidence sink already closed')
        if self.mode == 'full':
            require(self.terminal_job_pending_rows == 0, 'Pending terminal job spool rows remain')
        self.checkpoint(sim, force=True)
        if self.terminal_job_spool is not None:
            self.terminal_job_spool.commit()
            self.terminal_job_peak_bytes = max(self.terminal_job_peak_bytes, self._terminal_spool_bytes())
            self.terminal_job_spool.close()
        stats = {name: writer.close() for name, writer in self.writers.items()}
        if self.mode == 'full':
            for suffix in ('', '-journal', '-wal', '-shm'):
                path = pathlib.Path(str(self.terminal_job_spool_path) + suffix)
                if path.exists():
                    path.unlink()
        self.closed = True
        return stats

    def abort_close(self) -> None:
        if self.closed:
            return
        try:
            if self.terminal_job_spool is not None:
                self.terminal_job_spool.commit()
                self.terminal_job_peak_bytes = max(self.terminal_job_peak_bytes, self._terminal_spool_bytes())
                self.terminal_job_spool.close()
        finally:
            for writer in self.writers.values():
                writer.abort_close()
        self.closed = True

    @staticmethod
    def _percentile(values: list[float], q: float):
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * q
        lo = math.floor(position)
        hi = math.ceil(position)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    def _queue_metrics(self, key, final_s: float) -> dict[str, Any]:
        state = self.queue_state.get(key)
        if state is None:
            return {'mean': 0.0, 'p95': 0, 'max': 0}
        duration_by_depth = dict(state['duration_by_depth'])
        dt = max(0.0, final_s - state['last_t'])
        area = state['area'] + dt * state['depth']
        duration_by_depth[state['depth']] = duration_by_depth.get(state['depth'], 0.0) + dt
        total = max(0.0, final_s)
        mean = area / total if total > 0 else float(state['depth'])
        if total <= 0:
            p95 = state['depth']
        else:
            target = 0.95 * total
            cumulative = 0.0
            p95 = 0
            for depth, duration in sorted(duration_by_depth.items()):
                cumulative += duration
                p95 = depth
                if cumulative + EPS >= target:
                    break
        return {'mean': mean, 'p95': int(p95), 'max': int(state['max'])}

    def paper_rows(self, sim: 'Simulator', battery_rows: list[dict[str, Any]]):
        horizon = float(sim.cfg.safety_horizon_s)
        battery_by_node = {int(row['node']): row for row in battery_rows}
        node_rows = []
        for node in sim.env.nodes:
            q = self._queue_metrics(('compute', node.node), horizon)
            busy = self.compute_busy_s[node.node]
            count = self.compute_activity_count[node.node]
            battery = battery_by_node[node.node]
            node_rows.append({
                'node': node.node,
                'provider': node.provider,
                'compute_gflops': node.compute_gflops,
                'compute_busy_s': busy,
                'compute_utilization': busy / horizon if horizon else 0.0,
                'compute_activity_count': count,
                'compute_wait_mean_s': self.compute_wait_s[node.node] / max(1, count),
                'queue_time_weighted_mean': q['mean'],
                'queue_time_weighted_p95': q['p95'],
                'queue_max': q['max'],
                'final_energy_wh': battery['final_energy_wh'],
                'minimum_energy_wh': battery['minimum_energy_wh'],
                'minimum_reserve_margin_wh': battery['minimum_reserve_margin_wh'],
                'minimum_active_reserve_margin_wh': battery['minimum_active_reserve_margin_wh'],
                'compute_energy_wh': battery['compute_energy_wh'],
                'tx_energy_wh': battery['tx_energy_wh'],
                'rx_energy_wh': battery['rx_energy_wh'],
                'background_energy_wh': battery['background_energy_wh'],
                'solar_energy_wh': battery['solar_energy_wh'],
            })
        link_rows = []
        for link in sim.env.links:
            q = self._queue_metrics(('link', link.link_id), horizon)
            busy = self.link_busy_s[link.link_id]
            count = self.link_activity_count[link.link_id]
            link_rows.append({
                'link_id': link.link_id,
                'u': link.u,
                'v': link.v,
                'bandwidth_mbps': link.bandwidth_mbps,
                'busy_s': busy,
                'utilization': busy / horizon if horizon else 0.0,
                'activity_count': count,
                # Derive serialized bytes once from total busy time. This is
                # algebraically equivalent to summing per-activity serialization
                # durations times fixed link bandwidth, but avoids accumulation-
                # order floating-point drift over millions of activities.
                'serialized_bytes': busy * link.bandwidth_mbps * 1_000_000.0 / 8.0,
                'wait_mean_s': self.link_wait_s[link.link_id] / max(1, count),
                'queue_time_weighted_mean': q['mean'],
                'queue_time_weighted_p95': q['p95'],
                'queue_max': q['max'],
            })
        provider_rows = []
        for provider in range(sim.cfg.provider_count):
            nodes = [n for n in sim.env.nodes if n.provider == provider]
            node_ids = {n.node for n in nodes}
            denom = sum(n.compute_gflops * horizon for n in nodes)
            used = sum(n.compute_gflops * self.compute_busy_s[n.node] for n in nodes)
            b = [battery_by_node[nid] for nid in node_ids]
            provider_rows.append({
                'provider': provider,
                'request_count': self.request_count_by_provider[provider],
                'completed_requests': self.completed_count_by_provider[provider],
                'home_branch_count': self.home_branch_count[provider],
                'selected_branch_count': self.selected_branch_count[provider],
                'offload_in_branch_count': self.offload_in_branch_count[provider],
                'offload_out_branch_count': self.offload_out_branch_count[provider],
                'compute_capacity_time_utilization': used / denom if denom else 0.0,
                'compute_capacity_time_idle_fraction': 1.0 - used / denom if denom else 0.0,
                'minimum_battery_margin_wh': min(float(row['minimum_reserve_margin_wh']) for row in b),
                'minimum_active_battery_margin_wh': min((float(row['minimum_active_reserve_margin_wh']) for row in b if row['minimum_active_reserve_margin_wh'] != ''), default=''),
                'compute_energy_wh': sum(float(row['compute_energy_wh']) for row in b),
                'tx_energy_wh': sum(float(row['tx_energy_wh']) for row in b),
                'rx_energy_wh': sum(float(row['rx_energy_wh']) for row in b),
            })
        service_energy = sum(float(row['compute_energy_wh']) + float(row['tx_energy_wh']) + float(row['rx_energy_wh']) for row in battery_rows)
        paper_summary = {
            'request_count': self.requests_completed + self.requests_failed,
            'completed_requests': self.requests_completed,
            'failed_requests': self.requests_failed,
            'completion_ratio': self.requests_completed / max(1, self.requests_completed + self.requests_failed),
            'failure_reasons': dict(sorted(self.failure_reasons.items())),
            'success_latency_mean_s': (sum(self.success_latencies) / len(self.success_latencies)) if self.success_latencies else None,
            'success_latency_p50_s': self._percentile(self.success_latencies, 0.50),
            'success_latency_p95_s': self._percentile(self.success_latencies, 0.95),
            'decision_count': self.decision_count,
            'cross_provider_branch_count': self.cross_provider_branches,
            'offload_fraction': self.cross_provider_branches / max(1, self.decision_count),
            'compute_wait_mean_s': sum(self.compute_wait_s.values()) / max(1, sum(self.compute_activity_count.values())),
            'link_wait_mean_s': sum(self.link_wait_s.values()) / max(1, sum(self.link_activity_count.values())),
            'dynamic_service_energy_wh': service_energy,
            'dynamic_service_energy_per_completed_request_wh': service_energy / self.requests_completed if self.requests_completed else None,
            'max_compute_queue': sim.max_compute_queue,
            'max_link_queue': sim.max_link_queue,
            'minimum_battery_margin_wh': min(float(row['minimum_reserve_margin_wh']) for row in battery_rows),
            'minimum_active_battery_margin_wh': min((float(row['minimum_active_reserve_margin_wh']) for row in battery_rows if row['minimum_active_reserve_margin_wh'] != ''), default=''),
        }
        if sim.policy in QUOTA_POLICIES:
            paper_summary['federation_admission'] = sim.quota_summary()
        return paper_summary, provider_rows, node_rows, link_rows

def common_workload_flops(stage: Stage):
    work = COMMON_BASE_FLOPS_PER_TOKEN * stage.token_count
    if stage.phase == 'decode':
        work += 4.0 * MODEL_DIM * max(1, stage.context_start_tokens) * stage.token_count
        if stage.layer_id == 31:
            work += 2.0 * MODEL_DIM * VOCAB_SIZE * stage.token_count
    return work

def expert_workload_flops(stage: Stage):
    return EXPERT_FLOPS_PER_TOKEN * stage.token_count

@dataclass
class ActiveLoad:
    activity_id: str
    power_w: float
    finish_s: float

class BatteryLedger:
    """Physical battery ledger with a simple operation-admission reserve floor.

    The reserve is checked only while task compute/TX/RX work is active. Idle
    background evolution may fall below reserve; in that state no new operation
    can start until solar charging restores the admission margin. Physical energy
    is never allowed to fall below zero.
    """

    def __init__(self, cfg: StudyConfig, node):
        b = cfg.raw['battery']
        self.cfg = cfg
        self.node = node
        self.capacity_wh = node.battery_capacity_wh
        self.energy_wh = self.capacity_wh * node.initial_soc
        self.reserve_wh = self.capacity_wh * float(b['reserve_fraction'])
        self.admission_guard_wh = float(b['operation_admission_guard_wh'])
        self.runtime_energy_tolerance_wh = float(b['runtime_energy_tolerance_wh'])
        self.crossing_time_tolerance_s = float(b['crossing_time_tolerance_s'])
        self.background_w = float(b['background_power_w'])
        self.orbit = float(b['orbit_period_s'])
        self.eclipse = float(b['eclipse_fraction'])
        self.last_s = 0.0
        self.active = {}
        self.min_energy_wh = self.energy_wh
        self.min_energy_time_s = 0.0
        self.min_active_energy_wh = math.inf
        self.min_active_energy_time_s = None
        self._min_active_timestamp_energy_wh = math.inf
        self.compute_energy_wh = 0.0
        self.tx_energy_wh = 0.0
        self.rx_energy_wh = 0.0
        self.background_energy_wh = 0.0
        self.solar_energy_wh = 0.0
        self.first_below_reserve = None
        self.first_active_reserve_violation = None
        self.first_depletion = None

    def sunlit(self, t):
        return (t + self.node.sunlight_phase_s) % self.orbit < self.orbit * (1 - self.eclipse)

    def next_sun_boundary(self, t):
        local = (t + self.node.sunlight_phase_s) % self.orbit
        end = self.orbit * (1 - self.eclipse)
        delta = end - local if local < end else self.orbit - local
        if delta <= EPS:
            delta = self.orbit * self.eclipse if local < end else end
        return t + delta

    def _record_first_reserve_crossing(self, start_s, finish_s, start_energy_wh, finish_energy_wh, net_power_w):
        if self.first_below_reserve is not None:
            return
        crossing = None
        if start_energy_wh < self.reserve_wh:
            crossing = start_s
        elif finish_energy_wh < self.reserve_wh and net_power_w < -EPS:
            crossing = start_s + (start_energy_wh - self.reserve_wh) * 3600.0 / (-net_power_w)
            crossing = min(finish_s, max(start_s, crossing))
        if crossing is not None:
            self.first_below_reserve = {
                'node': self.node.node,
                'time_s': crossing,
                'energy_wh': self.reserve_wh,
                'reserve_wh': self.reserve_wh,
                'active_ids': sorted(self.active),
            }

    def _record_active_energy_candidate(self, energy_wh, time_s):
        """Record exact active energy with a deterministic durable-boundary time.

        The energy minimum is exact.  Its timestamp is the earliest durable
        operation/sunlight boundary whose energy remains within the diagnostic
        tie band of that exact minimum.  The private anchor prevents a sequence
        of individually tiny decreases from retaining a timestamp that is more
        than the tie band above the eventual exact minimum.
        """
        if energy_wh < self.min_active_energy_wh:
            self.min_active_energy_wh = energy_wh
        if math.isinf(self._min_active_timestamp_energy_wh):
            self.min_active_energy_time_s = time_s
            self._min_active_timestamp_energy_wh = self.min_active_energy_wh
        elif self._min_active_timestamp_energy_wh - self.min_active_energy_wh > ACTIVE_MINIMUM_TIE_TOL_WH:
            self.min_active_energy_time_s = time_s
            self._min_active_timestamp_energy_wh = self.min_active_energy_wh

    def advance_to(self, target):
        require(target + EPS >= self.last_s, 'Retrograde battery time')
        t = self.last_s
        while t < target - EPS:
            sun_boundary = self.next_sun_boundary(t)
            active_finishes = [x.finish_s for x in self.active.values() if x.finish_s > t + EPS]
            bounds = [target, sun_boundary] + active_finishes
            end = min(bounds)
            mid = (t + end) / 2
            solar = self.node.solar_power_w if self.sunlit(mid) else 0.0
            power = sum((x.power_w for x in self.active.values() if x.finish_s > t + EPS))
            dt = end - t
            start_energy = self.energy_wh
            net_power = solar - self.background_w - power
            raw_finish_energy = start_energy + net_power * dt / 3600.0
            self.energy_wh = min(self.capacity_wh, raw_finish_energy)
            self._record_first_reserve_crossing(t, end, start_energy, self.energy_wh, net_power)
            self.solar_energy_wh += solar * dt / 3600
            self.background_energy_wh += self.background_w * dt / 3600
            if self.energy_wh < self.min_energy_wh:
                self.min_energy_wh = self.energy_wh
                self.min_energy_time_s = end
            durable_active_boundary = (
                abs(end - sun_boundary) <= EPS
                or any(abs(end - finish_s) <= EPS for finish_s in active_finishes)
            )
            if power > EPS and durable_active_boundary:
                self._record_active_energy_candidate(self.energy_wh, end)
            if power > EPS and self.energy_wh < self.reserve_wh - self.runtime_energy_tolerance_wh and self.first_active_reserve_violation is None:
                self.first_active_reserve_violation = {'node': self.node.node, 'time_s': end, 'energy_wh': self.energy_wh, 'reserve_wh': self.reserve_wh, 'active_ids': sorted(self.active)}
            if self.energy_wh < -self.runtime_energy_tolerance_wh and self.first_depletion is None:
                self.first_depletion = {'node': self.node.node, 'time_s': end, 'energy_wh': self.energy_wh, 'active_ids': sorted(self.active)}
            t = end
        self.last_s = target
        require(self.first_active_reserve_violation is None, f'Battery reserve violated during active operation: {self.first_active_reserve_violation}')
        require(self.first_depletion is None, f'Physical battery depletion: {self.first_depletion}')

    def prediction_horizon(self, candidate_finish_s):
        """Latest committed finish affected by a new non-preemptive load.

        Existing active loads cannot be stopped.  A new compute/TX/RX operation
        is therefore admissible only when the combined known schedule remains
        above the reserve guard until the candidate and every already-active
        operation on this satellite have finished.
        """
        horizon = candidate_finish_s
        for load in self.active.values():
            horizon = max(horizon, load.finish_s)
        return horizon

    def predict_min(self, start, candidate_finish, added_power, horizon=None):
        """Predict minimum energy for a bounded candidate interval.

        ``added_power`` applies only on [start, candidate_finish).  Existing
        active loads retain their recorded finish times.  ``horizon`` defaults
        to the latest finish among the candidate and all currently active loads.
        No queued or future resource calendar is introduced.
        """
        require(start + EPS >= self.last_s and candidate_finish >= start, 'Invalid battery prediction')
        if horizon is None:
            horizon = self.prediction_horizon(candidate_finish)
        require(horizon + EPS >= candidate_finish, 'Battery prediction horizon precedes candidate finish')
        energy = self.energy_wh
        minimum = energy
        t = self.last_s
        while t < horizon - EPS:
            bounds = [horizon, self.next_sun_boundary(t)]
            bounds.extend(x.finish_s for x in self.active.values() if x.finish_s > t + EPS)
            if start > t + EPS:
                bounds.append(start)
            if candidate_finish > t + EPS:
                bounds.append(candidate_finish)
            end = min(bounds)
            mid = (t + end) / 2
            solar = self.node.solar_power_w if self.sunlit(mid) else 0.0
            active = sum(x.power_w for x in self.active.values() if x.finish_s > mid + EPS)
            candidate = added_power if start - EPS <= mid < candidate_finish - EPS else 0.0
            energy = min(
                self.capacity_wh,
                energy + (solar - self.background_w - active - candidate) * (end - t) / 3600,
            )
            minimum = min(minimum, energy)
            t = end
        return minimum

    def can_start(self, now, duration, power):
        self.advance_to(now)
        finish = now + duration
        horizon = self.prediction_horizon(finish)
        return self.predict_min(now, finish, power, horizon) >= self.reserve_wh + self.admission_guard_wh

    def start(self, aid, now, duration, power):
        self.advance_to(now)
        require(aid not in self.active, 'Duplicate active load')
        require(self.can_start(now, duration, power), 'Unsafe activity start')
        self.active[aid] = ActiveLoad(aid, power, now + duration)
        self._record_active_energy_candidate(self.energy_wh, now)

    def stop(self, aid, now):
        self.advance_to(now)
        require(aid in self.active, f'Missing active load {aid}')
        self.active.pop(aid)

    def baseline_min(self, horizon):
        energy = self.capacity_wh * self.node.initial_soc
        minimum = energy
        t = 0.0
        while t < horizon - EPS:
            end = min(horizon, self.next_sun_boundary(t))
            mid = (t + end) / 2
            solar = self.node.solar_power_w if self.sunlit(mid) else 0.0
            energy = min(self.capacity_wh, energy + (solar - self.background_w) * (end - t) / 3600)
            minimum = min(minimum, energy)
            t = end
        return minimum

@dataclass
class Job:
    job_id: str
    request_id: int
    stage_index: int
    branch_id: int
    kind: str
    server_type: str
    server_id: int
    enqueue_s: float
    duration_s: float
    deadline_s: float
    callback: str
    payload: dict[str, Any]
    sender: int | None = None
    receiver: int | None = None
    compute_node: int | None = None
    post_service_delay_s: float = 0.0
    sequence: int = 0
    start_s: float | None = None
    finish_s: float | None = None
    cancel_s: float | None = None
    status: str = 'queued'

class FIFOServer:

    def __init__(self, sim: 'Simulator', kind: str, sid: int):
        self.sim = sim
        self.kind = kind
        self.sid = sid
        self.queue = deque()
        self.active = None

    def enqueue(self, job: Job):
        require(job.server_type == self.kind and job.server_id == self.sid, 'Job/server mismatch')
        self.queue.append(job)
        self.sim.jobs[job.job_id] = job
        self.sim.record_queue_event(self, 'enqueue', job)
        self.sim.schedule(self.sim.now, 'SERVER_TRY', {'kind': self.kind, 'sid': self.sid})

    def estimated_available(self, now):
        value = now
        if self.active is not None:
            value = max(value, self.active.finish_s)
        for job in self.queue:
            if self.sim.request_alive(job.request_id):
                value += job.duration_s
        return value

    def discard_dead(self):
        while self.queue and (not self.sim.request_alive(self.queue[0].request_id)):
            job = self.queue.popleft()
            job.status = 'cancelled'
            job.cancel_s = self.sim.now
            self.sim.record_queue_event(self, 'cancel_dead_request', job)
            self.sim.on_job_terminal(job)

    def try_start(self):
        if self.active is not None:
            return
        self.discard_dead()
        if not self.queue:
            return
        job = self.queue[0]
        if self.sim.now + job.duration_s + job.post_service_delay_s > job.deadline_s + EPS:
            self.sim.fail_request(job.request_id, 'operation_cannot_finish_before_deadline')
            self.discard_dead()
            self.sim.schedule(self.sim.now, 'SERVER_TRY', {'kind': self.kind, 'sid': self.sid})
            return
        if not self.sim.job_battery_safe(job):
            b = self.sim.cfg.raw['battery']
            times = [self.sim.now + float(b.get('recheck_s', 1.0)), job.deadline_s]
            for node in self.sim.job_nodes(job):
                ledger = self.sim.ledgers[node]
                times.append(ledger.next_sun_boundary(self.sim.now))
                times.extend((x.finish_s for x in ledger.active.values() if x.finish_s > self.sim.now + EPS))
            legal_retries = [x for x in times if x > self.sim.now + EPS and x < job.deadline_s + EPS]
            if legal_retries:
                self.sim.schedule(min(legal_retries), 'SERVER_TRY', {'kind': self.kind, 'sid': self.sid})
            # Otherwise the already scheduled deadline event terminates the job.
            return
        # Every policy waits at the same physical energy floor.  Additional
        # provider protection is checked only when this FIFO head can start.
        guard_reason = self.sim.foreign_execution_guard_reason(job)
        if guard_reason is not None:
            self.sim.fail_request(job.request_id, guard_reason + '_at_execution')
            self.discard_dead()
            self.sim.schedule(self.sim.now, 'SERVER_TRY', {'kind': self.kind, 'sid': self.sid})
            return
        self.queue.popleft()
        self.sim.record_queue_event(self, 'start', job)
        self.active = job
        job.status = 'active'
        job.start_s = self.sim.now
        job.finish_s = self.sim.now + job.duration_s
        self.sim.foreign_job_started(job)
        self.sim.start_power(job)
        self.sim.schedule(job.finish_s, 'SERVER_COMPLETE', {'kind': self.kind, 'sid': self.sid, 'job_id': job.job_id})

    def complete(self, job_id):
        require(self.active is not None and self.active.job_id == job_id, 'Server completion mismatch')
        job = self.active
        self.sim.stop_power(job)
        job.status = 'completed'
        self.active = None
        self.sim.on_job_complete(job)
        self.sim.schedule(self.sim.now, 'SERVER_TRY', {'kind': self.kind, 'sid': self.sid})

    def cancel_request(self, rid):
        old_head = self.queue[0] if self.queue else None
        for job in list(self.queue):
            if job.request_id != rid:
                continue
            self.queue.remove(job)
            job.status = 'cancelled'
            job.cancel_s = self.sim.now
            self.sim.record_queue_event(self, 'cancel_request', job)
            self.sim.on_job_terminal(job)
        # A cancelled energy-blocked head may expose a runnable successor.
        # Wake it now instead of inheriting the removed head's retry time.
        # Active service remains nonpreemptive and tail cancellation does not
        # change the eligibility of the current head.
        if self.active is None and self.queue and self.queue[0] is not old_head:
            self.sim.schedule(self.sim.now, 'SERVER_TRY', {'kind': self.kind, 'sid': self.sid})

@dataclass
class Branch:
    branch_id: int
    identity: str
    provider: int
    target: int
    forward: tuple[int, ...]
    ret: tuple[int, ...]
    quote: dict[str, Any] | None
    estimated_finish_s: float
    direction: str = 'forward'
    path_index: int = 0
    completed_s: float | None = None
    quota_reservation_id: str | None = None

@dataclass
class Request:
    request_id: int
    arrival_s: float
    deadline_s: float
    source: int
    home_provider: int
    template: TraceTemplate
    stage_index: int = 0
    status: str = 'active'
    failure_reason: str = ''
    completion_s: float | None = None
    kv_bytes: int = 0
    kv_released: bool = False
    outstanding_jobs: int = 0
    common_enqueue_s: float | None = None
    common_start_s: float | None = None
    common_finish_s: float | None = None
    branches: dict[int, Branch] = field(default_factory=dict)
    result_written: bool = False
    federation_control_stage: int = -1

class Simulator:

    def __init__(self, cfg: StudyConfig, env: EnvironmentSpec, templates: list[TraceTemplate], arrivals: list[ArrivalRecord], policy: str, output_dir: str | pathlib.Path, capture_evidence: bool = False, evidence_mode: str = 'compact'):
        require(policy in SUPPORTED_POLICIES, 'Invalid policy')
        self.cfg = cfg
        self.env = env
        self.templates = templates
        self.arrivals = arrivals
        self.policy = policy
        self.evidence = PolicyEvidence(pathlib.Path(output_dir), policy, env, int(cfg.raw.get('evidence', {}).get('checkpoint_every_events', 10000)), mode=evidence_mode)
        self.capture_evidence = bool(capture_evidence)
        self.queue_events = [] if self.capture_evidence else None
        self.activities = [] if self.capture_evidence else None
        self.transactions = [] if self.capture_evidence else None
        self.decisions = [] if self.capture_evidence else None
        self.network = Network(env.links, len(env.nodes))
        revision = cfg.raw.get('revision', {})
        self.quota_settings = {**DEFAULT_QUOTA, **revision.get('quota', {})} if policy in QUOTA_POLICIES else None
        self.information_settings = {**DEFAULT_INFORMATION, **revision.get('information', {})} if policy in QUOTA_POLICIES else None
        self.directory = FederationDirectory(env, self.network, self.quota_settings, self.information_settings)
        self.federation_control_stages = 0
        self.federation_control_delay_s = 0.0
        self.now = 0.0
        self.seq = itertools.count()
        self.events = []
        self.job_seq = itertools.count()
        self.jobs_created = 0
        self.queue_event_seq = itertools.count()
        self.compute = {n.node: FIFOServer(self, 'compute', n.node) for n in env.nodes}
        self.links = {l.link_id: FIFOServer(self, 'link', l.link_id) for l in env.links}
        self.ledgers = {n.node: BatteryLedger(cfg, n) for n in env.nodes}
        self.static_rows = static_memory_rows(cfg, env)
        require(all((x['static_memory_feasible'] for x in self.static_rows)), 'Static model memory infeasible')
        self.static_bytes = {x['node']: x['static_model_bytes'] for x in self.static_rows}
        self.kv = {n.node: 0 for n in env.nodes}
        self.max_kv = {n.node: 0 for n in env.nodes}
        self.requests = {}
        self.jobs = {}
        self.max_compute_queue = 0
        self.max_link_queue = 0
        self.horizon_seen = False
        self.total_request_count = len(arrivals)
        self.validate_baseline()

    def validate_baseline(self):
        bad = [{'node': i, 'minimum_wh': x.baseline_min(self.cfg.safety_horizon_s)} for i, x in self.ledgers.items() if x.baseline_min(self.cfg.safety_horizon_s) < -1e-08]
        require(not bad, f'Baseline physical battery depletion: {bad[:5]}')

    def schedule(self, t, kind, payload):
        require(t + EPS >= self.now, f'Retrograde event {kind}')
        heapq.heappush(self.events, (float(t), PRIORITY[kind], next(self.seq), kind, payload))

    def request_alive(self, rid):
        return rid in self.requests and self.requests[rid].status == 'active'

    def record_queue_event(self, server, event, job):
        row = {'event_sequence': next(self.queue_event_seq), 'time_s': self.now, 'server_type': server.kind, 'server_id': server.sid, 'event': event, 'job_id': job.job_id, 'job_fifo_sequence': job.sequence, 'queue_depth_after': len(server.queue)}
        self.evidence.write('queue_events', row)
        if self.capture_evidence:
            self.queue_events.append(row)

    def server(self, p):
        return self.compute[p['sid']] if p['kind'] == 'compute' else self.links[p['sid']]

    def run(self):
        for rid, a in enumerate(self.arrivals):
            self.schedule(a.arrival_s, 'REQUEST_ARRIVAL', {'rid': rid, 'arrival': a})
        self.schedule(self.cfg.safety_horizon_s + EPS, 'SAFETY_HORIZON', {})
        while self.events:
            t, _, _, kind, p = heapq.heappop(self.events)
            self.now = t
            self.evidence.events_processed += 1
            self.evidence.checkpoint(self)
            if kind == 'REQUEST_ARRIVAL':
                self.arrive(p['rid'], p['arrival'])
            elif kind == 'DEADLINE':
                self.fail_request(p['rid'], 'request_deadline')
            elif kind == 'SERVER_TRY':
                self.server(p).try_start()
            elif kind == 'SERVER_COMPLETE':
                self.server(p).complete(p['job_id'])
            elif kind == 'LINK_ARRIVAL':
                self.link_arrival(p)
            elif kind == 'BRANCH_COMPLETE':
                self.branch_complete(p)
            elif kind == 'JOIN':
                self.join(p['rid'])
            elif kind == 'FEDERATION_CONTROL_COMPLETE':
                self.dispatch(p['rid'])
            elif kind == 'SAFETY_HORIZON':
                self.horizon_seen = True
        require(self.now <= self.cfg.safety_horizon_s + EPS, f'Event exceeded safety horizon: {self.now}>{self.cfg.safety_horizon_s}')
        final = self.cfg.safety_horizon_s + EPS
        for x in self.ledgers.values():
            x.advance_to(final)
        self.now = final
        self.terminal_checks()

    def arrive(self, rid, a):
        self.evidence.requests_arrived += 1
        template = self.templates[a.template_index]
        source = a.source_node
        request = Request(rid, self.now, self.now + self.cfg.deadline_s, source, self.env.node(source).provider, template)
        request.kv_bytes = (template.prompt_tokens + template.decode_tokens) * int(self.cfg.raw['memory']['kv_bytes_per_context_token'])
        self.requests[rid] = request
        self.schedule(request.deadline_s + EPS, 'DEADLINE', {'rid': rid})
        if self.static_bytes[source] + self.kv[source] + request.kv_bytes > self.env.node(source).memory_capacity_bytes:
            request.kv_released = True
            self.fail_request(rid, 'kv_memory_infeasible')
            return
        self.kv[source] += request.kv_bytes
        self.max_kv[source] = max(self.max_kv[source], self.kv[source])
        self.enqueue_common(request)

    def new_job(self, request, branch, kind, stype, sid, duration, callback, payload, sender=None, receiver=None, node=None, post_service_delay_s=0.0):
        seq = next(self.job_seq)
        self.jobs_created += 1
        job = Job(f'J{seq:012d}', request.request_id, request.stage_index, branch, kind, stype, sid, self.now, duration, request.deadline_s, callback, payload, sender, receiver, node, post_service_delay_s, seq)
        request.outstanding_jobs += 1
        return job

    def enqueue_common(self, r):
        if r.status != 'active':
            return
        if r.stage_index >= len(r.template.stages):
            self.complete_request(r.request_id)
            return
        stage = r.template.stages[r.stage_index]
        node = self.env.node(r.source)
        dur = common_workload_flops(stage) / (node.compute_gflops * 1000000000.0)
        r.common_enqueue_s = self.now
        job = self.new_job(r, -1, 'common_compute', 'compute', r.source, dur, 'COMMON_COMPLETE', {'rid': r.request_id}, node=r.source)
        self.compute[r.source].enqueue(job)
        self.max_compute_queue = max(self.max_compute_queue, len(self.compute[r.source].queue))

    def dispatch(self, rid):
        r = self.requests.get(rid)
        if r is None or r.status != 'active' or r.branches:
            return
        if self.policy in QUOTA_POLICIES and r.federation_control_stage != r.stage_index:
            r.federation_control_stage = r.stage_index
            # An explicit, aggregate coordination-delay sensitivity.  Control
            # traffic is counted separately, not silently placed on data links.
            delay = float(self.information_settings['control_round_trip_s']) if self.cfg.provider_count > 1 else 0.0
            self.federation_control_stages += int(self.cfg.provider_count > 1)
            if self.now + delay > r.deadline_s + EPS:
                self.fail_request(rid, 'control_delay_exceeds_deadline')
                return
            self.federation_control_delay_s += delay
            if delay > 0:
                self.schedule(self.now + delay, 'FEDERATION_CONTROL_COMPLETE', {'rid': rid})
                return
        stage = r.template.stages[r.stage_index]
        home = self.directory.controller(r.home_provider)
        home_view = home.local_view(self)
        choices: dict[int, list[ProviderChoice]] = {}
        quotes: list[tuple[int, str]] = []
        for branch_id, identity in enumerate(stage.identity_keys):
            local = home.select_local(
                home_view, r.source, identity, stage.hidden_state_bytes,
                expert_workload_flops(stage), self.now,
            )
            choices[branch_id] = [] if local is None else [local]

        def add_remote_choices() -> None:
            for branch_id, identity in enumerate(stage.identity_keys):
                for provider in range(self.cfg.provider_count):
                    if provider == r.home_provider:
                        continue
                    remote = self.directory.remote_choices(
                        self, r.home_provider, r.source, provider, identity,
                        stage.hidden_state_bytes, expert_workload_flops(stage), self.now,
                    )
                    choices[branch_id].extend(remote)
                    quotes.extend((provider, item.quote.quote_id) for item in remote if item.quote)

        # Experimental locality gate: avoid remote queries when a feasible
        # local Top-2 stage is already fast.  No future routing trace, request
        # completion oracle, or remote private state is consulted.
        remote_gate_open = True
        if self.policy == SELECTIVE_QUOTA_POLICY:
            local_rows = provider_choice_pairs(choices[0], choices[1])
            local_feasible = [x for x in local_rows if provider_pair_dispatch_feasible(x, r.deadline_s)]
            if local_feasible:
                local_finish = min(x[1] for x in local_feasible)
                remote_gate_open = local_finish - self.now > 0.04 + EPS
        if self.policy in ('federated_cooperative_fifo', 'federated_random_feasible_fifo', 'federated_random_gateway_legacy_fifo', QUOTA_POLICY):
            add_remote_choices()
        elif self.policy == SELECTIVE_QUOTA_POLICY:
            if remote_gate_open:
                add_remote_choices()
        elif self.policy == 'federated_local_first_fifo':
            if local_first_requires_remote(choices[0], choices[1], r.deadline_s):
                add_remote_choices()

        if not choices[0] or not choices[1]:
            for provider, quote_id in quotes:
                self.directory.controller(provider).discard(quote_id)
            self.fail_request(rid, 'exact_expert_unavailable_in_allowed_scope')
            return

        pairs = provider_choice_pairs(choices[0], choices[1])
        # Local and Eager use the deterministic pair-order key. Random samples
        # feasible pairs and uses the deterministic queue/deadline fallback
        # when no feasible pair is available.
        if self.policy in QUOTA_POLICIES:
            selected = self.select_quota_provider_pair(r, stage, pairs)
        else:
            selected = select_provider_pair(
                self.policy, pairs, r.deadline_s, self.env.seed,
                self.cfg.common_random_namespace, rid, r.stage_index,
            )
        if selected is None:
            for provider, quote_id in quotes:
                self.directory.controller(provider).discard(quote_id)
            self.fail_request(rid, 'no_admissible_expert_pair')
            return
        *_, c0, c1 = selected

        chosen = {item.quote.quote_id for item in (c0, c1) if item.quote}
        for provider, quote_id in quotes:
            if quote_id not in chosen:
                self.directory.controller(provider).discard(quote_id)
        for branch_id, choice in enumerate((c0, c1)):
            if choice.quote:
                assignment, forward_path, return_path = self.directory.materialize_remote_assignment(choice)
                target = assignment.target_node
                public = choice.quote.public_dict()
            else:
                target = choice.target_node
                public = None
                forward_path = choice.local_forward_path
                return_path = choice.local_return_path
            require(forward_path is not None and return_path is not None, 'Missing selected branch path')
            branch = Branch(branch_id, stage.identity_keys[branch_id], choice.provider, target, forward_path, return_path, public, choice.estimated_finish_s)
            if self.policy in QUOTA_POLICIES and choice.provider != r.home_provider:
                branch.quota_reservation_id = self.foreign_reservation_id(r.request_id, r.stage_index, branch_id)
            r.branches[branch_id] = branch
            decision_row = {
                'request_id': rid, 'stage_index': r.stage_index, 'branch_id': branch_id,
                'home_provider': r.home_provider, 'selected_provider': choice.provider,
                'expert_identity': branch.identity,
                'quote_id': '' if public is None else public['quote_id'],
                'quote_ingress_node': '' if public is None else public['ingress_node'],
                'quote_time_s': '' if public is None else public['quote_time_s'],
                'quote_target_exposed': 0, 'decision_time_s': self.now,
                'actual_target_node_posthoc': target,
                'forward_path': '-'.join(map(str, forward_path)),
                'return_path': '-'.join(map(str, return_path)),
            }
            self.evidence.write('decisions', decision_row)
            if self.capture_evidence:
                self.decisions.append(decision_row)
            self.evidence.cross_provider_branches += int(choice.provider != r.home_provider)
        for branch in r.branches.values():
            self.advance_branch(r, branch)

    @staticmethod
    def foreign_reservation_id(rid: int, stage_index: int, branch_id: int) -> str:
        return f'{rid}:{stage_index}:{branch_id}'

    def select_quota_provider_pair(self, r: Request, stage: Stage, pairs: list[tuple]) -> tuple | None:
        """Rank compact offers, then commit both provider-local admissions.

        No raw remote state enters the ranking.  A failed joint admission rolls
        back its unstarted reservations before trying the next provider pair.
        """
        feasible = [row for row in pairs if provider_pair_dispatch_feasible(row, r.deadline_s)]
        candidates = sorted(canonical_provider_pairs(feasible), key=deterministic_provider_pair_key)
        if self.policy == SELECTIVE_QUOTA_POLICY:
            # A local pair is always retained when feasible. Foreign work is
            # considered only when its joint-stage estimated completion improves
            # on the local pair by both 20% and at least 5 ms.
            local_rows = [x for x in candidates if all(choice.provider == r.home_provider for choice in x[-2:])]
            if local_rows:
                local_best = min(x[1] for x in local_rows)
                local_delay = max(0.0, local_best - self.now)
                required_gain = max(0.005, 0.20 * local_delay)
                candidates = [x for x in candidates if
                    all(choice.provider == r.home_provider for choice in x[-2:])
                    or local_best - x[1] >= required_gain - EPS]
        workload = expert_workload_flops(stage)
        for row in candidates:
            provisional = []
            rejected = False
            for branch_id, choice in enumerate(row[-2:]):
                if choice.provider == r.home_provider:
                    continue
                controller = self.directory.controller(choice.provider)
                view = controller.local_view(self)
                # The source path and boundary link are visible to the home
                # provider.  The remote internal path stays inside admission.
                home_view = self.directory.controller(r.home_provider).local_view(self)
                at_gateway = home_view.estimate_path_finish(choice.home_path_to_gateway, stage.hidden_state_bytes, self.now)
                at_ingress = self.estimate_path_finish((choice.home_gateway, choice.remote_ingress), stage.hidden_state_bytes, at_gateway)
                reservation_id = self.foreign_reservation_id(r.request_id, r.stage_index, branch_id)
                reason = controller.reserve_quote(view, choice.quote, reservation_id, stage.hidden_state_bytes, workload, at_ingress)
                if reason is not None:
                    rejected = True
                    break
                provisional.append((controller, reservation_id))
            if rejected:
                for controller, reservation_id in provisional:
                    require(controller.foreign_budget.release(reservation_id, self.now, cancel=True), 'Admission rollback lost a reservation')
                    controller.admission_stats['rolled_back_reservations'] += 1
                continue
            for controller, _ in provisional:
                controller.admission_stats['admitted_foreign_experts'] += 1
            return row
        # As in Local-only, local work can enter FIFO and wait for the existing
        # physical checks.  No rejected remote offer bypasses admission.
        local = [row for row in pairs if all(choice.provider == r.home_provider for choice in row[-2:])]
        return min(local, key=deterministic_provider_pair_key) if local else None

    def foreign_execution_guard_reason(self, job: Job) -> str | None:
        if self.policy not in QUOTA_POLICIES or job.kind != 'expert_compute':
            return None
        request = self.requests.get(job.request_id)
        provider = self.env.node(job.compute_node).provider
        if request is None or request.home_provider == provider:
            return None
        controller = self.directory.controller(provider)
        view = controller.local_view(self)
        reason = None
        if view.home_backlog_s(job.compute_node) > float(self.quota_settings['local_backlog_limit_s']) + EPS:
            reason = 'local_backlog_guard'
        elif not view.estimate_foreign_operation_battery(
            job.compute_node, self.now, job.duration_s,
            controller._node(job.compute_node).compute_power_w,
            float(self.quota_settings['foreign_energy_guard_fraction']),
        ):
            reason = 'foreign_energy_guard'
        if reason is not None:
            controller.admission_stats['execution_rejected_' + reason] += 1
        return reason

    def foreign_job_started(self, job: Job) -> None:
        if self.policy not in QUOTA_POLICIES or job.kind != 'expert_compute':
            return
        request = self.requests[job.request_id]
        provider = self.env.node(job.compute_node).provider
        if provider != request.home_provider:
            controller = self.directory.controller(provider)
            controller.foreign_budget.start(self.foreign_reservation_id(job.request_id, job.stage_index, job.branch_id))
            controller.admission_stats['foreign_experts_started'] += 1

    def foreign_job_terminal(self, job: Job) -> None:
        if self.policy not in QUOTA_POLICIES or job.kind != 'expert_compute':
            return
        provider = self.env.node(job.compute_node).provider
        controller = self.directory.controller(provider)
        reservation_id = self.foreign_reservation_id(job.request_id, job.stage_index, job.branch_id)
        if reservation_id not in controller.foreign_budget.reservations:
            return
        if controller.foreign_budget.release(reservation_id, self.now, cancel=job.status != 'completed'):
            controller.admission_stats['released_reservations'] += 1

    def cancel_foreign_reservations(self, r: Request) -> None:
        if self.policy not in QUOTA_POLICIES:
            return
        for branch in r.branches.values():
            if branch.quota_reservation_id is not None:
                controller = self.directory.controller(branch.provider)
                if controller.foreign_budget.release(branch.quota_reservation_id, self.now, cancel=True):
                    controller.admission_stats['cancelled_unstarted_reservations'] += 1

    def quota_summary(self) -> dict:
        rows = []
        totals = Counter()
        for provider in range(self.cfg.provider_count):
            controller = self.directory.controller(provider)
            controller.foreign_budget.advance(self.now)
            stats = dict(sorted(controller.admission_stats.items()))
            rows.append({'provider': provider, 'counters': stats, 'budget': controller.foreign_budget.summary()})
            for key, value in stats.items():
                if key == 'maximum_cached_quote_age_s':
                    totals[key] = max(totals[key], value)
                else:
                    totals[key] += value
        control_messages = 2 * (totals['fresh_quote_queries'] + totals['admission_revalidations'])
        return {
            'quota_settings': self.quota_settings,
            'information_settings': self.information_settings,
            'provider_rows': rows,
            'totals': dict(sorted(totals.items())),
            'control_stages': self.federation_control_stages,
            'imposed_control_delay_sum_s': self.federation_control_delay_s,
            'analytical_control_message_count': control_messages,
            'analytical_control_bytes': control_messages * int(self.information_settings['control_message_bytes']),
            'control_accounting_scope': 'quote_query_reply_and_admission_request_reply_only',
            'control_delay_model': 'fixed_aggregate_per_stage_coordination_delay',
            'control_traffic_uses_data_links': False,
            'control_energy_modeled': False,
            'protection_scope': 'foreign_compute_admission_and_execution_guards_no_local_SLA_guarantee',
        }

    def advance_branch(self, r, b):
        if r.status != 'active':
            return
        path = b.forward if b.direction == 'forward' else b.ret
        if b.path_index < len(path) - 1:
            sender, receiver = (path[b.path_index], path[b.path_index + 1])
            link = self.network.by_key[min(sender, receiver), max(sender, receiver)]
            stage = r.template.stages[r.stage_index]
            dur = stage.hidden_state_bytes * 8 / (link.bandwidth_mbps * 1000000.0)
            job = self.new_job(r, b.branch_id, 'tx_rx', 'link', link.link_id, dur, 'LINK_SERIALIZED', {'rid': r.request_id, 'branch': b.branch_id}, sender, receiver, post_service_delay_s=link.propagation_s)
            self.links[link.link_id].enqueue(job)
            self.max_link_queue = max(self.max_link_queue, len(self.links[link.link_id].queue))
            return
        if b.direction == 'forward':
            stage = r.template.stages[r.stage_index]
            node = self.env.node(b.target)
            dur = expert_workload_flops(stage) / (node.compute_gflops * 1000000000.0)
            job = self.new_job(r, b.branch_id, 'expert_compute', 'compute', b.target, dur, 'EXPERT_COMPLETE', {'rid': r.request_id, 'branch': b.branch_id}, node=b.target)
            self.compute[b.target].enqueue(job)
            self.max_compute_queue = max(self.max_compute_queue, len(self.compute[b.target].queue))
        else:
            self.schedule(self.now, 'BRANCH_COMPLETE', {'rid': r.request_id, 'branch': b.branch_id})

    def link_arrival(self, p):
        r = self.requests.get(p['rid'])
        if r is None or r.status != 'active':
            return
        b = r.branches[p['branch']]
        b.path_index += 1
        self.advance_branch(r, b)

    def branch_complete(self, p):
        r = self.requests.get(p['rid'])
        if r is None or r.status != 'active':
            return
        r.branches[p['branch']].completed_s = self.now
        self.schedule(self.now, 'JOIN', {'rid': r.request_id})

    def join(self, rid):
        r = self.requests.get(rid)
        if r is None or r.status != 'active' or len(r.branches) != 2 or any((x.completed_s is None for x in r.branches.values())):
            return
        stage = r.template.stages[r.stage_index]
        a, b = (r.branches[0], r.branches[1])
        transaction_row = {'request_id': rid, 'stage_index': r.stage_index, 'logical_group_index': stage.logical_group_index, 'layer_id': stage.layer_id, 'phase': stage.phase, 'expert_a': stage.expert_ids[0], 'expert_b': stage.expert_ids[1], 'provider_a': a.provider, 'provider_b': b.provider, 'target_a': a.target, 'target_b': b.target, 'common_enqueue_s': r.common_enqueue_s, 'common_start_s': r.common_start_s, 'common_finish_s': r.common_finish_s, 'branch_a_complete_s': a.completed_s, 'branch_b_complete_s': b.completed_s, 'join_s': self.now}
        self.evidence.write('transactions', transaction_row)
        if self.capture_evidence:
            self.transactions.append(transaction_row)
        self.evidence.stages_completed += 1
        r.stage_index += 1
        r.branches = {}
        r.common_enqueue_s = r.common_start_s = r.common_finish_s = None
        self.enqueue_common(r)

    def job_nodes(self, job):
        return (job.compute_node,) if job.server_type == 'compute' else (job.sender, job.receiver)

    def job_battery_safe(self, job):
        b = self.cfg.raw['battery']
        if job.server_type == 'compute':
            node = self.env.node(job.compute_node)
            return self.ledgers[node.node].can_start(self.now, job.duration_s, node.compute_power_w)
        return self.ledgers[job.sender].can_start(self.now, job.duration_s, float(b['tx_power_w'])) and self.ledgers[job.receiver].can_start(self.now, job.duration_s, float(b['rx_power_w']))

    def start_power(self, job):
        if job.server_type == 'compute':
            node = self.env.node(job.compute_node)
            self.ledgers[node.node].start(job.job_id, self.now, job.duration_s, node.compute_power_w)
        else:
            b = self.cfg.raw['battery']
            self.ledgers[job.sender].start(job.job_id + ':tx', self.now, job.duration_s, float(b['tx_power_w']))
            self.ledgers[job.receiver].start(job.job_id + ':rx', self.now, job.duration_s, float(b['rx_power_w']))

    def stop_power(self, job):
        if job.server_type == 'compute':
            ledger = self.ledgers[job.compute_node]
            ledger.stop(job.job_id, self.now)
            ledger.compute_energy_wh += self.env.node(job.compute_node).compute_power_w * job.duration_s / 3600
            self.wake_node(job.compute_node)
        else:
            b = self.cfg.raw['battery']
            a = self.ledgers[job.sender]
            z = self.ledgers[job.receiver]
            a.stop(job.job_id + ':tx', self.now)
            z.stop(job.job_id + ':rx', self.now)
            a.tx_energy_wh += float(b['tx_power_w']) * job.duration_s / 3600
            z.rx_energy_wh += float(b['rx_power_w']) * job.duration_s / 3600
            self.wake_node(job.sender)
            self.wake_node(job.receiver)

    def wake_node(self, node):
        self.schedule(self.now, 'SERVER_TRY', {'kind': 'compute', 'sid': node})
        for _, link in self.network.adj[node]:
            self.schedule(self.now, 'SERVER_TRY', {'kind': 'link', 'sid': link.link_id})

    def on_job_complete(self, job):
        r = self.requests[job.request_id]
        activity_row = {'job_id': job.job_id, 'request_id': job.request_id, 'stage_index': job.stage_index, 'branch_id': job.branch_id, 'kind': job.kind, 'server_type': job.server_type, 'server_id': job.server_id, 'sender': '' if job.sender is None else job.sender, 'receiver': '' if job.receiver is None else job.receiver, 'compute_node': '' if job.compute_node is None else job.compute_node, 'enqueue_s': job.enqueue_s, 'start_s': job.start_s, 'finish_s': job.finish_s, 'duration_s': job.duration_s, 'post_service_delay_s': job.post_service_delay_s, 'fifo_sequence': job.sequence}
        self.evidence.write('activities', activity_row)
        if self.capture_evidence:
            self.activities.append(activity_row)
        self.on_job_terminal(job)
        if r.status != 'active':
            return
        if job.callback == 'COMMON_COMPLETE':
            r.common_start_s = job.start_s
            r.common_finish_s = job.finish_s
            self.dispatch(r.request_id)
        elif job.callback == 'LINK_SERIALIZED':
            link = self.env.links[job.server_id]
            self.schedule(self.now + link.propagation_s, 'LINK_ARRIVAL', job.payload)
        elif job.callback == 'EXPERT_COMPLETE':
            branch = r.branches[job.branch_id]
            branch.direction = 'return'
            branch.path_index = 0
            self.advance_branch(r, branch)
        else:
            raise RuntimeError('Unknown callback')

    def job_row(self, job):
        return {
            'job_id': job.job_id,
            'request_id': job.request_id,
            'stage_index': job.stage_index,
            'branch_id': job.branch_id,
            'kind': job.kind,
            'server_type': job.server_type,
            'server_id': job.server_id,
            'enqueue_s': job.enqueue_s,
            'start_s': '' if job.start_s is None else job.start_s,
            'finish_s': '' if job.finish_s is None else job.finish_s,
            'cancel_s': '' if job.cancel_s is None else job.cancel_s,
            'duration_s': job.duration_s,
            'post_service_delay_s': job.post_service_delay_s,
            'status': job.status,
            'fifo_sequence': job.sequence,
        }

    def request_row(self, r):
        return {
            'request_id': r.request_id,
            'arrival_s': r.arrival_s,
            'deadline_s': r.deadline_s,
            'source_node': r.source,
            'home_provider': r.home_provider,
            'template_id': r.template.template_id,
            'trace_id': r.template.trace_id,
            'status': r.status,
            'failure_reason': r.failure_reason,
            'completion_s': r.completion_s,
            'latency_s': '' if r.completion_s is None else r.completion_s - r.arrival_s,
            'stages_completed': r.stage_index,
            'stages_total': len(r.template.stages),
            'kv_bytes': r.kv_bytes,
            'kv_released': int(r.kv_released),
        }

    def on_job_terminal(self, job):
        require(job.job_id in self.jobs, f'Missing live job {job.job_id}')
        self.foreign_job_terminal(job)
        self.evidence.write_terminal_job(job.sequence, self.job_row(job))
        if not self.capture_evidence:
            self.jobs.pop(job.job_id)
        r = self.requests.get(job.request_id)
        if r:
            r.outstanding_jobs -= 1
            require(r.outstanding_jobs >= 0, 'Negative outstanding jobs')
            self.maybe_release_kv(r)

    def fail_request(self, rid, reason):
        r = self.requests.get(rid)
        if r is None or r.status != 'active':
            return
        r.status = 'failed'
        r.failure_reason = reason
        r.completion_s = self.now
        self.cancel_foreign_reservations(r)
        for server in list(self.compute.values()) + list(self.links.values()):
            server.cancel_request(rid)
        self.maybe_release_kv(r)

    def complete_request(self, rid):
        r = self.requests[rid]
        if r.status != 'active':
            return
        r.status = 'completed' if self.now <= r.deadline_s + EPS else 'failed'
        r.failure_reason = '' if r.status == 'completed' else 'late_completion'
        r.completion_s = self.now
        self.maybe_release_kv(r)

    def finalize_request(self, r):
        if r.result_written:
            return
        require(r.status != 'active' and r.outstanding_jobs == 0 and r.kv_released, 'Request finalized before terminal state')
        self.evidence.write('requests', self.request_row(r))
        self.evidence.requests_completed += int(r.status == 'completed')
        self.evidence.requests_failed += int(r.status == 'failed')
        r.result_written = True
        if not self.capture_evidence:
            self.requests.pop(r.request_id, None)

    def maybe_release_kv(self, r):
        if r.status == 'active' or r.outstanding_jobs:
            return
        if not r.kv_released:
            self.kv[r.source] -= r.kv_bytes
            require(self.kv[r.source] >= 0, 'Negative KV')
            r.kv_released = True
        self.finalize_request(r)

    def estimate_compute_finish(self, node, workload, ready):
        return max(ready, self.compute[node].estimated_available(self.now)) + workload / (self.env.node(node).compute_gflops * 1000000000.0)

    def estimate_path_finish(self, path, payload, ready):
        t = ready
        for link in self.network.path_links(path):
            t = max(t, self.links[link.link_id].estimated_available(self.now)) + payload * 8 / (link.bandwidth_mbps * 1000000.0) + link.propagation_s
        return t

    def estimate_operation_battery(self, node, start, duration, power):
        ledger = self.ledgers[node]
        ledger.advance_to(self.now)
        start = max(start, self.now)
        return ledger.predict_min(start, start + duration, power) >= ledger.reserve_wh + ledger.admission_guard_wh

    def estimate_foreign_operation_battery(self, node, start, duration, power, guard_fraction):
        ledger = self.ledgers[node]
        ledger.advance_to(self.now)
        start = max(start, self.now)
        threshold = ledger.reserve_wh + float(guard_fraction) * ledger.capacity_wh + ledger.admission_guard_wh
        return ledger.predict_min(start, start + duration, power) >= threshold

    def local_home_backlog_s(self, node: int, provider: int) -> float:
        require(self.env.node(node).provider == provider, 'Home backlog requested outside provider')
        server = self.compute[node]
        backlog = 0.0
        jobs = list(server.queue)
        if server.active is not None:
            jobs.append(server.active)
        for job in jobs:
            request = self.requests.get(job.request_id)
            if request is None or request.status != 'active' or request.home_provider != provider:
                continue
            backlog += max(0.0, job.finish_s - self.now) if job.status == 'active' else job.duration_s
        return backlog

    def terminal_checks(self):
        require(self.horizon_seen, 'Missing safety horizon')
        if self.policy in QUOTA_POLICIES:
            for provider in range(self.cfg.provider_count):
                controller = self.directory.controller(provider)
                controller.foreign_budget.check()
                require(not controller.foreign_budget.reservations, 'Foreign-work reservation leak')
                require(not controller.assignments, 'Unconsumed foreign quote handles remain')
        if self.capture_evidence:
            require(all(request.status != 'active' for request in self.requests.values()), 'Active request remains')
            require(all(job.status in ('completed', 'cancelled') for job in self.jobs.values()), 'Nonterminal captured job remains')
        else:
            require(not self.requests, f'Live requests remain: {len(self.requests)}')
            require(not self.jobs, f'Live jobs remain: {len(self.jobs)}')
        require(all(server.active is None and not server.queue for server in self.compute.values()), 'Compute not empty')
        require(all(server.active is None and not server.queue for server in self.links.values()), 'Link not empty')
        require(all(not ledger.active for ledger in self.ledgers.values()), 'Active power leak')
        require(self.evidence.terminal_job_pending_rows == 0, f'Unflushed terminal jobs remain: {self.evidence.terminal_job_pending_rows}')
        if self.evidence.mode == 'full':
            require(self.evidence.terminal_job_next_sequence == self.jobs_created, 'Terminal job stream sequence/accounting mismatch')
        else:
            n = self.jobs_created
            require(self.evidence.terminal_job_seen == n, 'Compact terminal job accounting mismatch')
            require(self.evidence.row_counts()['jobs'] == n, 'Compact terminal job row-count mismatch')
            require(self.evidence.terminal_job_sequence_sum == n * (n - 1) // 2, 'Compact terminal job sequence-sum mismatch')
            require(self.evidence.terminal_job_sequence_sum_squares == n * (n - 1) * (2 * n - 1) // 6, 'Compact terminal job sequence-square mismatch')
            # XOR of [0,n) repeats every four values.
            m = n - 1
            expected_xor = (m, 1, m + 1, 0)[m & 3] if n else 0
            require(self.evidence.terminal_job_sequence_xor == expected_xor, 'Compact terminal job sequence-XOR mismatch')
            require(self.evidence.terminal_job_pending_memory_bytes == 0, 'Compact terminal job reorder byte count not zero')
        require(all(value == 0 for value in self.kv.values()), 'KV leak')
        require(all(ledger.min_energy_wh >= -ledger.runtime_energy_tolerance_wh for ledger in self.ledgers.values()), 'Physical battery depletion')
        require(all(ledger.first_active_reserve_violation is None for ledger in self.ledgers.values()), 'Reserve violation during active operation')
        require(self.evidence.requests_arrived == self.total_request_count, 'Arrival accounting mismatch')
        require(self.evidence.requests_completed + self.evidence.requests_failed == self.total_request_count, 'Request result accounting mismatch')

    def write_outputs(self, out, metadata):
        out = pathlib.Path(out).resolve()
        require(out == self.evidence.output_dir.resolve(), 'Policy output directory mismatch')
        battery_rows = []
        for node_id, ledger in sorted(self.ledgers.items()):
            row = {
                'node': node_id,
                'provider': self.env.node(node_id).provider,
                'final_energy_wh': ledger.energy_wh,
                'minimum_energy_wh': ledger.min_energy_wh,
                'minimum_energy_time_s': ledger.min_energy_time_s,
                'reserve_wh': ledger.reserve_wh,
                'minimum_reserve_margin_wh': ledger.min_energy_wh - ledger.reserve_wh,
                'minimum_active_energy_wh': '' if math.isinf(ledger.min_active_energy_wh) else ledger.min_active_energy_wh,
                'minimum_active_energy_time_s': '' if ledger.min_active_energy_time_s is None else ledger.min_active_energy_time_s,
                'minimum_active_reserve_margin_wh': '' if math.isinf(ledger.min_active_energy_wh) else ledger.min_active_energy_wh - ledger.reserve_wh,
                'first_below_reserve_time_s': '' if ledger.first_below_reserve is None else ledger.first_below_reserve['time_s'],
                'compute_energy_wh': ledger.compute_energy_wh,
                'tx_energy_wh': ledger.tx_energy_wh,
                'rx_energy_wh': ledger.rx_energy_wh,
                'background_energy_wh': ledger.background_energy_wh,
                'solar_energy_wh': ledger.solar_energy_wh,
            }
            battery_rows.append(row)
            self.evidence.write('battery', row)
        paper_summary, provider_rows, node_rows, link_rows = self.evidence.paper_rows(self, battery_rows)
        stats = self.evidence.close(self)
        counts = {name: item['row_count'] for name, item in stats.items()}
        digests = {name: item['semantic_sha256'] for name, item in stats.items() if item.get('semantic_sha256') is not None}
        aggregate_paths = {
            'provider_summary': out / 'provider_summary.csv.gz',
            'node_summary': out / 'node_summary.csv.gz',
            'link_summary': out / 'link_summary.csv.gz',
        }
        write_gzip_csv(aggregate_paths['provider_summary'], provider_rows)
        write_gzip_csv(aggregate_paths['node_summary'], node_rows)
        write_gzip_csv(aggregate_paths['link_summary'], link_rows)
        atomic_write_json(out / 'paper_summary.json', paper_summary)
        aggregate_digests = {name: gzip_csv_stream_sha256(path) for name, path in aggregate_paths.items()}
        aggregate_durable_bytes = {name: path.stat().st_size for name, path in aggregate_paths.items()}
        compact_attestation = {
            'evidence_mode': self.evidence.mode,
            'durable_streams': sorted(PolicyEvidence.FULL_STREAMS if self.evidence.mode == 'full' else PolicyEvidence.COMPACT_DURABLE_STREAMS),
            'digest_only_streams': [],
            'unpersisted_unhashed_streams': [] if self.evidence.mode == 'full' else sorted(PolicyEvidence.FULL_STREAMS - PolicyEvidence.COMPACT_DURABLE_STREAMS),
            'stream_digests': digests,
            'stream_digest_scope': ('all_streams' if self.evidence.mode == 'full' else 'durable_streams_only'),
            'unpersisted_unhashed_streams': [] if self.evidence.mode == 'full' else sorted(PolicyEvidence.FULL_STREAMS - PolicyEvidence.COMPACT_DURABLE_STREAMS),
            'stream_row_counts': counts,
            'stream_durable_bytes': {name: item['bytes'] for name, item in stats.items()},
            'paper_summary_sha256': sha256_json(paper_summary),
            'aggregate_stream_digests': aggregate_digests,
            'aggregate_stream_durable_bytes': aggregate_durable_bytes,
            'provider_summary_rows': len(provider_rows),
            'node_summary_rows': len(node_rows),
            'link_summary_rows': len(link_rows),
        }
        atomic_write_json(out / 'COMPACT_EVIDENCE_ATTESTATION.json', compact_attestation)
        summary = {
            **metadata,
            'policy': self.policy,
            'request_count': counts['requests'],
            'completed_requests': self.evidence.requests_completed,
            'failed_requests': self.evidence.requests_failed,
            'completion_rate': self.evidence.requests_completed / max(1, counts['requests']),
            'transaction_count': counts['transactions'],
            'activity_count': counts['activities'],
            'job_count': counts['jobs'],
            'queue_event_count': counts['queue_events'],
            'decision_count': counts['decisions'],
            'cross_provider_branch_count': self.evidence.cross_provider_branches,
            'max_compute_queue': self.max_compute_queue,
            'max_link_queue': self.max_link_queue,
            'max_kv_used_bytes': max(self.max_kv.values(), default=0),
            'minimum_battery_margin_wh': min(row['minimum_reserve_margin_wh'] for row in battery_rows),
            'minimum_active_battery_margin_wh': min((row['minimum_active_reserve_margin_wh'] for row in battery_rows if row['minimum_active_reserve_margin_wh'] != ''), default=''),
            'nodes_below_reserve_count': sum(row['minimum_reserve_margin_wh'] < 0 for row in battery_rows),
            'terminal_kv_bytes': sum(self.kv.values()),
            'stream_digests': digests,
            'stream_digest_scope': ('all_streams' if self.evidence.mode == 'full' else 'durable_streams_only'),
            'unpersisted_unhashed_streams': [] if self.evidence.mode == 'full' else sorted(PolicyEvidence.FULL_STREAMS - PolicyEvidence.COMPACT_DURABLE_STREAMS),
            'stream_row_counts': counts,
            'stream_compressed_bytes': {name: item['bytes'] for name, item in stats.items()},
            'controller_assignments': self.env.controllers,
            'information_model': 'provider_private_state_remote_compact_quotes',
            'resource_discipline': 'strict_nonpreemptive_fifo',
            'future_resource_reservations': False,
            'rerouting_after_dispatch': False,
            'battery_admission_rule': 'compositional_latest_active_finish_reserve_guard',
            'active_minimum_evidence_rule': 'durable_active_interval_boundary_exact_energy_hysteretic_time_1e-9_wh',
            'battery_admission_guard_wh': float(self.cfg.raw['battery']['operation_admission_guard_wh']),
            'battery_runtime_energy_tolerance_wh': float(self.cfg.raw['battery']['runtime_energy_tolerance_wh']),
            'battery_crossing_time_tolerance_s': float(self.cfg.raw['battery']['crossing_time_tolerance_s']),
            'first_below_reserve_definition': 'linear_interpolated_exact_reserve_crossing',
            'idle_below_reserve_allowed': True,
            'deadline_start_rule': 'service_and_propagation_must_finish_by_request_deadline',
            'evidence_mode': self.evidence.mode,
            'evidence_architecture': ('incremental_gzip_semantic_hash_bounded_live_state' if self.evidence.mode == 'full' else 'compact_sufficient_statistics_count_only_high_volume_streams'),
            'terminal_job_ordering_spool': ('temporary_sqlite_sequence_index' if self.evidence.mode == 'full' else 'not_applicable_count_only'),
            'terminal_job_spool_peak_rows': self.evidence.terminal_job_peak_rows,
            'terminal_job_spool_peak_bytes': self.evidence.terminal_job_peak_bytes,
            'compact_terminal_job_reorder_peak_memory_bytes': self.evidence.terminal_job_reorder_peak_memory_bytes,
            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'simulation_elapsed_wall_s': time.monotonic() - self.evidence.started_wall_s,
        }
        summary['paper_summary_sha256'] = sha256_json(paper_summary)
        if self.policy in QUOTA_POLICIES:
            summary['federation_policy'] = ('MPO-MoE (quota-protected federation)' if self.policy == QUOTA_POLICY else 'MPO-MoE locality-gated diagnostic')
            if self.policy == SELECTIVE_QUOTA_POLICY:
                summary['diagnostic_selection_rule'] = {'local_stage_trigger_s': 0.04, 'minimum_remote_gain_fraction': 0.20, 'minimum_remote_gain_s': 0.005}
            summary['foreign_compute_budget_reservations'] = True
            summary['future_execution_slots_reserved'] = False
            summary['foreign_admission_may_be_revoked_before_compute'] = True
            summary['revision_policy_settings'] = {'quota': self.quota_settings, 'information': self.information_settings}
            summary['control_traffic_model'] = 'analytical_bytes_and_fixed_per_stage_delay_no_link_or_energy_load'
        elif self.policy == 'federated_random_feasible_fifo':
            summary['random_selection_unit'] = 'uniform_feasible_provider_id_pairs_then_deterministic_gateway_choice'
        elif self.policy == 'federated_random_gateway_legacy_fifo':
            summary['random_selection_unit'] = 'archived_uniform_feasible_gateway_option_pairs'
        summary['aggregate_stream_digests'] = aggregate_digests
        summary['aggregate_stream_durable_bytes'] = aggregate_durable_bytes
        summary['retained_evidence_bytes'] = sum(item['bytes'] for item in stats.values()) + sum(aggregate_durable_bytes.values()) + (out / 'paper_summary.json').stat().st_size
        summary['digest_only_row_count'] = 0
        summary['unpersisted_unhashed_row_count'] = sum(counts[name] for name in PolicyEvidence.FULL_STREAMS - PolicyEvidence.COMPACT_DURABLE_STREAMS) if self.evidence.mode == 'compact' else 0
        summary['provider_summary_row_count'] = len(provider_rows)
        summary['node_summary_row_count'] = len(node_rows)
        summary['link_summary_row_count'] = len(link_rows)
        summary['semantic_digest'] = sha256_json({key: summary[key] for key in sorted(summary) if key not in ('semantic_digest', 'peak_rss_kib', 'simulation_elapsed_wall_s', 'terminal_job_spool_peak_rows', 'terminal_job_spool_peak_bytes', 'compact_terminal_job_reorder_peak_memory_bytes')})
        atomic_write_json(out / 'summary.json', summary)
        (out / 'POLICY_COMPLETE').write_text('complete\n', encoding='utf-8')
        return summary

