"""Instance-local diagnostic interventions on the source-verified MPO simulator.

The base source is never edited.  This module is part of a NEW composite
experiment, including when it reuses an existing engine policy identifier.
No observer method advances a battery ledger or quota budget.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import importlib
import inspect
import json
from pathlib import Path
from types import MethodType


QUOTA_POLICY = 'federated_quota_protected_fifo'
ARM_POLICIES = {
    'local': 'provider_local_fifo',
    'random': 'federated_random_feasible_fifo',
    'lf': 'federated_local_first_fifo',
    'eager': 'federated_cooperative_fifo',
    'mpo': QUOTA_POLICY,
    'mpo_4q': QUOTA_POLICY,
    'mpo_lf_4q': QUOTA_POLICY,
    'mpo_home12_lf': QUOTA_POLICY,
    'mpo_no_import12': QUOTA_POLICY,
    'mpo_home12_lf_no_import12': QUOTA_POLICY,
}
COUNTER_NAMES = (
    'quote_calls', 'fresh_quote_queries', 'cached_quote_uses', 'quote_no_offer',
    'admission_attempts', 'admission_rejections', 'admitted_branch_reservations',
    'dispatched_stages', 'selected_foreign_branches',
    'local_gate_skipped_remote_calls', 'local_gate_closed_stages',
    'max_fresh_queries_in_one_dispatch', 'battery_unsafe_checks_all_jobs',
    'dispatch_attempts_with_local_evaluation',
)
DETAIL_REQUEST_LIMIT = 4
DETAIL_ROW_LIMIT_PER_REQUEST = 10000
BLOCK_DETAIL_LIMIT_PER_REQUEST = 3


def _parameters(obj, name, expected):
    actual = tuple(inspect.signature(getattr(obj, name)).parameters)
    if actual != tuple(expected):
        raise RuntimeError(f'Unsupported base API {name}: {actual!r}; expected {tuple(expected)!r}')


def verify_compatible(sim):
    """Fail closed on the signatures used by this overlay, before simulation."""
    _parameters(sim, 'dispatch', ('rid',))
    _parameters(sim, 'job_battery_safe', ('job',))
    _parameters(sim, 'fail_request', ('rid', 'reason'))
    _parameters(sim, 'record_queue_event', ('server', 'event', 'job'))
    _parameters(sim.directory, 'remote_choices',
                ('estimator', 'home', 'source', 'remote', 'identity', 'payload', 'workload', 'ready'))
    _parameters(sim.evidence, 'write', ('stream', 'row'))
    for controller in sim.directory._controllers.values():
        _parameters(controller, 'select_local', ('state', 'source', 'identity', 'payload', 'workload', 'ready'))
        _parameters(controller, 'quote',
                    ('state', 'ingress', 'identity', 'payload', 'workload', 'expected_ingress', 'requesting_provider'))
        _parameters(controller, 'reserve_quote',
                    ('state', 'quote', 'reservation_id', 'payload', 'workload', 'expected_ingress'))
        _parameters(controller, 'foreign_guard_reason', ('state', 'target', 'workload', 'ready'))
    if sim.now != 0.0 or sim.requests or sim.events:
        raise RuntimeError('Install diagnostic overlay on a fresh, unstarted Simulator')
    return True


class DiagnosticOverlay:
    def __init__(self, sim, arm, diagnostic_dir):
        if arm not in ARM_POLICIES or sim.policy != ARM_POLICIES[arm]:
            raise ValueError('Diagnostic arm and Simulator policy do not match')
        if getattr(sim, '_mpo_diagnostic_overlay', None) is not None:
            raise RuntimeError('An overlay is already installed on this Simulator')
        verify_compatible(sim)
        self.engine = importlib.import_module('fedmoe.engine')
        self.controllers = importlib.import_module('fedmoe.controllers')
        self.environment = importlib.import_module('fedmoe.environment')
        self.sim, self.arm = sim, arm
        self.output = Path(diagnostic_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        trace_path = self.output / 'sparse_causal_trace.jsonl.gz'
        if trace_path.exists() or (self.output / 'diagnostic_metrics.json').exists():
            raise FileExistsError('Diagnostic output already exists')
        self.trace = gzip.open(trace_path, 'wt', encoding='utf-8')
        self.counters = Counter({key: 0 for key in COUNTER_NAMES})
        self.by_provider = {p: Counter({key: 0 for key in COUNTER_NAMES[:7]})
                            for p in range(sim.cfg.provider_count)}
        self.admission_reasons = Counter()
        self.context = None
        self.dispatch_query_histogram = Counter()
        self.blocked = {}
        self.detail_counts = Counter()
        self.detail_censored = Counter()
        self.last_dispatch = {}
        self.trace_rows = 0
        self.closed = False
        self.metrics = None
        self.p1_ids = tuple(rid for rid, arrival in enumerate(sim.arrivals)
                            if sim.env.node(arrival.source_node).provider == 1)
        self.detail_ids = frozenset(self.p1_ids[:DETAIL_REQUEST_LIMIT])
        self.p1 = {rid: {
            'request_id': rid, 'home_provider': 1,
            'activity_wait_s_sum': 0.0, 'activity_service_s_sum': 0.0,
            'activity_wait_s_by_resource_location': {},
            'battery_blocked_head_interval_s_sum': 0.0,
            'battery_blocked_head_interval_count': 0,
            'battery_block_detail_rows': 0,
            'selected_foreign_branches': 0, 'selected_branches': 0,
            'status': 'unobserved', 'failure_reason': '',
        } for rid in self.p1_ids}
        self._install()
        sim._mpo_diagnostic_overlay = self

    def _write(self, kind, data, *, detailed=False):
        rid = data.get('request_id')
        if detailed:
            if rid not in self.detail_ids:
                return
            if self.detail_counts[rid] >= DETAIL_ROW_LIMIT_PER_REQUEST:
                self.detail_censored[rid] += 1
                return
            self.detail_counts[rid] += 1
        self.trace.write(json.dumps({'event': kind, 'time_s': self.sim.now, **data},
                                    sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
        self.trace_rows += 1

    def _inc(self, key, value=1, provider=None):
        self.counters[key] += value
        if provider is not None:
            self.by_provider[provider][key] += value

    def _install(self):
        sim = self.sim
        original_dispatch = sim.dispatch

        def dispatch(_sim, rid):
            request = _sim.requests.get(rid)
            previous = self.context
            self.context = None if request is None else {
                'request': request, 'locals': {}, 'gate_checked': False,
                'gate_closed': False, 'fresh_queries': 0, 'decision_seen': False,
            }
            try:
                result = original_dispatch(rid)
                ctx = self.context
                if ctx is not None and ctx['locals']:
                    self._inc('dispatch_attempts_with_local_evaluation')
                    count = ctx['fresh_queries']
                    self.dispatch_query_histogram[count] += 1
                    self.counters['max_fresh_queries_in_one_dispatch'] = max(
                        self.counters['max_fresh_queries_in_one_dispatch'], count)
                if ctx is not None and ctx['decision_seen']:
                    self._inc('dispatched_stages')
                    count = ctx['fresh_queries']
                    if rid in self.p1:
                        snapshot = {
                            'request_id': rid, 'stage_index': request.stage_index,
                            'deadline_s': request.deadline_s, 'decision_time_s': _sim.now,
                            'local_choices': {identity: None if choice is None else {
                                'estimated_finish_s': choice.estimated_finish_s,
                                'battery_feasible': bool(choice.battery_feasible),
                                'target_node': choice.target_node,
                            } for identity, choice in ctx['locals'].items()},
                            'fresh_queries': count,
                            'selected_branches': [{
                                'branch_id': branch.branch_id, 'provider': branch.provider,
                                'target': branch.target, 'estimated_finish_s': branch.estimated_finish_s,
                                'forward': list(branch.forward), 'return': list(branch.ret),
                                'forward_provider_owners': [_sim.env.node(n).provider for n in branch.forward],
                            } for branch in request.branches.values()],
                        }
                        # One bounded record per P1 request, independent of
                        # detailed-stream selection or its row cap.  Retain
                        # the most recent successful dispatch for a later
                        # failure at a common compute or branch operation.
                        self.last_dispatch[rid] = snapshot
                        self._write('dispatch_predictions', snapshot, detailed=True)
                return result
            finally:
                self.context = previous

        sim.dispatch = MethodType(dispatch, sim)
        for controller in sim.directory._controllers.values():
            self._wrap_controller(controller)

        original_remote = sim.directory.remote_choices

        def remote_choices(directory, estimator, home, source, remote, identity, payload, workload, ready):
            ctx = self.context
            gated_home = self.arm == 'mpo_lf_4q' or (
                self.arm in ('mpo_home12_lf', 'mpo_home12_lf_no_import12') and home in (1, 2))
            if gated_home:
                if ctx is None or ctx['request'].home_provider != home:
                    raise RuntimeError('Requester gate lacks dispatch context')
                if not ctx['gate_checked']:
                    request = ctx['request']
                    identities = request.template.stages[request.stage_index].identity_keys
                    if not all(key in ctx['locals'] for key in identities):
                        raise RuntimeError('Base dispatch did not expose both local choices before remote discovery')
                    left, right = (ctx['locals'][key] for key in identities)
                    ctx['gate_closed'] = not self.engine.local_first_requires_remote(
                        [] if left is None else [left], [] if right is None else [right], request.deadline_s)
                    ctx['gate_checked'] = True
                    if ctx['gate_closed']:
                        self._inc('local_gate_closed_stages')
                if ctx['gate_closed']:
                    self._inc('local_gate_skipped_remote_calls')
                    return ()
            if self.arm not in ('mpo_4q', 'mpo_lf_4q'):
                return original_remote(estimator, home, source, remote, identity, payload, workload, ready)
            # Rank entrances using home-owned paths and the public boundary
            # only. No remote controller quote/private state is inspected
            # before the single entrance has been selected.
            home_controller = directory.controller(home)
            home_view = home_controller.local_view(estimator)
            candidates = []
            for link in self.environment.boundary_links(sim.env, home, remote):
                gateway, ingress = ((link.u, link.v) if sim.env.node(link.u).provider == home
                                    else (link.v, link.u))
                path = home_controller.network.shortest_path(
                    source, gateway, payload, set(home_controller.node_set))
                at_gateway = home_view.estimate_path_finish(path, payload, ready)
                at_ingress = estimator.estimate_path_finish((gateway, ingress), payload, at_gateway)
                candidates.append((at_ingress, gateway, ingress, link.link_id, path))
            if not candidates:
                return ()
            at_ingress, gateway, ingress, _, path = min(candidates)
            remote_controller = directory.controller(remote)
            quote = remote_controller.quote(remote_controller.local_view(estimator), ingress,
                                            identity, payload, workload, at_ingress,
                                            requesting_provider=home)
            if quote is None:
                return ()  # No hidden second probe on rejection/unavailability.
            after_remote = at_ingress + quote.estimated_internal_delay_s
            back_home = estimator.estimate_path_finish((ingress, gateway), payload, after_remote)
            finish = home_view.estimate_path_finish(tuple(reversed(path)), payload, back_home)
            return (self.controllers.ProviderChoice(
                provider=remote, target_node=None, quote=quote, estimated_finish_s=finish,
                battery_feasible=quote.battery_feasible, home_path_to_gateway=path,
                home_gateway=gateway, remote_ingress=ingress,
            ),)

        sim.directory.remote_choices = MethodType(remote_choices, sim.directory)
        original_write = sim.evidence.write

        def evidence_write(_evidence, stream, row):
            self._observe_evidence(stream, row)
            return original_write(stream, row)

        sim.evidence.write = MethodType(evidence_write, sim.evidence)
        original_queue = sim.record_queue_event

        def record_queue_event(_sim, server, event, job):
            self._queue_event(server, event, job)
            return original_queue(server, event, job)

        sim.record_queue_event = MethodType(record_queue_event, sim)
        original_battery = sim.job_battery_safe

        def job_battery_safe(_sim, job):
            safe = original_battery(job)
            if safe:
                self._close_block(job.job_id, 'became_safe')
            else:
                self._inc('battery_unsafe_checks_all_jobs')
                self._battery_blocked(job)
            return safe

        sim.job_battery_safe = MethodType(job_battery_safe, sim)
        original_fail = sim.fail_request

        def fail_request(_sim, rid, reason):
            request = _sim.requests.get(rid)
            if rid in self.p1 and request is not None and request.status == 'active':
                self._write('failure_snapshot', self._failure_snapshot(request, reason))
                self._close_waiter(rid, 'request_failed')
            return original_fail(rid, reason)

        sim.fail_request = MethodType(fail_request, sim)

    def _wrap_controller(self, controller):
        original_local = controller.select_local
        original_quote = controller.quote
        original_reserve = controller.reserve_quote
        original_guard = controller.foreign_guard_reason
        provider = controller.provider

        def select_local(_controller, state, source, identity, payload, workload, ready):
            result = original_local(state, source, identity, payload, workload, ready)
            ctx = self.context
            if ctx is not None and ctx['request'].home_provider == provider:
                ctx['locals'][identity] = result
            return result

        def quote(_controller, state, ingress, identity, payload, workload, expected_ingress,
                  requesting_provider=None):
            before_fresh = controller.admission_stats.get('fresh_quote_queries', 0)
            before_cached = controller.admission_stats.get('cached_quote_uses', 0)
            result = original_quote(state, ingress, identity, payload, workload, expected_ingress,
                                    requesting_provider=requesting_provider)
            fresh = (1 if controller.information_settings is None else
                     controller.admission_stats.get('fresh_quote_queries', 0) - before_fresh)
            cached = controller.admission_stats.get('cached_quote_uses', 0) - before_cached
            if fresh < 0 or cached < 0 or fresh + cached != 1:
                raise RuntimeError('Base quote accounting no longer matches one fresh query or one cached use')
            self._inc('quote_calls', provider=provider)
            self._inc('fresh_quote_queries', fresh, provider)
            self._inc('cached_quote_uses', cached, provider)
            self._inc('quote_no_offer', int(result is None), provider)
            if self.context is not None:
                self.context['fresh_queries'] += fresh
            return result

        def reserve_quote(_controller, state, offer, reservation_id, payload, workload, expected_ingress):
            self._inc('admission_attempts', provider=provider)
            reason = original_reserve(state, offer, reservation_id, payload, workload, expected_ingress)
            if reason is None:
                # This includes provisional reservations later rolled back;
                # it is deliberately not a count of final admitted branches.
                self._inc('admitted_branch_reservations', provider=provider)
            else:
                self._inc('admission_rejections', provider=provider)
                self.admission_reasons[str(reason)] += 1
            return reason

        def foreign_guard_reason(_controller, state, target, workload, ready):
            if self.arm in ('mpo_no_import12', 'mpo_home12_lf_no_import12') and provider in (1, 2):
                return 'diagnostic_incoming_foreign_blocked'
            return original_guard(state, target, workload, ready)

        controller.select_local = MethodType(select_local, controller)
        controller.quote = MethodType(quote, controller)
        controller.reserve_quote = MethodType(reserve_quote, controller)
        controller.foreign_guard_reason = MethodType(foreign_guard_reason, controller)

    def _observe_evidence(self, stream, row):
        rid = row.get('request_id')
        if stream == 'decisions':
            if self.context is not None:
                self.context['decision_seen'] = True
            foreign = int(row['selected_provider'] != row['home_provider'])
            self._inc('selected_foreign_branches', foreign)
            if rid in self.p1:
                self.p1[rid]['selected_branches'] += 1
                self.p1[rid]['selected_foreign_branches'] += foreign
        if rid not in self.p1:
            return
        if stream in ('decisions', 'transactions', 'activities'):
            self._write(stream, dict(row), detailed=True)
        if stream == 'activities':
            wait = max(0.0, float(row['start_s']) - float(row['enqueue_s']))
            duration = float(row['duration_s'])
            summary = self.p1[rid]
            summary['activity_wait_s_sum'] += wait
            summary['activity_service_s_sum'] += duration
            if row['kind'] != 'tx_rx':
                location = ('home_compute' if self.sim.env.node(int(row['compute_node'])).provider == 1
                            else 'foreign_compute')
            else:
                owners = {self.sim.env.node(int(row[x])).provider for x in ('sender', 'receiver')}
                location = ('home_internal_link' if owners == {1} else
                            'foreign_internal_link' if len(owners) == 1 else 'boundary_link')
            locations = summary['activity_wait_s_by_resource_location']
            locations[location] = locations.get(location, 0.0) + wait
        elif stream == 'requests':
            self.p1[rid].update({key: row.get(key) for key in
                                ('status', 'failure_reason', 'stages_completed', 'stages_total',
                                 'arrival_s', 'deadline_s', 'completion_s', 'latency_s', 'source_node')})
            self._close_waiter(rid, 'request_terminal')
            self._write('request_result', dict(row))

    def _job(self, job):
        if job is None:
            return None
        request = self.sim.requests.get(job.request_id)
        return {
            'job_id': job.job_id, 'request_id': job.request_id,
            'request_home_provider': None if request is None else request.home_provider,
            'stage_index': job.stage_index, 'kind': job.kind,
            'server_type': job.server_type, 'server_id': job.server_id,
            'duration_s': job.duration_s, 'enqueue_s': job.enqueue_s,
            'start_s': job.start_s, 'finish_s': job.finish_s, 'deadline_s': job.deadline_s,
            'sender': job.sender, 'receiver': job.receiver, 'compute_node': job.compute_node,
        }

    def _ledgers(self, job):
        if job is None:
            return []
        return [{
            'node': node, 'provider': self.sim.env.node(node).provider,
            'energy_wh_at_last_update': self.sim.ledgers[node].energy_wh,
            'last_update_s': self.sim.ledgers[node].last_s,
            'reserve_wh': self.sim.ledgers[node].reserve_wh,
            'active_loads': len(self.sim.ledgers[node].active),
        } for node in self.sim.job_nodes(job)]

    def _failure_snapshot(self, request, reason):
        servers = []
        for server in tuple(self.sim.compute.values()) + tuple(self.sim.links.values()):
            selected = [job for job in server.queue if job.request_id == request.request_id]
            if server.active is not None and server.active.request_id == request.request_id:
                selected.append(server.active)
            if not selected:
                continue
            head = server.queue[0] if server.queue else None
            servers.append({
                'kind': server.kind, 'id': server.sid, 'queue_depth': len(server.queue),
                'active': self._job(server.active), 'head': self._job(head),
                'selected_jobs': [self._job(job) for job in selected],
                'head_battery_observed_blocked': head is not None and head.job_id in self.blocked,
                'head_ledger_snapshots': self._ledgers(head),
                'selected_ledger_snapshots': [self._ledgers(job) for job in selected],
            })
        return {'request_id': request.request_id, 'reason': reason,
                'stage_index': request.stage_index, 'stages_total': len(request.template.stages),
                'deadline_s': request.deadline_s, 'source': request.source, 'servers': servers,
                'last_dispatch': self.last_dispatch.get(request.request_id),
                'last_dispatch_scope': 'most recent successfully selected stage; null when failure precedes first dispatch; its stage may precede the current failed common-compute stage'}

    def _server(self, job):
        return (self.sim.compute if job.server_type == 'compute' else self.sim.links)[job.server_id]

    def _add_waiter(self, state, rid, head_job):
        if rid not in self.p1 or rid in state['waiters']:
            return
        state['waiters'][rid] = self.sim.now
        summary = self.p1[rid]
        if summary['battery_block_detail_rows'] < BLOCK_DETAIL_LIMIT_PER_REQUEST:
            self._write('battery_block_observed', {
                'request_id': rid, 'head': self._job(head_job),
                'head_ledgers': self._ledgers(head_job),
                'is_head_request': head_job.request_id == rid,
            })
            summary['battery_block_detail_rows'] += 1

    def _battery_blocked(self, job):
        state = self.blocked.setdefault(job.job_id, {
            'start_s': self.sim.now, 'server_type': job.server_type,
            'server_id': job.server_id, 'waiters': {},
        })
        for queued in self._server(job).queue:
            self._add_waiter(state, queued.request_id, job)

    def _finish_wait(self, state, rid):
        started = state['waiters'].pop(rid)
        self.p1[rid]['battery_blocked_head_interval_s_sum'] += max(0.0, self.sim.now - started)
        self.p1[rid]['battery_blocked_head_interval_count'] += 1

    def _close_block(self, job_id, reason):
        state = self.blocked.pop(job_id, None)
        if state is not None:
            for rid in list(state['waiters']):
                self._finish_wait(state, rid)

    def _close_waiter(self, rid, reason):
        for state in self.blocked.values():
            if rid in state['waiters']:
                self._finish_wait(state, rid)

    def _queue_event(self, server, event, job):
        if event in ('start', 'cancel_request', 'cancel_dead_request'):
            self._close_block(job.job_id, event)
        if event == 'enqueue' and server.queue:
            head = server.queue[0]
            state = self.blocked.get(head.job_id)
            if state is not None:
                self._add_waiter(state, job.request_id, head)

    def finalize(self):
        if self.closed:
            return self.metrics
        for job_id in list(self.blocked):
            self._close_block(job_id, 'diagnostic_finalization')
        self.trace.close()
        quote_messages = 2 * self.counters['fresh_quote_queries']
        admission_messages = 2 * self.counters['admission_attempts']
        self.metrics = {
            'schema_version': 1, 'arm': self.arm, 'engine_policy': self.sim.policy,
            'counters': dict(self.counters),
            'admission_rejection_reasons': dict(sorted(self.admission_reasons.items())),
            'by_provider': {str(key): dict(value) for key, value in self.by_provider.items()},
            'fresh_query_count_per_dispatch_attempt_histogram': {
                str(key): value for key, value in sorted(self.dispatch_query_histogram.items())},
            'analytical_equivalent': {
                'message_bytes': 128, 'quote_request_reply_messages': quote_messages,
                'admission_request_reply_messages': admission_messages,
                'total_messages': quote_messages + admission_messages,
                'total_bytes': 128 * (quote_messages + admission_messages),
                'scope': 'quote query/reply and admission request/reply only; no data-plane packet/energy model',
                'omissions': ['selected-offer dispatch messages', 'cancellations and rollbacks',
                              'advertisements and invalidations', 'retries below the logical transaction abstraction',
                              'packet framing, routing, contention, losses and control energy'],
                'unsuccessful_fresh_queries_counted': True,
            },
            'p1_requests': [self.p1[rid] for rid in self.p1_ids],
            'sparse_trace': {
                'file': 'sparse_causal_trace.jsonl.gz', 'rows': self.trace_rows,
                'detailed_request_ids': sorted(self.detail_ids),
                'selection_rule': 'first four P1 arrivals by complete-stream request ID, independent of outcomes',
                'detail_rows_per_request': dict(self.detail_counts),
                'detail_censored_rows_per_request': dict(self.detail_censored),
                'detail_row_limit_per_request': DETAIL_ROW_LIMIT_PER_REQUEST,
                'battery_block_detail_limit_per_request': BLOCK_DETAIL_LIMIT_PER_REQUEST,
                'all_p1_failures_and_results_recorded': True,
                'all_p1_failure_snapshots_include_last_selected_dispatch_when_available': True,
                'activity_aggregates_scope': 'completed operations only, including those finishing after request failure; excludes canceled queued operations',
                'battery_intervals_scope': 'first observed unsafe head/observed enqueue behind that head until safe check, head cancellation, or waiter failure; sums can overlap across servers and are not request latency',
                'stored_ledger_snapshots_may_precede_current_event': True,
                'observer_advances_ledger_or_budget': False,
            },
            'design_scope': {
                'bounded_probe_arms': ['mpo_4q', 'mpo_lf_4q'],
                'bounded_probe_rule': 'one ingress per peer/expert ranked by home path plus public boundary forward predicted finish; no alternate after no offer',
                'local_gate_rule': 'existing current-stage all-local feasibility only, no future trace oracle',
                'same_engine_quota_guards_retained_for_all_mpo_arms': True,
                'reservation_success_counter_includes_later_rollbacks': True,
                'query_histogram_includes_failed_dispatch_attempts_with_local_evaluation': True,
            },
        }
        (self.output / 'diagnostic_metrics.json').write_text(
            json.dumps(self.metrics, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        self.closed = True
        return self.metrics


def install_overlay(sim, arm, diagnostic_dir):
    return DiagnosticOverlay(sim, arm, diagnostic_dir)
