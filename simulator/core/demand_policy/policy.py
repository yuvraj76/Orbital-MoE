"""Owner-local recent-demand + overlap gate on the pinned four-query MPO arm."""
from __future__ import annotations

import gzip
import json
from bisect import bisect_left
from pathlib import Path
from types import MethodType

from mpo_diag.overlay import DiagnosticOverlay, _parameters

CANDIDATE_ARM = 'mpo_home_demand_4q'
HIGH_LOAD_HOME_RPM = 1.0  # Demand threshold; it does not establish a capacity or quality guarantee.
GATE_STATES = (
    'isolated_feasible', 'overlap_feasible',
    'isolated_infeasible', 'overlap_infeasible',
)
COUNT_FIELDS = GATE_STATES + ('fresh_queries', 'selected_foreign_branches', 'closed_gate_decisions', 'suppressed_overlaps')


def install_overlay(sim, arm, diagnostic_dir):
    if arm == CANDIDATE_ARM:
        return OwnerDemandOverlay(sim, diagnostic_dir)
    return DiagnosticOverlay(sim, arm, diagnostic_dir)


class OwnerDemandOverlay(DiagnosticOverlay):
    """All scientific routing below the gate is the pinned mpo_4q implementation."""

    def __init__(self, sim, diagnostic_dir):
        if sim.cfg.provider_count not in (2, 3):
            raise ValueError('This diagnostic supports two or three providers with Top-2 routing')
        _parameters(sim, 'arrive', ('rid', 'a'))
        _parameters(sim, 'complete_request', ('rid',))
        # `deadline_s` is already a simulator parameter. No global or peer load is read.
        self.window_s = float(sim.cfg.deadline_s)
        if not self.window_s > 0:
            raise ValueError('Invalid demand observation horizon')
        self.home_arrivals = {p: [] for p in range(sim.cfg.provider_count)}
        self.active_home = {p: set() for p in range(sim.cfg.provider_count)}
        self.peak_active = dict.fromkeys(self.active_home, 0)
        self.owner_requests = {}
        self.failure_snapshot_ids = set()
        self.candidate_finalized = False
        # The immutable parent uses this strategy name to invoke the exact
        # single-ingress discovery path. Its physical/private admission code is untouched.
        super().__init__(sim, 'mpo_4q', diagnostic_dir)

    def _install(self):
        super()._install()
        sim = self.sim
        original_arrive = sim.arrive
        old_fail = sim.fail_request
        old_complete = sim.complete_request
        bounded_discovery = sim.directory.remote_choices

        def arrive(_sim, rid, a):
            owner = _sim.env.node(a.source_node).provider
            active = self.active_home[owner]
            if rid in self.owner_requests:
                raise RuntimeError('Duplicate arrival in requester accounting')
            history = self.home_arrivals[owner]
            if history and _sim.now < history[-1]:
                raise RuntimeError('Home arrival history must be nondecreasing')
            history.append(_sim.now)
            self.owner_requests[rid] = {
                'request_id': rid, 'home_provider': owner,
                'arrival_s': _sim.now, 'owner_arrival_ordinal': len(history),
                'other_active_at_arrival': len(active), 'status': 'active', 'failure_reason': '',
                **dict.fromkeys(COUNT_FIELDS, 0), 'last_gate': None,
            }
            # Register before engine arrival, which may fail synchronously on KV.
            active.add(rid)
            self.peak_active[owner] = max(self.peak_active[owner], len(active))
            return original_arrive(rid, a)

        def fail_request(_sim, rid, reason):
            request = _sim.requests.get(rid)
            was_active = request is not None and request.status == 'active'
            # The pinned observer already takes a snapshot for P1. Use its same
            # read-only snapshot before cancellation for every other owner.
            if was_active and rid not in self.p1:
                self._write('failure_snapshot', self._failure_snapshot(request, reason))
            result = old_fail(rid, reason)
            if was_active:
                self._retire(request)
            return result

        def complete_request(_sim, rid):
            request = _sim.requests[rid]
            was_active = request.status == 'active'
            # Covers the engine's defensive late-completion terminal path as well.
            if was_active and _sim.now > request.deadline_s + self.engine.EPS:
                self._write('failure_snapshot', self._failure_snapshot(request, 'late_completion'))
            result = old_complete(rid)
            if was_active:
                self._retire(request)
            return result

        def remote_choices(_directory, estimator, home, source, remote, identity,
                           payload, workload, ready):
            ctx = self.context
            if ctx is None or ctx['request'].home_provider != home:
                raise RuntimeError('Owner-local decision outside matching dispatch')
            if not ctx['gate_checked']:
                self._evaluate_gate(ctx)
            if ctx['gate_closed']:
                self._inc('local_gate_skipped_remote_calls')
                return ()
            before = ctx['fresh_queries']
            choices = bounded_discovery(estimator, home, source, remote, identity,
                                        payload, workload, ready)
            cost = ctx['fresh_queries'] - before
            if cost not in (0, 1) or ctx['fresh_queries'] > 4:
                raise RuntimeError('Bounded discovery exceeded its per-peer or per-attempt limit')
            self.owner_requests[ctx['request'].request_id]['fresh_queries'] += cost
            return choices

        sim.arrive = MethodType(arrive, sim)
        sim.fail_request = MethodType(fail_request, sim)
        sim.complete_request = MethodType(complete_request, sim)
        sim.directory.remote_choices = MethodType(remote_choices, sim.directory)

    def _retire(self, request):
        # A terminal request can have physical work in flight and can remain in
        # sim.requests. It immediately ceases to compete as an active home request.
        if request.status not in ('completed', 'failed'):
            raise RuntimeError('Terminal hook observed a nonterminal request')
        self.active_home[request.home_provider].remove(request.request_id)
        record = self.owner_requests[request.request_id]
        record['status'] = request.status
        record['failure_reason'] = request.failure_reason

    def _write(self, kind, data, *, detailed=False):
        if kind == 'failure_snapshot':
            rid = data['request_id']
            if rid in self.failure_snapshot_ids:
                raise RuntimeError('Duplicate snapshot of one terminal failure')
            self.failure_snapshot_ids.add(rid)
        return super()._write(kind, data, detailed=detailed)

    def _failure_snapshot(self, request, reason):
        snapshot = super()._failure_snapshot(request, reason)
        snapshot.update({
            'home_provider': request.home_provider,
            'last_gate': self.owner_requests[request.request_id]['last_gate'],
            # Read the selected paths still on the failed stage before the
            # simulator cancels its queued work. Never used by the requester.
            'current_stage_branches_at_failure': [{
                'branch_id': b.branch_id, 'provider': b.provider, 'target': b.target,
                'forward': list(b.forward), 'return': list(b.ret),
                'estimated_finish_s': b.estimated_finish_s, 'completed_s': b.completed_s,
            } for b in request.branches.values()],
        })
        return snapshot

    def _evaluate_gate(self, ctx):
        request = ctx['request']
        rid = request.request_id
        owner = request.home_provider
        active = self.active_home[owner]
        if rid not in active:
            raise RuntimeError('Request missing from its owner-local active set')
        identities = request.template.stages[request.stage_index].identity_keys
        if len(identities) != 2 or any(key not in ctx['locals'] for key in identities):
            raise RuntimeError('Current local Top-2 choices missing before discovery')
        left, right = (ctx['locals'][key] for key in identities)
        local_feasible = not self.engine.local_first_requires_remote(
            [] if left is None else [left], [] if right is None else [right], request.deadline_s)
        others = len(active) - 1
        arrivals = self.home_arrivals[owner]
        recent = len(arrivals) - bisect_left(arrivals, self.sim.now - self.window_s)
        observed_home_rate_rpm = 60.0 * recent / self.window_s
        high_pressure = others > 0 and observed_home_rate_rpm > HIGH_LOAD_HOME_RPM
        closed = local_feasible and not high_pressure
        ctx['gate_checked'] = True
        ctx['gate_closed'] = closed
        if closed:
            self._inc('local_gate_closed_stages')
        state = ('overlap_' if others else 'isolated_') + ('feasible' if local_feasible else 'infeasible')
        row = self.owner_requests[rid]
        row[state] += 1
        row['closed_gate_decisions'] += int(closed)
        row['suppressed_overlaps'] += int(closed and others > 0)
        row['last_gate'] = {
            'stage_index': request.stage_index, 'time_s': self.sim.now,
            'deadline_s': request.deadline_s, 'other_active_home_requests': others,
            'local_pair_feasible': local_feasible, 'discovery_allowed': not closed,
            'recent_home_arrivals': recent, 'owner_arrivals_seen': len(arrivals),
            'arrival_window_s': self.window_s, 'observed_home_rpm': observed_home_rate_rpm,
            'high_load_home_rpm': HIGH_LOAD_HOME_RPM, 'sustained_pressure': high_pressure,
            'local_pair_estimated_finish_s': (max(left.estimated_finish_s, right.estimated_finish_s)
                                              if left is not None and right is not None else None),
            'selected_providers': [],
        }

    def _observe_evidence(self, stream, row):
        if stream == 'decisions':
            rid = row['request_id']
            record = self.owner_requests[rid]
            decision = record['last_gate']
            if decision is None or decision['stage_index'] != row['stage_index']:
                raise RuntimeError('Selected branch lacks its gate decision')
            selected = row['selected_provider']
            decision['selected_providers'].append(selected)
            if selected != record['home_provider']:
                if not decision['discovery_allowed']:
                    raise RuntimeError('A closed gate selected foreign execution')
                record['selected_foreign_branches'] += 1
        return super()._observe_evidence(stream, row)

    def finalize(self):
        if self.candidate_finalized:
            return self.metrics
        metrics = super().finalize()
        metrics['arm'] = CANDIDATE_ARM
        metrics['design_scope'].update({
            'bounded_probe_arms': [CANDIDATE_ARM],
            'local_gate_rule': 'if local feasible, open only for overlap AND recent home rate above 1 request/minute',
            'rate_observation_window_s': self.window_s, 'high_load_home_rpm': HIGH_LOAD_HOME_RPM,
        })
        providers = {str(p): {**dict.fromkeys(COUNT_FIELDS, 0), 'arrived': 0,
                              'completed': 0, 'failed': 0, 'peak_active': self.peak_active[p],
                              'active_at_end': len(active)}
                     for p, active in self.active_home.items()}
        records = [self.owner_requests[rid] for rid in sorted(self.owner_requests)]
        for record in records:
            owner = providers[str(record['home_provider'])]
            owner['arrived'] += 1
            if record['status'] in ('completed', 'failed'):
                owner[record['status']] += 1
            for key in COUNT_FIELDS:
                owner[key] += record[key]
        metrics['owner_gate'] = {
            'schema': 1, 'rule': 'local_if_feasible_unless_overlap_and_recent_home_rate_above_one_rpm',
            'by_provider': providers, 'by_request': records,
            'engine_arrived': self.sim.evidence.requests_arrived,
            'engine_completed': self.sim.evidence.requests_completed,
            'engine_failed': self.sim.evidence.requests_failed,
            'failure_snapshot_request_ids': sorted(self.failure_snapshot_ids),
            'scope': ('Counters and last attempted gate include every owner. A gate refers to the '
                      'current stage. An empty selected_providers list means no pair was dispatched.'),
        }
        metrics['sparse_trace'].update({
            'failure_snapshot_scope': ('One pre-cancellation snapshot for every failed request of every '
                                       'owner. An empty servers list means no queued or active job for '
                                       'that request at that instant. Battery intervals and detailed '
                                       'dispatch histories remain P1-focused. A missing observed blocked '
                                       'head at termination does not rule out earlier energy waits.'),
            'last_gate_scope': ('Most recent local gate attempt for every home owner, possibly an earlier '
                                'stage when the current common compute failed; null before any such attempt.'),
            'current_stage_branches_scope': 'Post-hoc physical paths retained on the request at failure.',
        })
        path = Path(self.output) / 'diagnostic_metrics.json'
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + '\n',
                       encoding='utf-8')
        tmp.replace(path)
        self.candidate_finalized = True
        return metrics


def validate_gate_metrics(metrics):
    """Check requester lifecycle and policy decisions against the common observer."""
    def check(condition, message):
        if not condition:
            raise ValueError('Candidate gate validation failed: ' + message)

    check(metrics['arm'] == CANDIDATE_ARM, 'wrong candidate arm')
    gate = metrics['owner_gate']
    counters = metrics['counters']
    owners = gate['by_provider']
    records = gate['by_request']
    check(set(owners) in ({'0', '1', '2'}, {'0', '1'}), 'provider indices')
    check({r['request_id'] for r in records} == set(range(len(records))), 'request IDs')
    totals = {key: 0 for key in COUNT_FIELDS}
    expected = {p: {**dict.fromkeys(COUNT_FIELDS, 0), 'arrived': 0, 'completed': 0, 'failed': 0}
                for p in owners}
    for record in records:
        owner = str(record['home_provider'])
        check(owner in owners and record['status'] in ('completed', 'failed'), 'request termination')
        expected[owner]['arrived'] += 1
        expected[owner][record['status']] += 1
        for key in COUNT_FIELDS:
            value = record[key]
            check(type(value) is int and value >= 0, 'nonnegative integer ' + key)
            expected[owner][key] += value
            totals[key] += value
        n_gates = sum(record[k] for k in GATE_STATES)
        check(0 <= record['closed_gate_decisions'] <= n_gates, 'closed gate bound')
        check(record['closed_gate_decisions'] >= record['isolated_feasible'], 'isolated must stay local')
        check(record['suppressed_overlaps'] == record['closed_gate_decisions'] - record['isolated_feasible'],
              'suppressed-overlap conservation')
        open_attempts = n_gates - record['closed_gate_decisions']
        check(record['fresh_queries'] <= 2 * (len(owners) - 1) * open_attempts, 'request query bound')
        check(record['selected_foreign_branches'] <= 2 * open_attempts, 'request foreign branch bound')
        last = record['last_gate']
        check((last is None) == (n_gates == 0), 'missing or spurious last gate')
        if last is not None:
            others = last['other_active_home_requests']
            check(type(others) is int and 0 <= others < owners[owner]['peak_active'], 'active count')
            seen = last['owner_arrivals_seen']
            check(type(seen) is int and 1 <= seen <= owners[owner]['arrived'], 'observed owner arrivals')
            window = last['arrival_window_s']
            check(window > 0 and last['high_load_home_rpm'] == HIGH_LOAD_HOME_RPM,
                  'rate threshold and window')
            from_owner = sorted((r for r in records if str(r['home_provider']) == owner),
                                key=lambda r: r['owner_arrival_ordinal'])
            check([r['owner_arrival_ordinal'] for r in from_owner] == list(range(1, len(from_owner)+1)),
                  'owner arrival order')
            check(all(from_owner[j]['arrival_s'] <= from_owner[j+1]['arrival_s']
                      for j in range(len(from_owner)-1)), 'arrival time order')
            observed_at = last['time_s']
            independent_recent = sum(observed_at-window <= r['arrival_s'] <= observed_at
                                     for r in from_owner[:seen])
            check(last['recent_home_arrivals'] == independent_recent, 'recent arrival counter')
            rate = 60.0 * independent_recent / window
            check(abs(last['observed_home_rpm'] - rate) <= 1e-10, 'recent demand rate')
            pressure = others > 0 and rate > HIGH_LOAD_HOME_RPM
            check(last['sustained_pressure'] == pressure, 'sustained pressure')
            should_close = last['local_pair_feasible'] and not pressure
            check(last['discovery_allowed'] == (not should_close), 'gate rule')
            check(len(last['selected_providers']) in (0, 2), 'incomplete Top-2')
            if should_close:
                check(all(p == record['home_provider'] for p in last['selected_providers']),
                      'closed gate selected remote')
    check(gate['failure_snapshot_request_ids'] == sorted(r['request_id'] for r in records
                                                        if r['status'] == 'failed'),
          'all-owner failure snapshot coverage')
    for p, values in expected.items():
        check(all(owners[p][k] == v for k, v in values.items()), 'provider totals ' + p)
        check(owners[p]['active_at_end'] == 0, 'live request after horizon')
        check(0 <= owners[p]['peak_active'] <= values['arrived'], 'peak active bound')
    for label in ('arrived', 'completed', 'failed'):
        check(sum(row[label] for row in expected.values()) == gate['engine_' + label],
              'native request count ' + label)
    attempts = sum(totals[k] for k in GATE_STATES)
    check(attempts == counters['dispatch_attempts_with_local_evaluation'], 'attempt count')
    check(totals['closed_gate_decisions'] == counters['local_gate_closed_stages'], 'closed gate count')
    check(totals['fresh_queries'] == counters['fresh_quote_queries'], 'requester vs serving queries')
    check(totals['selected_foreign_branches'] == counters['selected_foreign_branches'],
          'selected foreign branches')
    hist = {int(k): v for k, v in metrics['fresh_query_count_per_dispatch_attempt_histogram'].items()}
    check(all(0 <= k <= 2 * (len(owners) - 1) and v > 0 for k, v in hist.items()), 'per-attempt cap')
    check(sum(hist.values()) == attempts and sum(k * v for k, v in hist.items()) == totals['fresh_queries'],
          'query histogram')
    check(max(hist, default=0) == counters['max_fresh_queries_in_one_dispatch'], 'observed maximum')
    return True


def validate_failure_trace(metrics, filename, terminal_records=None):
    """Reopen the compressed trace and reconcile its actual failure rows."""
    records = {r['request_id']: r for r in metrics['owner_gate']['by_request']}
    found = set()
    by_owner = dict.fromkeys(metrics['owner_gate']['by_provider'], 0)
    with gzip.open(filename, 'rt', encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            if event['event'] != 'failure_snapshot':
                continue
            rid = event['request_id']
            row = records.get(rid)
            if (row is None or rid in found or row['status'] != 'failed'
                    or row['home_provider'] != event['home_provider']
                    or row['failure_reason'] != event['reason'] or row['last_gate'] != event['last_gate']):
                raise ValueError('All-owner failure trace differs from request record: ' + str(rid))
            if terminal_records is not None:
                native = terminal_records[rid]
                if native['status'] != 'failed' or native['failure_reason'] != event['reason']:
                    raise ValueError('Failure snapshot differs from terminal request log: ' + str(rid))
            if not isinstance(event['servers'], list) or not isinstance(event['current_stage_branches_at_failure'], list):
                raise ValueError('Missing failure snapshot resource evidence: ' + str(rid))
            found.add(rid)
            by_owner[str(event['home_provider'])] += 1
    if found != {rid for rid, row in records.items() if row['status'] == 'failed'}:
        raise ValueError('Missing or extra failure snapshots')
    return by_owner
