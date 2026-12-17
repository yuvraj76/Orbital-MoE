"""Private, advisory radio readiness for the source-bound owner-demand diagnostic.

Only the offered replica and existing one-ingress path are assessed. Each owner
evaluates its own radios. A peer publishes one readiness bit in the normal
quote. The simulator's physical admission, FIFO, and overload fallback remain
the final authority. No new ledger updates, reservations or events are made.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import replace
import hashlib
import json
from types import MethodType

from fedmoe.engine import EPS
from demand_policy import policy as frozen

FROZEN = frozen.CANDIDATE_ARM
SHADOW = 'mpo_route_shadow_4q'
DEMAND = 'mpo_route_demand_4q'
LOCAL_FIRST = 'mpo_route_lf_4q'
ROUTE_ARMS = (SHADOW, DEMAND, LOCAL_FIRST)


def endpoint_ready(ledger, start, duration, power):
    """Predict an operation with present committed loads and known solar phase.

    The cheap lower bound ignores solar and counts existing commitments to
    their ends. If inconclusive, project to the candidate start, then reuse
    the exact engine guard through the candidate and outstanding commitments.
    """
    if start < ledger.last_s - EPS or duration < 0:
        raise ValueError('Invalid endpoint forecast time')
    finish = start + duration
    end = ledger.prediction_horizon(finish)
    threshold = ledger.reserve_wh + ledger.admission_guard_wh
    loss = ledger.background_w * (end - ledger.last_s) + duration * power
    loss += sum(load.power_w * max(0.0, load.finish_s - ledger.last_s)
                for load in ledger.active.values())
    if ledger.energy_wh - loss / 3600.0 > threshold + 1e-10:
        return True

    # The minimum before the candidate starts does not invalidate a radio
    # that has already recovered by start. Never advance the live ledger.
    projected = copy(ledger)
    t, energy = ledger.last_s, ledger.energy_wh
    while t < start - EPS:
        boundary = min(start, ledger.next_sun_boundary(t))
        for load in ledger.active.values():
            if load.finish_s > t + EPS:
                boundary = min(boundary, load.finish_s)
        mid = (t + boundary) / 2
        solar = ledger.node.solar_power_w if ledger.sunlit(mid) else 0.0
        consumption = sum(load.power_w for load in ledger.active.values()
                          if load.finish_s > mid + EPS)
        energy = min(ledger.capacity_wh,
                     energy + (solar - ledger.background_w - consumption) * (boundary-t) / 3600)
        t = boundary
    projected.last_s, projected.energy_wh = start, energy
    return projected.predict_min(start, finish, power) >= threshold


class VisibleRadioLink:
    """Only queue availability and the reported head-stall bit are public on a boundary."""

    def __init__(self, spec, estimated_available):
        self.spec = spec
        self.estimated_available = estimated_available
        self.head_blocked = False


class ProviderRadios:
    """A controller-side capability restricted to owned ledgers and incident links."""

    def __init__(self, sim, controller, channels):
        self.controller = controller
        self.ledgers = {node: sim.ledgers[node] for node in controller.node_set}
        self.links = {}
        for spec in sim.env.links:
            if spec.u in self.ledgers or spec.v in self.ledgers:
                self.links[spec.key] = channels[spec.link_id]
        self.tx = float(sim.cfg.raw['battery']['tx_power_w'])
        self.rx = float(sim.cfg.raw['battery']['rx_power_w'])

    def hop(self, sender, receiver, payload, ready, now):
        channel = self.links[(min(sender, receiver), max(sender, receiver))]
        spec = channel.spec
        duration = payload * 8 / (spec.bandwidth_mbps * 1e6)
        start = max(ready, channel.estimated_available(now))
        ok = not channel.head_blocked
        if ok and sender in self.ledgers:
            ok = endpoint_ready(self.ledgers[sender], start, duration, self.tx)
        if ok and receiver in self.ledgers:
            ok = endpoint_ready(self.ledgers[receiver], start, duration, self.rx)
        return start + duration + spec.propagation_s, bool(ok)

    def segment(self, path, payload, ready, now):
        if not path or any(node not in self.ledgers for node in path):
            raise ValueError('A controller can evaluate only its own internal segment')
        ok = True
        for a, b in zip(path, path[1:]):
            ready, hop_ok = self.hop(a, b, payload, ready, now)
            ok = ok and hop_ok
        return ready, ok

    def replica_route_ready(self, state, path, returning, target, payload, workload, ready):
        arrival, forward_ok = self.segment(path, payload, ready, state.now)
        compute_finish = state.estimate_compute_finish(target, workload, arrival)
        _, return_ok = self.segment(returning, payload, compute_finish, state.now)
        return forward_ok and return_ok

    def quote_with_readiness(self, estimator, peer, gateway, ingress, identity, payload,
                             workload, at_gateway, at_ingress):
        """One query with a public boundary and timing; produces a quote and one bit."""
        state = self.controller.local_view(estimator)
        quote = self.controller.quote(state, ingress, identity, payload, workload,
                                      at_ingress, requesting_provider=peer)
        if quote is None:
            return None, None
        assignment = self.controller.assignments[quote.quote_id]
        internal_ok = self.replica_route_ready(
            state, assignment.forward_path, assignment.return_path, assignment.target_node,
            payload, workload, at_ingress)
        _, receive_ok = self.hop(gateway, ingress, payload, at_gateway, state.now)
        _, transmit_ok = self.hop(ingress, gateway, payload,
                                  at_ingress + quote.estimated_internal_delay_s, state.now)
        return quote, internal_ok and receive_ok and transmit_ok


def install_overlay(sim, arm, diagnostic_dir):
    if arm in ROUTE_ARMS:
        return RouteOverlay(sim, arm, diagnostic_dir)
    return frozen.install_overlay(sim, arm, diagnostic_dir)


class RouteOverlay(frozen.OwnerDemandOverlay):
    def __init__(self, sim, arm, diagnostic_dir):
        self.route_arm = arm
        self.active_routing = arm != SHADOW
        self.offers = Counter({key: 0 for key in ('local', 'remote', 'local_flagged', 'remote_flagged')})
        self.confusion = Counter({key: 0 for key in ('tp', 'fp', 'tn', 'fn', 'unresolved')})
        self.radio_selections = 0
        self.no_radio = 0
        self.inflight = {}
        self.selection_digest = hashlib.sha256()
        if sim.information_settings['cache_refresh_s'] != 0:
            raise ValueError('This diagnostic tests fresh quotes only')
        super().__init__(sim, diagnostic_dir)

    def _install(self):
        super()._install()
        sim = self.sim
        self.channels = {spec.link_id: VisibleRadioLink(spec, sim.links[spec.link_id].estimated_available)
                         for spec in sim.env.links}
        self.radios = {
            p: ProviderRadios(sim, controller, self.channels)
            for p, controller in sim.directory._controllers.items()
        }
        for p, controller in sim.directory._controllers.items():
            self._install_local(controller, self.radios[p])

        def remote_choices(_directory, estimator, home, source, remote, identity, payload, workload, ready):
            ctx = self.context
            if not ctx or ctx['request'].home_provider != home:
                raise RuntimeError('Quote outside matching dispatch')
            if not ctx['gate_checked']:
                self._evaluate_gate(ctx)
            if ctx['gate_closed']:
                self._inc('local_gate_skipped_remote_calls')
                return ()
            before = ctx['fresh_queries']
            choice = self._remote(estimator, home, source, remote, identity, payload, workload, ready)
            count = ctx['fresh_queries'] - before
            if count not in (0, 1) or ctx['fresh_queries'] > 4:
                raise RuntimeError('Fresh query bound exceeded')
            self.owner_requests[ctx['request'].request_id]['fresh_queries'] += count
            return () if choice is None else (choice,)

        sim.directory.remote_choices = MethodType(remote_choices, sim.directory)
        original_complete = sim.branch_complete

        def branch_complete(_sim, event):
            request = sim.requests.get(event['rid'])
            if request is not None and request.status == 'active':
                self._finish_radio((request.request_id, request.stage_index, event['branch']), True)
            return original_complete(event)

        sim.branch_complete = MethodType(branch_complete, sim)

    def _install_local(self, controller, radios):
        original_select = controller.select_local

        def select_local(_controller, state, source, identity, payload, workload, ready):
            choice = original_select(state, source, identity, payload, workload, ready)
            if choice is None:
                return None
            ok = radios.replica_route_ready(state, choice.local_forward_path, choice.local_return_path,
                                           choice.target_node, payload, workload, ready)
            self._record_offer(identity, controller.provider, ok, 'local')
            if self.active_routing and not ok:
                choice = replace(choice, battery_feasible=False)
            self.context['locals'][identity] = choice
            return choice

        controller.select_local = MethodType(select_local, controller)

    def _record_offer(self, identity, provider, ok, kind):
        self.offers[kind] += 1
        self.offers[kind + '_flagged'] += int(not ok)
        self.context.setdefault('radio_ready', {})[(identity, provider)] = ok

    def _remote(self, estimator, home, source, remote, identity, payload, workload, ready):
        home_controller = self.sim.directory.controller(home)
        home_view = home_controller.local_view(estimator)
        entrances = []
        for link in self.environment.boundary_links(self.sim.env, home, remote):
            gateway, ingress = ((link.u, link.v) if link.u in home_controller.node_set else (link.v, link.u))
            path = home_controller.network.shortest_path(source, gateway, payload, set(home_controller.node_set))
            at_gateway = home_view.estimate_path_finish(path, payload, ready)
            at_ingress = estimator.estimate_path_finish((gateway, ingress), payload, at_gateway)
            # Preserve the exact parent ordering and path. Adding at_gateway after
            # all original key fields cannot break a tie between distinct entrances.
            entrances.append((at_ingress, gateway, ingress, link.link_id, path, at_gateway))
        if not entrances:
            return None
        at_ingress, gateway, ingress, _, path, at_gateway = min(entrances)
        peer_radios = self.radios[remote]
        quote, peer_ok = peer_radios.quote_with_readiness(
            estimator, home, gateway, ingress, identity, payload, workload, at_gateway, at_ingress)
        if quote is None:
            return None
        home_radios = self.radios[home]
        _, home_forward = home_radios.segment(path, payload, ready, estimator.now)
        _, home_transmit = home_radios.hop(gateway, ingress, payload, at_gateway, estimator.now)
        after_remote = at_ingress + quote.estimated_internal_delay_s
        back_home, home_receive = home_radios.hop(ingress, gateway, payload, after_remote, estimator.now)
        finish, home_return = home_radios.segment(tuple(reversed(path)), payload, back_home, estimator.now)
        ok = peer_ok and home_forward and home_transmit and home_receive and home_return
        self._record_offer(identity, remote, ok, 'remote')
        if self.active_routing and not peer_ok:
            quote = replace(quote, battery_feasible=False)
        return self.controllers.ProviderChoice(
            provider=remote, target_node=None, quote=quote, estimated_finish_s=finish,
            battery_feasible=quote.battery_feasible and (ok or not self.active_routing),
            home_path_to_gateway=path, home_gateway=gateway, remote_ingress=ingress)

    def _evaluate_gate(self, ctx):
        super()._evaluate_gate(ctx)
        if self.route_arm == LOCAL_FIRST and not ctx['gate_closed']:
            row = self.owner_requests[ctx['request'].request_id]
            if row['last_gate']['local_pair_feasible']:
                ctx['gate_closed'] = True
                self._inc('local_gate_closed_stages')
                row['closed_gate_decisions'] += 1
                row['suppressed_overlaps'] += 1  # otherwise open only under sustained overlap
                row['last_gate']['discovery_allowed'] = False

    def _observe_evidence(self, stream, row):
        if stream == 'decisions':
            key = (row['request_id'], row['stage_index'], row['branch_id'])
            pred_block = not self.context['radio_ready'][(row['expert_identity'], row['selected_provider'])]
            paths = (row['forward_path'], row['return_path'])
            if any('-' in path for path in paths):
                self.inflight[key] = [pred_block, False]
                self.radio_selections += 1
            else:
                self.no_radio += 1
            self.selection_digest.update(
                f"{key}/{row['selected_provider']}/{row['actual_target_node_posthoc']}/{paths[0]}/{paths[1]}\n"
                .encode('ascii'))
        return super()._observe_evidence(stream, row)

    def _set_observed(self, job):
        record = self.inflight.get((job.request_id, job.stage_index, job.branch_id))
        if record is not None:
            record[1] = True

    def _battery_blocked(self, job):
        super()._battery_blocked(job)
        if job.server_type == 'link':
            self.channels[job.server_id].head_blocked = True
            for waiter in self.sim.links[job.server_id].queue:
                self._set_observed(waiter)

    def _close_block(self, job_id, reason):
        state = self.blocked.get(job_id)
        if state is not None and state['server_type'] == 'link':
            self.channels[state['server_id']].head_blocked = False
        return super()._close_block(job_id, reason)

    def _queue_event(self, server, event, job):
        super()._queue_event(server, event, job)
        if (event == 'enqueue' and server.kind == 'link' and server.queue
                and server.queue[0].job_id in self.blocked):
            self._set_observed(job)

    def _finish_radio(self, key, completed):
        pair = self.inflight.pop(key, None)
        if pair is None:
            return
        predicted, observed = pair
        if observed:
            cell = 'tp' if predicted else 'fn'
        elif completed:
            cell = 'fp' if predicted else 'tn'
        else:
            cell = 'unresolved'
        self.confusion[cell] += 1

    def _retire(self, request):
        for branch in (0, 1):
            self._finish_radio((request.request_id, request.stage_index, branch), False)
        return super()._retire(request)

    def finalize(self):
        if self.candidate_finalized:
            return self.metrics
        if self.inflight:
            raise ValueError('Unretired selected radio branches')
        data = super().finalize()
        data['arm'] = self.route_arm
        data['design_scope']['bounded_probe_arms'] = [self.route_arm]
        if self.route_arm == LOCAL_FIRST:
            data['owner_gate']['rule'] = 'keep_every_route_feasible_local_pair'
            data['design_scope']['local_gate_rule'] = 'keep every route-feasible local pair'
        data['route_readiness'] = {
            'arm': self.route_arm, 'mode': 'active' if self.active_routing else 'shadow',
            'offers': dict(self.offers), 'selected_radio_confusion': dict(self.confusion),
            'zero_hop_branches': self.no_radio, 'selected_radio_branches': self.radio_selections,
            'selection_sha256': self.selection_digest.hexdigest(),
            'scope': ('Predicted risk is a predicted radio reserve-guard violation or observed head stall on the offered '
                      'route. Observed positive is exposure to a battery-blocked link FIFO head on this '
                      'selected branch. Negative requires branch completion. Unblocked uncompleted '
                      'branches are unresolved. No new private state or route is disclosed to peers.'),
        }
        target = self.output / 'diagnostic_metrics.json'
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
        tmp.replace(target)
        return data


def validate_route_metrics(data):
    arm = data['arm']
    if arm not in ROUTE_ARMS:
        raise ValueError('Unexpected route policy')
    if arm != LOCAL_FIRST:
        frozen.validate_gate_metrics({**data, 'arm': FROZEN})
    else:
        owners = data['owner_gate']
        records = owners['by_request']
        if any(r['status'] not in ('completed', 'failed') for r in records):
            raise ValueError('Unretired home request')
        for r in records:
            gate = r['last_gate']
            if gate is not None and gate['discovery_allowed'] == gate['local_pair_feasible']:
                raise ValueError('Invalid conservative gate')
            if r['closed_gate_decisions'] != r['isolated_feasible'] + r['overlap_feasible']:
                raise ValueError('Conservative gate count mismatch')
        by_provider = owners['by_provider']
        per_attempt = 2 * (len(by_provider) - 1)
        for owner, totals in by_provider.items():
            subset = [r for r in records if r['home_provider'] == int(owner)]
            if (totals['arrived'] != len(subset) or totals['active_at_end'] or
                    totals['completed'] != sum(r['status'] == 'completed' for r in subset) or
                    totals['failed'] != sum(r['status'] == 'failed' for r in subset)):
                raise ValueError('Conservative provider lifecycle mismatch')
            for field in frozen.COUNT_FIELDS:
                if sum(r[field] for r in subset) != totals[field]:
                    raise ValueError('Conservative provider accounting mismatch')
            for r in subset:
                open_attempts = r['isolated_infeasible'] + r['overlap_infeasible']
                if r['fresh_queries'] > per_attempt * open_attempts:
                    raise ValueError('Conservative per-owner quote bound')
        counters = data['counters']
        for record_field, common in (('fresh_queries', 'fresh_quote_queries'),
                                     ('closed_gate_decisions', 'local_gate_closed_stages'),
                                     ('selected_foreign_branches', 'selected_foreign_branches')):
            if sum(r[record_field] for r in records) != counters[common]:
                raise ValueError('Conservative counter reconciliation failed')
        histogram = {int(k): v for k, v in data['fresh_query_count_per_dispatch_attempt_histogram'].items()}
        if (sum(histogram.values()) != counters['dispatch_attempts_with_local_evaluation']
                or sum(k*v for k, v in histogram.items()) != counters['fresh_quote_queries']
                or max(histogram, default=0) != counters['max_fresh_queries_in_one_dispatch']):
            raise ValueError('Conservative quote histogram mismatch')
    counts = data['route_readiness']
    offers = counts['offers']
    for kind in ('local', 'remote'):
        if not 0 <= offers[kind+'_flagged'] <= offers[kind]:
            raise ValueError('Flagged offer count exceeds evaluated offers')
    expected_remote = data['counters']['quote_calls'] - data['counters']['quote_no_offer']
    if offers['remote'] != expected_remote:
        raise ValueError('Remote offer total differs from the quote observer')
    matrix = counts['selected_radio_confusion']
    if counts['arm'] != arm or set(matrix) != {'tp','fp','tn','fn','unresolved'}:
        raise ValueError('Invalid calibration evidence')
    if any(type(n) is not int or n < 0 for n in matrix.values()):
        raise ValueError('Invalid calibration count')
    if sum(matrix.values()) != counts['selected_radio_branches']:
        raise ValueError('Selected radio branch mismatch')
    if counts['selected_radio_branches'] + counts['zero_hop_branches'] != 2 * data['counters']['dispatched_stages']:
        raise ValueError('Selected branch total mismatch')
    if data['counters']['max_fresh_queries_in_one_dispatch'] > 4:
        raise ValueError('Quote maximum exceeded')
    return True
