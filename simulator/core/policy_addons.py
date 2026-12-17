"""Qualified route-readiness Eager control and the single final wait ablation."""
from collections import Counter
from dataclasses import replace
from types import MethodType
from mpo_diag.overlay import DiagnosticOverlay
from route_policy import ProviderRadios, VisibleRadioLink
from policy_switch import install_wait, switch_evidence


class ReadinessEager(DiagnosticOverlay):
    """Preserve native Eager's offers, timing estimates, ranking and execution.

    Add the same advisory radio-readiness bit as the frozen route policy. No
    demand gate, quote cap, new hard filter, admission veto, or extra queries.
    """
    def __init__(self, sim, output, apply_readiness=True):
        self.apply_readiness = apply_readiness
        self.offers = Counter(local=0, remote=0, local_flagged=0, remote_flagged=0,
                              local_feasibility_changed=0, remote_feasibility_changed=0)
        super().__init__(sim, 'eager', output)

    def _install(self):
        super()._install()
        sim = self.sim
        self.channels = {s.link_id: VisibleRadioLink(s, sim.links[s.link_id].estimated_available)
                         for s in sim.env.links}
        self.radios = {p: ProviderRadios(sim, ctrl, self.channels)
                       for p, ctrl in sim.directory._controllers.items()}
        for p, ctrl in sim.directory._controllers.items():
            self._wrap_local(ctrl, self.radios[p])
        original = sim.directory.remote_choices

        def remote_choices(directory, estimator, home, source, remote, identity, payload, workload, ready):
            # Native all-ingress offers, identical order and estimates; no extra quote.
            offers = original(estimator, home, source, remote, identity, payload, workload, ready)
            result = []
            home_radios = self.radios[home]
            peer_radios = self.radios[remote]
            home_view = directory.controller(home).local_view(estimator)
            for choice in offers:
                path, gateway, ingress = choice.home_path_to_gateway, choice.home_gateway, choice.remote_ingress
                at_gateway = home_view.estimate_path_finish(path, payload, ready)
                at_ingress = estimator.estimate_path_finish((gateway, ingress), payload, at_gateway)
                q = choice.quote
                # This function is a simulated provider-local reply, not a requester-side inspection.
                peer_ok = peer_readiness(peer_radios, estimator, q, gateway, ingress, payload,
                                         workload, at_gateway, at_ingress)
                _, forward_ok = home_radios.segment(path, payload, ready, estimator.now)
                _, tx_ok = home_radios.hop(gateway, ingress, payload, at_gateway, estimator.now)
                back_home, rx_ok = home_radios.hop(ingress, gateway, payload,
                                                 at_ingress + q.estimated_internal_delay_s, estimator.now)
                _, return_ok = home_radios.segment(tuple(reversed(path)), payload, back_home, estimator.now)
                ok = peer_ok and forward_ok and tx_ok and rx_ok and return_ok
                self._record('remote', choice, ok)
                if self.apply_readiness:
                    q = replace(q, battery_feasible=q.battery_feasible and peer_ok)
                    choice = replace(choice, quote=q, battery_feasible=choice.battery_feasible and ok)
                result.append(choice)
            return tuple(result)
        sim.directory.remote_choices = MethodType(remote_choices, sim.directory)

    def _record(self, kind, choice, ok):
        self.offers[kind] += 1
        self.offers[kind + '_flagged'] += int(not ok)
        self.offers[kind + '_feasibility_changed'] += int(choice.battery_feasible and not ok)

    def _wrap_local(self, controller, radios):
        original = controller.select_local
        def select_local(_controller, state, source, identity, payload, workload, ready):
            choice = original(state, source, identity, payload, workload, ready)
            if choice is None:
                return None
            ok = radios.replica_route_ready(state, choice.local_forward_path, choice.local_return_path,
                                           choice.target_node, payload, workload, ready)
            self._record('local', choice, ok)
            if self.apply_readiness:
                choice = replace(choice, battery_feasible=choice.battery_feasible and ok)
            self.context['locals'][identity] = choice
            return choice
        controller.select_local = MethodType(select_local, controller)

    def _battery_blocked(self, job):
        super()._battery_blocked(job)
        if job.server_type == 'link':
            self.channels[job.server_id].head_blocked = True

    def _close_block(self, job_id, reason):
        state = self.blocked.get(job_id)
        if state is not None and state['server_type'] == 'link':
            self.channels[state['server_id']].head_blocked = False
        return super()._close_block(job_id, reason)

    def finalize(self):
        return super().finalize()


def peer_readiness(radios, estimator, quote, gateway, ingress, payload, workload, at_gateway, at_ingress):
    # The serving controller alone owns this assignment and the relevant ledgers.
    state = radios.controller.local_view(estimator)
    assignment = radios.controller.assignments[quote.quote_id]
    internal = radios.replica_route_ready(state, assignment.forward_path, assignment.return_path,
                                           assignment.target_node, payload, workload, at_ingress)
    _, receive = radios.hop(gateway, ingress, payload, at_gateway, state.now)
    _, transmit = radios.hop(ingress, gateway, payload, at_ingress + quote.estimated_internal_delay_s, state.now)
    return bool(internal and receive and transmit)

