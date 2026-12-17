#!/usr/bin/env python3
"""Independent tests for the shared scheduler.

Tests use the actual simulator, real event loop and physical ledgers.  Small
fixtures deliberately force placement so expected service times and energy can
be calculated without invoking the scheduling or prediction helpers.

The engine is imported from core/. The fixture configuration is in tests/fixtures/.
"""
from __future__ import annotations
import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / 'core'
sys.path.insert(0, str(CORE))
from fedmoe.config import StudyConfig, load_config, validate_config
from fedmoe.environment import ArrivalRecord, build_environment
from fedmoe.trace import Stage, TraceTemplate, audit_templates, validate_trace_compatibility
from fedmoe import engine as engine_module
ENGINE_SOURCE = Path(engine_module.__file__).resolve()

C, E, PAYLOAD = 84246528., 352321536., 8192
RUN_RECEIPTS = []
POLICIES = ('provider_local_fifo', 'federated_local_first_fifo', 'federated_cooperative_fifo', 'federated_random_feasible_fifo', engine_module.QUOTA_POLICY)


def build(engine, out, *, policy='federated_cooperative_fifo', rates=(20., 40., 60.),
          bandwidth=(.065536, .131072, .262144), propagation=.125,
          placement=(1, 2), arrivals=((0., 0, 0),), tokens=1, stages=1,
          deadline=100., socs=(.8, .8, .8), solar=0., solar_phase=0.,
          quota=1., extra_margin=.05, background=0., recheck=1.,
          second_template=None, power=(20., 20., 20.), full_layers=False, prefill_only=False):
    raw = copy.deepcopy(load_config(ROOT / 'tests/fixtures/four_node_two_provider.json').raw)
    raw['name'] = 'independent_three_satellite_scheduler_test'
    raw['providers']['count'] = 3
    raw['model']['layers'] = 32 if full_layers else 1
    if full_layers:
        raw['profile'] = 'small_full_layer_compatibility'
        raw['model']['experts_per_layer'] = 8
    raw['compute']['heterogeneity']['enabled'] = False
    raw['topology'].update(provider_by_node=[0, 1, 2], propagation_s=propagation, links=[
        dict(u=u, v=v, kind='cross_provider', bandwidth_mbps=b)
        for (u, v), b in zip(((0, 1), (0, 2), (1, 2)), bandwidth)])
    raw['battery'].update(capacity_wh=[50., 50.], initial_soc=[.8, .8],
        background_power_w=background, solar_power_w=[solar, solar],
        tx_power_w=4., rx_power_w=2., recheck_s=recheck)
    raw['experiment'].update(arrival_horizon_s=max(t[0] for t in arrivals) + 1., deadline_s=deadline)
    raw['revision'] = {'quota': {'foreign_compute_fraction': quota, 'burst_window_s': 2.,
        'local_backlog_limit_s': .5, 'foreign_energy_guard_fraction': extra_margin},
        'information': {'cache_refresh_s': 0., 'quote_ttl_s': 5.,
        'control_round_trip_s': 0., 'control_message_bytes': 128}}
    cfg = StudyConfig(raw)
    validate_config(cfg)
    env = build_environment(cfg, 101)
    placements = {f'L{layer}E{e}': (placement[e],) for layer in range(raw['model']['layers']) for e in (0, 1)}
    if second_template is not None:
        assert full_layers, 'A distinct expert pair requires the valid 32-layer/eight-expert profile'
        placements.update({f'L{layer}E{e}': (0,) for layer in range(32) for e in (2,3)})
    env = replace(env, nodes=tuple(replace(n, compute_gflops=rates[n.node], compute_power_w=power[n.node],
        initial_soc=socs[n.node], solar_power_w=solar, sunlight_phase_s=solar_phase) for n in env.nodes), placement=placements)
    if full_layers and prefill_only:
        tpl = TraceTemplate(0, 'analytic_full_prefill', 'fixture', tokens, 0, tuple(
            Stage('prefill', 0, layer, (0,1), (.5,.5), tokens, PAYLOAD*tokens, 0) for layer in range(32)))
    elif full_layers:
        tpl = TraceTemplate(0, 'analytic_full_layers', 'fixture', 32, 2, tuple(
            Stage(phase, group, layer, (0, 1), (.5, .5), k, PAYLOAD*k, context)
            for group, (phase, k, context) in enumerate((('prefill', 32, 0), ('decode', 1, 32), ('decode', 1, 33)))
            for layer in range(32)))
    else:
        tpl = TraceTemplate(0, 'analytic', 'fixture', tokens, 0, tuple(
            Stage('prefill', i, 0, (0, 1), (.5, .5), tokens, PAYLOAD*tokens, i) for i in range(stages)))
    templates = [tpl]
    if second_template is not None:
        templates.append(TraceTemplate(1, 'analytic_secondary', 'fixture', second_template, 0,
            tuple(Stage('prefill', 0, layer, (2, 3), (.5, .5), second_template, PAYLOAD*second_template, 0) for layer in range(32))))
    profile = {**audit_templates(templates), 'records_rejected': 0, 'full_layer_count': raw['model']['layers']}
    validate_trace_compatibility(cfg, templates, profile)
    # Strict per-group layer coverage/order, beyond the compatibility helper.
    for template in templates:
        for group in range(template.logical_groups):
            group_stages = [stage for stage in template.stages if stage.logical_group_index == group]
            assert [stage.layer_id for stage in group_stages] == list(range(raw['model']['layers']))
    records = [ArrivalRecord(i, t, 0., source, template) for i, (t, source, template) in enumerate(arrivals)]
    return engine.Simulator(cfg, env, templates, records, policy, out, capture_evidence=True, evidence_mode='full')


def run(engine, out, **kwargs):
    sim = build(engine, out, **kwargs)
    sim.run()
    sim.write_outputs(out, {})
    return sim


def oracle(rates, bandwidth, propagation, placement, tokens=1, stages=1):
    common = C*tokens/(rates[0]*1e9)
    experts = [E*tokens/(rates[n]*1e9) for n in placement]
    serial = [PAYLOAD*tokens*8/(bandwidth[n-1]*1e6) if n else 0. for n in placement]
    if placement == (0, 0):
        elapsed = common + sum(experts)
    elif placement[0] == placement[1]:
        assert experts[0] + propagation < serial[0]
        elapsed = common + 4*serial[0] + propagation
    else:
        elapsed = common + max(e + 2*s + (2*propagation if n else 0.) for n, e, s in zip(placement, experts, serial))
    joules = 20*(common + sum(experts)) + 2*(4+2)*sum(serial)
    return elapsed*stages, joules*stages


class SchedulerRegression(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='mpo_scheduler_audit_')
        self.root = Path(self.tmp.name)
        self.count = 0
    def tearDown(self):
        self.tmp.cleanup()
    def directory(self):
        self.count += 1
        return self.root / str(self.count)
    def run_case(self, engine=engine_module, **kw):
        sim = run(engine, self.directory(), **kw)
        self.check_conservation(sim)
        RUN_RECEIPTS.append({'test': self._testMethodName, 'engine': 'final_v1240', 'policy': sim.policy, 'requests': len(sim.arrivals), 'template_stages': [len(t.stages) for t in sim.templates], 'statuses': [r.status for r in sim.requests.values()], 'completion_s': [r.completion_s for r in sim.requests.values()], 'energy_j': 3600*sum(l.compute_energy_wh+l.tx_energy_wh+l.rx_energy_wh for l in sim.ledgers.values())})
        return sim
    def check_conservation(self, sim):
        # Independently reconstruct actual service energy from intervals and
        # fixture watts.  Failed-request active work is intentionally included.
        expected = [0., 0., 0.]
        by_server = {}
        for a in sim.activities:
            self.assertAlmostEqual(a['finish_s']-a['start_s'], a['duration_s'], places=9)
            self.assertGreaterEqual(a['start_s']+1e-10, a['enqueue_s'])
            key = (a['server_type'], a['server_id'])
            by_server.setdefault(key, []).append((a['start_s'], a['finish_s']))
            if a['server_type'] == 'compute':
                expected[a['compute_node']] += sim.env.node(a['compute_node']).compute_power_w*a['duration_s']
            else:
                expected[a['sender']] += 4*a['duration_s']
                expected[a['receiver']] += 2*a['duration_s']
        for intervals in by_server.values():
            intervals.sort()
            self.assertTrue(all(left[1] <= right[0]+1e-10 for left, right in zip(intervals, intervals[1:])))
        for node, ledger in sim.ledgers.items():
            actual = 3600*(ledger.compute_energy_wh+ledger.tx_energy_wh+ledger.rx_energy_wh)
            self.assertAlmostEqual(actual, expected[node], places=7)
            self.assertIsNone(ledger.first_active_reserve_violation)
            self.assertFalse(ledger.active)
            # Independent piecewise integration including solar-capacity clipping.
            intervals = []
            for a in sim.activities:
                watts = (sim.env.node(node).compute_power_w if a['server_type']=='compute' and a['compute_node']==node else
                    4. if a['server_type']=='link' and a['sender']==node else
                    2. if a['server_type']=='link' and a['receiver']==node else 0.)
                if watts:
                    intervals.append((a['start_s'],a['finish_s'],watts))
            bcfg=sim.cfg.raw['battery']
            orbit=float(bcfg['orbit_period_s']); sunlight=orbit*(1-float(bcfg['eclipse_fraction']))
            phase=sim.env.node(node).sunlight_phase_s
            cuts={0.,sim.now}
            cuts.update(t for lo,hi,_ in intervals for t in (lo,hi))
            for cycle in range(-1,math.ceil((sim.now+phase)/orbit)+2):
                cuts.update(t for t in (cycle*orbit-phase,cycle*orbit+sunlight-phase) if 0<t<sim.now)
            cuts=sorted(cuts)
            energy=sim.env.node(node).battery_capacity_wh*sim.env.node(node).initial_soc
            minimum=energy
            for lo,hi in zip(cuts,cuts[1:]):
                mid=(lo+hi)/2
                active=sum(w for start,end,w in intervals if start<=mid<end)
                solar=sim.env.node(node).solar_power_w if (mid+phase)%orbit<sunlight else 0.
                energy=min(sim.env.node(node).battery_capacity_wh,energy+(solar-float(bcfg['background_power_w'])-active)*(hi-lo)/3600)
                minimum=min(minimum,energy)
            self.assertAlmostEqual(energy,ledger.energy_wh,places=8)
            self.assertAlmostEqual(minimum,ledger.min_energy_wh,places=8)
        for t in sim.transactions:
            self.assertAlmostEqual(t['join_s'], max(t['branch_a_complete_s'],t['branch_b_complete_s']),places=9)
        for r in sim.requests.values():
            self.assertNotEqual(r.status,'active')
            self.assertTrue(r.kv_released)
            self.assertEqual(r.outstanding_jobs,0)
            if r.status == 'completed':
                self.assertLessEqual(r.completion_s, r.deadline_s+1e-10)
                self.assertEqual(r.stage_index,len(r.template.stages))
        if sim.policy == engine_module.QUOTA_POLICY:
            self.assertTrue(all(not c.foreign_budget.reservations and not c.assignments for c in sim.directory._controllers.values()))

    def test_cancelled_head_can_change_request_success(self):
        kw = dict(rates=(80.,80.,.5),bandwidth=(65.536,.131072,65.536),propagation=0.,
            placement=(1,2),arrivals=((0.,0,0),(.05,1,1)),second_template=1,
            deadline=.835,socs=(.8,10.00015/50,.8),solar=20.,solar_phase=59.49,
            power=(20.,100.,20.),full_layers=True,prefill_only=True)
        sim = self.run_case(engine_module,**kw)
        self.assertEqual(sim.requests[1].status,'completed')
        cancellation = C/(80e9)+PAYLOAD*8/(.131072e6)
        self.assertAlmostEqual(cancellation,.5010530816,places=10)
        start = next(a['start_s'] for a in sim.activities if a['request_id']==1 and a['kind']=='common_compute')
        self.assertAlmostEqual(start,cancellation,places=10)
        # Return transmission joins the FIFO behind two forwards, then waits for
        # the second expert.  Direct independent arithmetic for this fixture.
        expected_finish = cancellation+32*(C/(80e9) + .001 + 2*E/(80e9)+.001)
        self.assertAlmostEqual(sim.requests[1].completion_s,expected_finish,places=10)
        self.assertAlmostEqual(expected_finish,.8806089216,places=10)

    def test_cancellation_preserves_active_nonpreemptive_work(self):
        kw = dict(rates=(80.,.5,.5),bandwidth=(65.536,.131072,65.536),propagation=0.,
            placement=(1,2),arrivals=((0.,0,0),(.05,1,1)),second_template=1,deadline=1.,full_layers=True,prefill_only=True)
        sim = self.run_case(**kw)
        failed = sim.requests[0]
        active = next(a for a in sim.activities if a['request_id']==0 and a['server_type']=='compute' and a['compute_node']==1)
        self.assertLess(active['start_s'],failed.completion_s)
        self.assertGreater(active['finish_s'],failed.completion_s)
        self.assertAlmostEqual(active['finish_s'],C/(80e9)+.001+E/(.5e9),places=10)
        successor = next(a for a in sim.activities if a['request_id']==1 and a['kind']=='common_compute')
        self.assertEqual(successor['start_s'],active['finish_s'])

    def test_shared_energy_wait_then_solar_recovery(self):
        kw = dict(rates=(20.,20.,60.),bandwidth=(65.536,65.536,65.536),propagation=.003,
            placement=(1,1),socs=(.8,10.00023/50,.8),solar=20.,solar_phase=59.5,deadline=3.,extra_margin=0.)
        eager = self.run_case(**kw)
        sim = self.run_case(policy=engine_module.QUOTA_POLICY,**kw)
        self.assertEqual(sim.requests[0].status,'completed')
        self.assertAlmostEqual(sim.requests[0].completion_s,.5216160768,places=10)
        self.assertEqual(sim.requests[0].completion_s,eager.requests[0].completion_s)
        self.assertEqual(sim.activities,eager.activities)
        self.assertEqual(sim.directory.controller(1).admission_stats['execution_rejected_foreign_energy_guard'],0)

    def test_donor_extra_energy_margin_remains(self):
        kw=dict(socs=(.8,.202,.8),placement=(1,2))
        eager=self.run_case(**kw)
        protected=self.run_case(policy=engine_module.QUOTA_POLICY,**kw)
        self.assertEqual(eager.requests[0].status,'completed')
        self.assertEqual(protected.requests[0].failure_reason,'no_admissible_expert_pair')
        self.assertGreater(protected.directory.controller(1).admission_stats['rejected_foreign_energy_guard'],0)

    def test_ordinary_analytic_cases(self):
        settings=[((20.,40.,60.),(.065536,.131072,.262144),.125,1),
            ((80.,40.,20.),(.262144,.065536,.131072),.003,1),
            ((40.,80.,100.),(.131072,.262144,.065536),.02,2)]
        for policy in POLICIES:
            for rates, bandwidth, prop, tokens in settings:
                for placement in ((0,0),) if policy==POLICIES[0] else ((0,0),(0,1),(1,2)):
                    with self.subTest(policy=policy,rates=rates,placement=placement):
                        kw=dict(policy=policy,rates=rates,bandwidth=bandwidth,propagation=prop,placement=placement,tokens=tokens)
                        sim=self.run_case(engine_module,**kw)
                        expected,energy=oracle(rates,bandwidth,prop,placement,tokens)
                        self.assertEqual(sim.requests[0].status,'completed')
                        self.assertAlmostEqual(sim.requests[0].completion_s,expected,places=9)
                        observed=3600*sum(l.compute_energy_wh+l.tx_energy_wh+l.rx_energy_wh for l in sim.ledgers.values())
                        self.assertAlmostEqual(observed,energy,places=7)

    def test_shared_link_and_compute_serialization(self):
        for policy in POLICIES[1:]:
            with self.subTest(policy=policy):
                sim=self.run_case(policy=policy,placement=(1,1))
                elapsed,energy=oracle((20.,40.,60.),(.065536,.131072,.262144),.125,(1,1))
                self.assertAlmostEqual(sim.requests[0].completion_s,elapsed,places=9)
                actual=3600*sum(l.compute_energy_wh+l.tx_energy_wh+l.rx_energy_wh for l in sim.ledgers.values())
                self.assertAlmostEqual(actual,energy,places=8)

    def test_inclusive_deadline_and_one_nanosecond_earlier(self):
        expected,_=oracle((20.,40.,60.),(.065536,.131072,.262144),.125,(1,2))
        for policy in POLICIES[1:]:
            with self.subTest(policy=policy):
                equal=self.run_case(policy=policy,deadline=expected)
                early=self.run_case(policy=policy,deadline=expected-1e-9)
                self.assertEqual(equal.requests[0].status,'completed')
                self.assertEqual(early.requests[0].status,'failed')

    def test_joint_admission_rolls_back_and_refunds(self):
        sim=self.run_case(policy=engine_module.QUOTA_POLICY,rates=(20.,20.,60.),placement=(1,1),quota=.01)
        self.assertEqual(sim.requests[0].failure_reason,'no_admissible_expert_pair')
        controller=sim.directory.controller(1)
        self.assertGreaterEqual(controller.admission_stats['rolled_back_reservations'],1)
        self.assertEqual(controller.foreign_budget.refunded_flops,E)
        self.assertEqual(controller.foreign_budget.executed_charge_flops,0)
        self.assertEqual(controller.foreign_budget.outstanding_flops,0)
        self.assertEqual(controller.foreign_budget.tokens_flops,400000000.)

    def test_local_only_cannot_substitute_experts(self):
        sim=self.run_case(policy=POLICIES[0],placement=(1,2))
        self.assertEqual(sim.requests[0].failure_reason,'exact_expert_unavailable_in_allowed_scope')
        self.assertFalse(sim.decisions)

    def test_future_arrivals_leave_causal_prefix_identical(self):
        for policy in POLICIES[1:]:
            with self.subTest(policy=policy):
                first=self.run_case(policy=policy)
                future=self.run_case(policy=policy,arrivals=((0.,0,0),(50.,0,0),(51.,0,0)))
                self.assertEqual(first.requests[0].completion_s,future.requests[0].completion_s)
                self.assertEqual(first.activities,[a for a in future.activities if a['request_id']==0])
                self.assertEqual(first.decisions,[a for a in future.decisions if a['request_id']==0])


    def test_donor_extra_execution_veto_remains_at_safe_physical_floor(self):
        sim=self.run_case(policy=engine_module.QUOTA_POLICY,rates=(80.,20.,60.),
            bandwidth=(.131072,65.536,65.536),propagation=0.,placement=(1,2),
            arrivals=((0.,0,0),(.1,1,1)),second_template=200,deadline=10.,
            socs=(.8,.26,.8),power=(20.,5000.,20.),full_layers=True,prefill_only=True)
        # New home work was unknown when the quote was issued. It consumes
        # headroom before the foreign expert reaches its executable FIFO head.
        expected=.1+200*C/(20e9)
        self.assertAlmostEqual(sim.requests[0].completion_s,expected,places=9)
        self.assertEqual(sim.requests[0].failure_reason,'foreign_energy_guard_at_execution')
        controller=sim.directory.controller(1)
        self.assertEqual(controller.admission_stats['execution_rejected_foreign_energy_guard'],1)
        self.assertEqual(controller.admission_stats['cancelled_unstarted_reservations'],1)
        self.assertGreater(sim.ledgers[1].min_energy_wh,10.0001)
        self.assertLess(sim.ledgers[1].min_energy_wh,12.5001)

    def test_full_32_layer_prefill_and_decode_arithmetic(self):
        for policy in POLICIES:
            for placement in ((0,0),) if policy==POLICIES[0] else ((0,0),(1,2)):
                with self.subTest(policy=policy,placement=placement):
                    rates=(80.,640.,800.) if placement==(0,0) else (1.3,640.,800.)
                    bw=(65.536,131.072,262.144)
                    total_s=total_j=0.
                    for phase,k,context in (('prefill',32,0),('decode',1,32),('decode',1,33)):
                        for layer in range(32):
                            common=C*k
                            if phase=='decode':
                                common += 4*4096*context*k
                                if layer==31:
                                    common += 2*4096*32000*k
                            c=common/(rates[0]*1e9)
                            experts=[E*k/(rates[node]*1e9) for node in placement]
                            serial=[PAYLOAD*k*8/(bw[node-1]*1e6) if node else 0. for node in placement]
                            total_s += c+(sum(experts) if placement==(0,0) else max(e+2*t+.006 for e,t in zip(experts,serial)))
                            total_j += 20*(c+sum(experts))+12*sum(serial)
                    sim=self.run_case(policy=policy,rates=rates,bandwidth=bw,propagation=.003,
                        placement=placement,full_layers=True)
                    self.assertEqual(sim.requests[0].status,'completed')
                    self.assertEqual(len(sim.transactions),96)
                    self.assertAlmostEqual(sim.requests[0].completion_s,total_s,places=8)
                    energy=3600*sum(l.compute_energy_wh+l.tx_energy_wh+l.rx_energy_wh for l in sim.ledgers.values())
                    self.assertAlmostEqual(energy,total_j,places=7)

    def test_tail_cancellation_does_not_wake_unchanged_head(self):
        # Component test using actual engine Request, Job and FIFOServer objects.
        sim=build(engine_module,self.directory())
        for rid in (0,1):
            r=engine_module.Request(rid,0.,100.,0,0,sim.templates[0])
            sim.requests[rid]=r
            j=sim.new_job(r,-1,'common_compute','compute',0,.1,'COMMON_COMPLETE',{'rid':rid},node=0)
            sim.compute[0].enqueue(j)
        events=len(sim.events)
        sim.compute[0].cancel_request(1)
        self.assertEqual(len(sim.events),events)
        self.assertEqual([j.request_id for j in sim.compute[0].queue],[0])
        self.assertEqual(sim.requests[1].outstanding_jobs,0)
        sim.evidence.abort_close()

    def test_all_cancelled_head_entries_emit_one_wake(self):
        sim=build(engine_module,self.directory())
        for rid in (0,1):
            sim.requests[rid]=engine_module.Request(rid,0.,100.,0,0,sim.templates[0])
        for rid in (0,0,1):
            j=sim.new_job(sim.requests[rid],-1,'common_compute','compute',0,.1,'COMMON_COMPLETE',{'rid':rid},node=0)
            sim.compute[0].enqueue(j)
        events=len(sim.events)
        sim.compute[0].cancel_request(0)
        self.assertEqual(len(sim.events),events+1)
        self.assertEqual([j.request_id for j in sim.compute[0].queue],[1])
        sim.compute[0].cancel_request(0)
        self.assertEqual(len(sim.events),events+1)
        self.assertEqual(sim.requests[0].outstanding_jobs,0)
        sim.evidence.abort_close()

if __name__=='__main__':
    report_path=None
    if '--report' in sys.argv:
        i=sys.argv.index('--report')
        report_path=Path(sys.argv[i+1])
        del sys.argv[i:i+2]
    outcome=unittest.main(verbosity=2,exit=False).result
    report={'python':sys.version,'status':'PASSED' if outcome.wasSuccessful() else 'FAILED',
        'test_methods':outcome.testsRun,'actual_simulations':len(RUN_RECEIPTS),
        'final_engine_sha256':hashlib.sha256(ENGINE_SOURCE.read_bytes()).hexdigest(),
        'scope':'Analytical checks of event timing, energy, scheduling, and resource accounting',
        'trace_validation':'config + native trace compatibility + per-group ascending complete layers',
        'simulation_checks':['independent event-time arithmetic','independent energy integration',
            'capacity clipping','per-resource non-overlap','top-2 join','KV and reservation release',
            'inclusive deadlines','future-arrival prefix invariance'],
        'rows':RUN_RECEIPTS}
    if report_path is not None:
        report_path.parent.mkdir(parents=True,exist_ok=True)
        report_path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','simulation_checks')}))
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
