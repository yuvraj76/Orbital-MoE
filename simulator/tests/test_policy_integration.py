"""Real three-satellite integration tests of every final policy arm."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import MethodType
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'core'))
from fedmoe.config import StudyConfig, load_config, validate_config
from fedmoe.environment import ArrivalRecord, build_environment
from fedmoe.trace import Stage, TraceTemplate, audit_templates, validate_trace_compatibility
from fedmoe import engine, quota
from fedmoe.common import sha256_json
from demand_policy.policy import OwnerDemandOverlay
from policy_addons import ReadinessEager
from policy_switch import UncappedWorkLedger
import policies
import route_policy

RUNS = []


def task_for(arm, delay=0.):
    return {'arm': arm, 'base_policy': policies.POLICIES[arm][0], 'policy_label': policies.POLICIES[arm][1],
            'quota_fraction': policies.QUOTA_ARMS.get(arm, .01 if policies.POLICIES[arm][0] == engine.QUOTA_POLICY and arm != 'mpo_no_protection_wait' else None),
            'cache_refresh_s': 0., 'stage_overhead_s': delay}


def fixture(out, arm, *, rates=(.01,80.,100.), bandwidth=(.065536,.065536,.065536),
            propagation=.125, placement=(1,2), deadline=100., arrivals=(0.,),
            socs=(.8,.8,.8), solar=0., phase=0., delay=0., mode='full'):
    raw=copy.deepcopy(load_config(ROOT/'core/configs/four_node_two_provider.json').raw)
    raw['name']='final_policy_three_satellite_audit'
    raw['providers']['count']=3
    raw['model']['layers']=1
    raw['compute']['heterogeneity']['enabled']=False
    raw['topology'].update(provider_by_node=[0,1,2],propagation_s=propagation,
        links=[dict(u=u,v=v,kind='cross_provider',bandwidth_mbps=b)
               for (u,v),b in zip(((0,1),(0,2),(1,2)),bandwidth)])
    raw['battery'].update(capacity_wh=[50.,50.],initial_soc=[.8,.8],background_power_w=0.,
        solar_power_w=[solar,solar],tx_power_w=4.,rx_power_w=2.)
    raw['experiment'].update(arrival_horizon_s=max(arrivals)+1.,deadline_s=deadline)
    raw['revision']={'quota':policies.expected_quota(arm) or dict(quota.DEFAULT_QUOTA),
        'information':{**quota.DEFAULT_INFORMATION,'control_round_trip_s':delay}}
    cfg=StudyConfig(raw);validate_config(cfg)
    env=build_environment(cfg,101)
    env=replace(env,nodes=tuple(replace(n,compute_gflops=rates[n.node],compute_power_w=20.,
        initial_soc=socs[n.node],solar_power_w=solar,sunlight_phase_s=phase) for n in env.nodes),
        placement={'L0E0':(placement[0],),'L0E1':(placement[1],)})
    template=TraceTemplate(0,'analytic_policy_test','fixture',1,0,
        (Stage('prefill',0,0,(0,1),(.5,.5),1,8192,0),))
    profile={**audit_templates([template]),'records_rejected':0,'full_layer_count':1}
    validate_trace_compatibility(cfg,[template],profile)
    records=[ArrivalRecord(i,t,0.,0,0) for i,t in enumerate(arrivals)]
    sim=engine.Simulator(cfg,env,[template],records,policies.POLICIES[arm][0],out,
        capture_evidence=True,evidence_mode=mode)
    return sim,task_for(arm,delay)


class PolicyIntegration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='mpo_policy_integration_')
        self.root=Path(self.temp.name)
        self.index=0
    def tearDown(self):
        self.temp.cleanup()
    def path(self):
        self.index+=1
        return self.root/str(self.index)
    def execute(self,arm,**kwargs):
        output=self.path()
        sim,task=fixture(output,arm,**kwargs)
        installed=policies.install(sim,task,Path(str(output)+'_diagnostics'))
        sim.run();sim.write_outputs(output,{})
        metrics=installed.finalize()
        receipt=installed.audit()
        policies.label_outputs(output,task,receipt)
        self.assertEqual(receipt['status'],'passed')
        self.assertTrue(all(not c.assignments for c in sim.directory._controllers.values()))
        self.assertTrue(all(r.kv_released and not r.outstanding_jobs for r in sim.requests.values()))
        self.assertTrue(all(not l.active and l.first_active_reserve_violation is None for l in sim.ledgers.values()))
        # Independent realized energy from service intervals, including failed requests.
        expected=0.
        for a in sim.activities:
            expected+=(20. if a['server_type']=='compute' else 6.)*a['duration_s']
        actual=3600*sum(l.compute_energy_wh+l.tx_energy_wh+l.rx_energy_wh for l in sim.ledgers.values())
        self.assertAlmostEqual(expected,actual,places=7)
        RUNS.append({'test':self._testMethodName,'arm':arm,'mode':kwargs.get('mode','full'),
            'statuses':[r.status for r in sim.requests.values()],
            'completion_s':[r.completion_s for r in sim.requests.values()],
            'fresh_quotes':receipt['fresh_quotes'],'policy_audit_status':receipt['status']})
        return sim,installed,metrics,receipt

    def test_all_final_arms_execute_actual_simulator(self):
        for arm in policies.POLICIES:
            with self.subTest(arm=arm):
                local=arm=='local'
                sim,_,metrics,receipt=self.execute(arm,placement=(0,0) if local else (1,2))
                self.assertEqual(sim.requests[0].status,'completed')
                common=84246528/(.01e9)
                expected=common+2*352321536/(.01e9) if local else common+2.+.25+352321536/(80e9)
                self.assertAlmostEqual(sim.requests[0].completion_s,expected,places=8)
                self.assertEqual(metrics['scientific_arm'],arm)
                if 'route_readiness' in metrics:
                    self.assertLessEqual(receipt['max_fresh_quotes_per_dispatch'],4)

    def test_no_protection_matches_requester_and_fifo_when_guards_do_not_bind(self):
        a,_,ma,_=self.execute(route_policy.DEMAND)
        b,_,mb,receipt=self.execute('mpo_no_protection_wait')
        self.assertEqual(a.activities,b.activities)
        self.assertEqual(a.decisions,b.decisions)
        self.assertEqual(ma['owner_gate'],mb['owner_gate'])
        self.assertFalse(receipt['additional_donor_protection'])
        self.assertTrue(all(isinstance(c.foreign_budget,UncappedWorkLedger) for c in b.directory._controllers.values()))
        self.assertEqual(mb['donor_protection']['execution_floor_policy'],'common_fifo_wait_recheck_until_deadline')

    def test_no_protection_uses_actual_common_solar_wait(self):
        kw=dict(rates=(20.,20.,60.),bandwidth=(65.536,65.536,65.536),propagation=.003,
            placement=(1,1),socs=(.8,10.00023/50.,.8),solar=20.,phase=59.5,deadline=3.)
        eager,_,_,_=self.execute('eager',**kw)
        off,_,_,audit=self.execute('mpo_no_protection_wait',**kw)
        self.assertEqual(off.requests[0].status,'completed')
        self.assertAlmostEqual(off.requests[0].completion_s,.5216160768,places=10)
        self.assertEqual(eager.activities,off.activities)
        for row in audit['federation']['provider_rows']:
            self.assertEqual(row['counters'].get('execution_rejected_foreign_energy_guard',0),0)

    def test_protection_denies_extra_margin_and_noprotection_preserves_common_floor(self):
        protected,_,_,_=self.execute(route_policy.DEMAND,socs=(.8,.202,.8))
        off,_,_,_=self.execute('mpo_no_protection_wait',socs=(.8,.202,.8))
        self.assertEqual(protected.requests[0].failure_reason,'no_admissible_expert_pair')
        self.assertEqual(off.requests[0].status,'completed')
        physical,_,_,_=self.execute('mpo_no_protection_wait',socs=(.8,.19,.8),deadline=12.)
        self.assertEqual(physical.requests[0].status,'failed')
        self.assertTrue(all(l.first_active_reserve_violation is None for l in physical.ledgers.values()))

    def test_effective_output_labels_and_digest(self):
        sim,_,_,audit=self.execute('mpo_no_protection_wait')
        out=sim.evidence.output_dir
        summary=json.loads((out/'summary.json').read_text())
        paper=json.loads((out/'paper_summary.json').read_text())
        self.assertEqual(summary['federation_policy'],'MPO-NoProtection-Wait')
        self.assertEqual(summary['scientific_variant'],'mpo_no_protection_wait')
        self.assertIsNone(summary['revision_policy_settings']['quota']['foreign_compute_fraction'])
        self.assertEqual(summary['nominal_protected_reference_quota']['foreign_compute_fraction'],.01)
        self.assertEqual(paper['federation_admission']['scientific_arm'],'MPO-NoProtection-Wait')
        omitted={'semantic_digest','peak_rss_kib','simulation_elapsed_wall_s','terminal_job_spool_peak_rows',
                 'terminal_job_spool_peak_bytes','compact_terminal_job_reorder_peak_memory_bytes'}
        self.assertEqual(summary['semantic_digest'],sha256_json({k:v for k,v in summary.items() if k not in omitted}))
        before=(out/'summary.json').read_bytes()
        policies.label_outputs(out,task_for('mpo_no_protection_wait'),audit)
        self.assertEqual(before,(out/'summary.json').read_bytes())

    def test_private_capabilities_reject_foreign_state(self):
        sim,task=fixture(self.path(),route_policy.DEMAND)
        obs=policies.install(sim,task,self.path())
        for p,radio in obs.observer.radios.items():
            own=set(sim.directory.controller(p).node_set)
            self.assertEqual(set(radio.ledgers),own)
            forbidden=next(n.node for n in sim.env.nodes if n.node not in own)
            view=sim.directory.controller(p).local_view(sim)
            with self.assertRaises(RuntimeError):
                view.estimate_compute_finish(forbidden,1.,0.)
            with self.assertRaises(RuntimeError):
                view.estimate_operation_battery(forbidden,0.,1.,1.)
            with self.assertRaises(RuntimeError):
                view.estimate_path_finish((p,forbidden),8192,0.)
            with self.assertRaises(ValueError):
                radio.segment((p,forbidden),8192,0.,0.)
        obs.observer.trace.close();sim.evidence.abort_close()

    def test_requester_receives_only_compact_remote_choices(self):
        sim,task=fixture(self.path(),route_policy.DEMAND)
        obs=policies.install(sim,task,self.path())
        received=[]
        original=sim.directory.remote_choices
        def observe(_directory,*args,**kwargs):
            choices=original(*args,**kwargs)
            received.extend(choices)
            return choices
        sim.directory.remote_choices=MethodType(observe,sim.directory)
        sim.run();sim.write_outputs(sim.evidence.output_dir,{})
        obs.finalize();obs.audit()
        self.assertTrue(received)
        for choice in received:
            self.assertIsNone(choice.target_node)
            self.assertIsNone(choice.local_forward_path)
            self.assertIsNone(choice.local_return_path)
            self.assertEqual(set(choice.quote.public_dict()),{'quote_id','provider','ingress_node','expert_identity',
                'estimated_internal_delay_s','battery_feasible','quote_time_s'})
        self.assertTrue(all(row['quote_target_exposed']==0 for row in sim.decisions))

    def test_future_arrivals_cannot_change_first_request(self):
        for arm in (route_policy.DEMAND,'mpo_no_protection_wait','route_aware_eager','random'):
            with self.subTest(arm=arm):
                first,_,_,_=self.execute(arm)
                future,_,_,_=self.execute(arm,arrivals=(0.,50.,51.))
                self.assertEqual(first.requests[0].completion_s,future.requests[0].completion_s)
                self.assertEqual(first.activities,[r for r in future.activities if r['request_id']==0])
                self.assertEqual(first.decisions,[r for r in future.decisions if r['request_id']==0])

    def test_endpoint_forecast_is_read_only_and_models_recovery(self):
        sim,task=fixture(self.path(),route_policy.DEMAND,rates=(20.,40.,60.),socs=(.8,9.9999/50,.8),solar=20.,phase=59.5)
        ledger=sim.ledgers[1]
        before=copy.deepcopy({k:v for k,v in ledger.__dict__.items() if k not in ('cfg','node')})
        self.assertFalse(route_policy.endpoint_ready(ledger,0.,.001,4.))
        self.assertTrue(route_policy.endpoint_ready(ledger,1.,.001,4.))
        after={k:v for k,v in ledger.__dict__.items() if k not in ('cfg','node')}
        self.assertEqual(before,after)
        sim.evidence.abort_close()

    def test_route_shadow_preserves_frozen_parent_decisions(self):
        sims=[]
        for shadow in (False,True):
            sim,_=fixture(self.path(),route_policy.DEMAND)
            obs=(route_policy.RouteOverlay(sim,route_policy.SHADOW,self.path()) if shadow else OwnerDemandOverlay(sim,self.path()))
            sim.run();sim.write_outputs(sim.evidence.output_dir,{})
            obs.finalize();sims.append(sim)
        self.assertEqual(sims[0].activities,sims[1].activities)
        self.assertEqual(sims[0].decisions,sims[1].decisions)

    def test_eager_readiness_shadow_preserves_native_eager(self):
        native,_,_,_=self.execute('eager')
        sim,_=fixture(self.path(),'eager')
        obs=ReadinessEager(sim,self.path(),apply_readiness=False)
        sim.run();sim.write_outputs(sim.evidence.output_dir,{});obs.finalize()
        self.assertEqual(native.activities,sim.activities)
        self.assertEqual(native.decisions,sim.decisions)

    def test_stage_delay_applies_to_closed_gate_and_fresh_quotes(self):
        plain,_,_,_=self.execute(route_policy.DEMAND,rates=(80.,80.,100.),placement=(0,0))
        delayed,_,metrics,audit=self.execute(route_policy.DEMAND,rates=(80.,80.,100.),placement=(0,0),delay=.02)
        self.assertAlmostEqual(delayed.requests[0].completion_s-plain.requests[0].completion_s,.02,places=10)
        self.assertEqual(audit['fresh_quotes'],0)
        self.assertEqual(metrics['coordination']['stale_quote_experiment'],False)
        foreign,_,_,_=self.execute(route_policy.DEMAND,delay=.05)
        self.assertTrue(all(float(r['quote_time_s'])>=84246528/(.01e9)+.05 for r in foreign.decisions))
        expired,_,_,_=self.execute(route_policy.DEMAND,rates=(20.,80.,100.),deadline=.01,delay=.05)
        self.assertEqual(expired.requests[0].failure_reason,'control_delay_exceeds_deadline')

    def test_full_compact_policy_outcomes_match(self):
        for arm in policies.CORE_POLICIES:
            with self.subTest(arm=arm):
                kw={'placement':(0,0)} if arm=='local' else {}
                a,_,ma,_=self.execute(arm,mode='full',**kw)
                b,_,mb,_=self.execute(arm,mode='compact',**kw)
                self.assertEqual(a.activities,b.activities)
                self.assertEqual(a.decisions,b.decisions)
                self.assertEqual(ma['counters'],mb['counters'])

    def test_native_condition_validation_after_label_full_and_compact(self):
        for arm in (route_policy.DEMAND,'mpo_no_protection_wait'):
            for mode in ('full','compact'):
                with self.subTest(arm=arm,mode=mode):
                    output=self.path()
                    result=subprocess.run([sys.executable,'-B',str(ROOT/'tests/native_output_probe.py'),
                        '--arm',arm,'--mode',mode,'--output',str(output)],capture_output=True,text=True)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                    receipt=json.loads((output/'PROBE.json').read_text())
                    self.assertEqual(receipt['native_validation_status'],'passed')
                    self.assertTrue(receipt['labeling_preserved_paper_and_attestation_bytes'])
                    RUNS.append({'test':self._testMethodName,**receipt})

    def test_abort_closes_diagnostics_without_success_evidence(self):
        sim,task=fixture(self.path(),route_policy.DEMAND)
        output=self.path()
        installed=policies.install(sim,task,output)
        installed.abort_close();installed.abort_close()
        self.assertTrue(installed.observer.trace.closed)
        self.assertTrue(installed.aborted)
        self.assertFalse((output/'diagnostic_metrics.json').exists())
        self.assertFalse((output/'POLICY_AUDIT.json').exists())
        with self.assertRaises(RuntimeError):installed.finalize()
        with self.assertRaises(RuntimeError):installed.audit()
        sim.evidence.abort_close()

    def test_invalid_bindings_fail_before_installation(self):
        sim,task=fixture(self.path(),route_policy.DEMAND)
        changed={**task,'cache_refresh_s':1.}
        with self.assertRaises(RuntimeError):policies.install(sim,changed,self.path())
        changed={**task,'base_policy':'federated_cooperative_fifo'}
        with self.assertRaises(RuntimeError):policies.install(sim,changed,self.path())
        self.assertFalse(hasattr(sim,'_final_installed_policy'))
        sim.evidence.abort_close()


if __name__=='__main__':
    report=None
    if '--report' in sys.argv:
        i=sys.argv.index('--report');report=Path(sys.argv[i+1]);del sys.argv[i:i+2]
    outcome=unittest.main(verbosity=2,exit=False).result
    receipt={'status':'PASSED' if outcome.wasSuccessful() else 'FAILED','test_methods':outcome.testsRun,
        'recorded_policy_runs':len(RUNS),'rows':RUNS,'python':sys.version,
        'sources':{str(p.relative_to(ROOT/'core')):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'core').rglob('*.py') if '__pycache__' not in p.parts}}
    if report:
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(receipt,indent=2)+'\n')
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
