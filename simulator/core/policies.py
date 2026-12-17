"""Explicit final policy bindings, installation and post-run policy audits.

Each simulator owns its controller/observer overrides. No module registry,
physical RNG, or another simulator instance is mutated at runtime.
"""
from __future__ import annotations

import csv
import gzip
import json
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path

from fedmoe import engine, quota
from fedmoe.common import atomic_write_json, require, sha256_json
from mpo_diag.overlay import DiagnosticOverlay
import route_policy
from policy_addons import ReadinessEager
from policy_switch import install_wait, switch_evidence, verify_native_sources
from ranking import install_ranking
from demand_policy.validate_occupancy import validate_occupancy

CORE_POLICIES = {
    'local': ('provider_local_fifo', 'Local-only'),
    'lf': ('federated_local_first_fifo', 'Local-first'),
    'eager': ('federated_cooperative_fifo', 'Eager'),
    'random': ('federated_random_feasible_fifo', 'Random'),
    route_policy.DEMAND: (engine.QUOTA_POLICY, 'Protected MPO'),
    'mpo_no_protection_wait': (engine.QUOTA_POLICY, 'MPO-NoProtection-Wait'),
}
QUOTA_ARMS = {
    f'mpo_route_{ranking}_q{suffix}': value
    for ranking in ('demand', 'random')
    for suffix, value in (('005', .005), ('010', .01), ('020', .02), ('050', .05))
    if (ranking, suffix) != ('demand', '010')
}
POLICIES = {
    **CORE_POLICIES,
    route_policy.LOCAL_FIRST: (engine.QUOTA_POLICY, 'Route-aware Local-first'),
    'route_aware_eager': ('federated_cooperative_fifo', 'Route-aware Eager'),
    **{arm: (engine.QUOTA_POLICY, arm) for arm in QUOTA_ARMS},
}
QUALIFIED_ROUTING_SOURCES = {
    "route_policy.py": "5b2610ced070f4985f5081f8a540c5111146832b0ddd768a1c66568667befee9",
    "demand_policy/policy.py": "3238b0bcf624f873bbf62ee5e102c25bce507dfa06af8239af954d103a973be4"
}


def verify_sources():
    verify_native_sources()
    root = Path(__file__).resolve().parent
    for relative, expected in QUALIFIED_ROUTING_SOURCES.items():
        require(sha256((root / relative).read_bytes()).hexdigest() == expected,
                f'Unqualified routing implementation: {relative}')


def expected_quota(arm):
    require(arm in POLICIES, 'Unknown scientific policy arm')
    if POLICIES[arm][0] != engine.QUOTA_POLICY:
        return None
    return {**quota.DEFAULT_QUOTA, 'foreign_compute_fraction': QUOTA_ARMS.get(arm, .01)}


def _validate_binding(sim, task):
    arm = task['arm']
    require(arm in POLICIES, f'Unknown policy arm {arm}')
    base, label = POLICIES[arm]
    require(sim.policy == base == task['base_policy'], 'Task/native policy mismatch')
    require(task.get('policy_label', label) == label, 'Task/scientific label mismatch')
    delay = task.get('stage_overhead_s', 0.)
    cache = task.get('cache_refresh_s', 0.)
    require(type(delay) in (int, float) and math.isfinite(delay) and delay >= 0., 'Invalid stage overhead')
    require(cache == 0., 'This release only qualifies fresh quotes')
    require(delay == 0. or arm == route_policy.DEMAND, 'Stage overhead is qualified for protected demand MPO only')
    planned_quota = QUOTA_ARMS.get(arm, .01 if base == engine.QUOTA_POLICY and arm != 'mpo_no_protection_wait' else None)
    require(task.get('quota_fraction', planned_quota) == planned_quota, 'Arm/planned quota mismatch')
    require(sim.quota_settings == expected_quota(arm), 'Native realized quota differs from arm')
    if base == engine.QUOTA_POLICY:
        expected = {**quota.DEFAULT_INFORMATION, 'control_round_trip_s': float(delay), 'cache_refresh_s': 0.}
        require(sim.information_settings == expected, 'Native realized information differs from plan')
    else:
        require(delay == 0. and sim.information_settings is None, 'Baseline has an unsupported information treatment')
    return arm, base, label


class InstalledPolicy:
    """Own the observer, stable scientific labels and post-run policy receipt."""

    def __init__(self, sim, task, output, observer, ranking=None):
        self.sim = sim
        self.task = deepcopy(task)
        self.output = Path(output)
        self.observer = observer
        self.ranking = ranking
        self.metrics = None
        self.audit_result = None
        self.aborted = False

    def finalize(self):
        require(not self.aborted, 'Cannot finalize an aborted policy observer')
        if self.metrics is not None:
            return self.metrics
        arm, base, label = _validate_binding(self.sim, self.task)
        metrics = deepcopy(self.observer.finalize())
        implementation_arm = metrics['arm']
        # Validate requester-gate and route-readiness invariants before labeling results.
        if isinstance(self.observer, route_policy.RouteOverlay):
            route_policy.validate_route_metrics(metrics)
        metrics['underlying_implementation_arm'] = implementation_arm
        metrics['arm'] = arm
        metrics['scientific_arm'] = arm
        metrics['policy_label'] = label
        metrics['engine_policy'] = base
        metrics['execution_semantics'] = {
            'scheduler': 'strict_nonpreemptive_fifo_with_immediate_cancelled_head_wakeup',
            'physical_energy': 'common_floor_wait_and_recheck_for_every_policy',
            'additional_donor_veto': base == engine.QUOTA_POLICY and arm != 'mpo_no_protection_wait',
        }
        if 'route_readiness' in metrics:
            metrics['route_readiness']['arm'] = arm
            metrics['design_scope']['bounded_probe_arms'] = [arm]
        if arm == 'mpo_no_protection_wait':
            metrics['donor_protection'] = switch_evidence(self.sim)
            metrics['design_scope']['same_engine_quota_guards_retained_for_all_mpo_arms'] = False
        if self.ranking is not None:
            metrics['diagnostic_treatment'] = self.ranking()
        if isinstance(self.observer, ReadinessEager):
            metrics['readiness_eager'] = {'mode': 'active' if self.observer.apply_readiness else 'shadow',
                                        'offers': dict(self.observer.offers)}
        metrics['coordination'] = {
            'fixed_overhead_per_quota_stage_s': float(self.task.get('stage_overhead_s', 0.)),
            'scope': 'before_local_evaluation_including_local_stages; fresh_quotes_after_delay',
            'stale_quote_experiment': False,
            'control_traffic_uses_data_links': False,
            'control_energy_modeled': False,
        }
        atomic_write_json(self.output / 'diagnostic_metrics.json', metrics)
        self.metrics = metrics
        return metrics

    def abort_close(self):
        """Close a failed run's diagnostic stream without creating success evidence."""
        if self.aborted or self.metrics is not None:
            return
        self.aborted = True
        if not self.observer.trace.closed:
            self.observer.trace.close()

    def audit(self):
        if self.audit_result is not None:
            return self.audit_result
        metrics = self.finalize()
        sim = self.sim
        arm, base, label = _validate_binding(sim, self.task)
        require(sim.horizon_seen, 'Policy audit requires a completed simulation')
        require(sim.evidence.requests_arrived == sim.total_request_count, 'Missing arrivals')
        require(sim.evidence.requests_completed + sim.evidence.requests_failed == sim.total_request_count,
                'Incomplete terminal request accounting')
        counters = metrics['counters']
        hist = {int(k): n for k, n in metrics['fresh_query_count_per_dispatch_attempt_histogram'].items()}
        require(all(k >= 0 and type(n) is int and n > 0 for k, n in hist.items()), 'Invalid query histogram')
        require(sum(hist.values()) == counters['dispatch_attempts_with_local_evaluation'] and
                sum(k*n for k, n in hist.items()) == counters['fresh_quote_queries'] and
                max(hist, default=0) == counters['max_fresh_queries_in_one_dispatch'],
                'Query histogram does not reconcile')
        require(metrics['analytical_equivalent']['total_bytes'] == 256*(counters['fresh_quote_queries']+counters['admission_attempts']),
                'Control equivalent accounting mismatch')
        require(not self.observer.blocked, 'Observer left a battery-block interval open')
        if arm == 'local':
            require(counters['fresh_quote_queries'] == counters['selected_foreign_branches'] == 0,
                    'Local-only crossed a provider boundary')
        if isinstance(self.observer, route_policy.RouteOverlay):
            normalized = deepcopy(metrics)
            normalized['arm'] = normalized['underlying_implementation_arm']
            normalized['route_readiness']['arm'] = normalized['arm']
            route_policy.validate_route_metrics(normalized)
            for provider, radios in self.observer.radios.items():
                own = set(sim.directory.controller(provider).node_set)
                require(set(radios.ledgers) == own, 'Readiness sees a foreign battery ledger')
                require(all(link.spec.u in own or link.spec.v in own for link in radios.links.values()),
                        'Readiness sees a nonincident private link')
        if base == engine.QUOTA_POLICY:
            federation = sim.quota_summary()
            require(federation['information_settings'] == sim.information_settings, 'Information reporting mismatch')
            require(federation['totals'].get('fresh_quote_queries',0) == counters['fresh_quote_queries'],
                    'Native/observer quote count mismatch')
            require(federation['totals'].get('admission_revalidations',0) == counters['admission_attempts'],
                    'Native/observer admission count mismatch')
            for row in federation['provider_rows']:
                budget = row['budget']
                require(budget['outstanding_flops'] == budget['outstanding_reservation_count'] == 0,
                        'Unreleased foreign work')
                if arm == 'mpo_no_protection_wait':
                    require(budget['enforcement'] == 'accounting_only' and budget['outstanding_limit_flops'] is None,
                            'NoProtection retained a work cap')
                    require(row['counters'].get('execution_rejected_foreign_energy_guard',0) == 0 and
                            row['counters'].get('execution_rejected_local_backlog_guard',0) == 0,
                            'NoProtection applied an extra execution veto')
                else:
                    supply = sum(n.compute_gflops*1e9 for n in sim.env.nodes if n.provider == row['provider'])
                    refill = supply*sim.quota_settings['foreign_compute_fraction']
                    cap = refill*sim.quota_settings['burst_window_s']
                    require(math.isclose(budget['refill_flops_s'],refill,rel_tol=1e-12) and
                            math.isclose(budget['burst_capacity_flops'],cap,rel_tol=1e-12) and
                            budget['peak_outstanding_flops'] <= cap*(1+1e-12), 'Provider quota binding mismatch')
            require(math.isclose(sim.federation_control_delay_s,
                                (sim.federation_control_stages-sim.evidence.failure_reasons.get('control_delay_exceeds_deadline',0))*float(self.task.get('stage_overhead_s',0.)),
                                rel_tol=1e-10,abs_tol=1e-9), 'Stage overhead accounting mismatch')
        else:
            federation = None
        if self.ranking is not None:
            treatment = metrics['diagnostic_treatment']
            feasible = {int(k):v for k,v in treatment['feasible_pair_count_histogram'].items()}
            selected = {int(k):v for k,v in treatment['selected_order_rank_histogram'].items()}
            require(sum(feasible.values()) == sum(selected.values()), 'Ranking count mismatch')
            require(counters['dispatched_stages'] <= sum(feasible.values()) <= counters['dispatch_attempts_with_local_evaluation'],
                    'Ranking call count mismatch')
            require(treatment['foreign_compute_fraction'] == QUOTA_ARMS[arm], 'Ranking quota mismatch')
            if arm.startswith('mpo_route_demand_'):
                require(treatment['first_choice_differs_from_mpo'] == 0, 'Deterministic quota arm changed order')
        records = {}
        request_file = sim.evidence.output_dir / 'requests.csv.gz'
        require(request_file.is_file(), 'Write native outputs before the policy audit')
        with gzip.open(request_file, 'rt', encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                rid = int(row['request_id'])
                require(rid not in records, 'Duplicate request in policy audit')
                records[rid] = dict(home_provider=int(row['home_provider']), status=row['status'],
                    arrival_s=float(row['arrival_s']), completion_s=float(row['completion_s']),
                    failure_reason=row['failure_reason'])
        require(len(records) == sim.total_request_count, 'Policy audit request count mismatch')
        sparse = self.output / 'sparse_causal_trace.jsonl.gz'
        if 'owner_gate' in metrics:
            failures = route_policy.frozen.validate_failure_trace(metrics, sparse, records)
            occupancy = validate_occupancy(metrics, records)
        else:
            # The ordinary diagnostic retains complete P1 failure snapshots.
            found = set()
            with gzip.open(sparse, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    event = json.loads(line)
                    if event['event'] != 'failure_snapshot':
                        continue
                    rid = event['request_id']
                    require(rid in records and rid not in found, 'Unexpected or repeated baseline failure snapshot')
                    record = records[rid]
                    require(record['home_provider'] == 1 and record['status'] == 'failed' and
                            record['failure_reason'] == event['reason'], 'Baseline failure snapshot mismatch')
                    found.add(rid)
            expected = {rid for rid,r in records.items() if r['home_provider']==1 and r['status']=='failed'}
            require(found == expected, 'Missing baseline P1 failure snapshots')
            failures, occupancy = {'1': len(found)}, None
        result = {
            'status': 'passed', 'scientific_arm': arm, 'policy_label': label, 'base_policy': base,
            'physical_execution_policy': 'common_fifo_wait_and_cancelled_head_wakeup',
            'requests': sim.total_request_count,
            'fresh_quotes': counters['fresh_quote_queries'],
            'max_fresh_quotes_per_dispatch': counters['max_fresh_queries_in_one_dispatch'],
            'additional_donor_protection': base == engine.QUOTA_POLICY and arm != 'mpo_no_protection_wait',
            'information_scope': 'provider_private_state_plus_compact_quotes_and_public_boundary_status',
            'prediction_is_advisory': True,
            'future_arrivals_used_for_decisions': False,
            'federation': federation,
            'failure_snapshots_by_home': failures,
            'owner_occupancy_audit': occupancy,
        }
        atomic_write_json(self.output / 'POLICY_AUDIT.json', result)
        self.audit_result = result
        return result


def install(sim, task, output):
    """Install exactly one declared arm on a fresh, correctly configured simulator."""
    verify_sources()
    arm, base, label = _validate_binding(sim, task)
    require(sim.now == 0. and not sim.events and not sim.requests and sim.jobs_created == 0,
            'Install policy before processing arrivals')
    require(not hasattr(sim,'_final_installed_policy'), 'Policy already installed')
    ranking = None
    if arm == 'mpo_no_protection_wait':
        install_wait(sim)
        observed = route_policy.RouteOverlay(sim, route_policy.DEMAND, output)
    elif arm in QUOTA_ARMS:
        observed = route_policy.RouteOverlay(sim, route_policy.DEMAND, output)
        ranking = install_ranking(sim, arm.startswith('mpo_route_random_'))
    elif arm in (route_policy.DEMAND, route_policy.LOCAL_FIRST):
        observed = route_policy.RouteOverlay(sim, arm, output)
    elif arm == 'route_aware_eager':
        observed = ReadinessEager(sim, output)
    else:
        observed = DiagnosticOverlay(sim, arm, output)
    result = InstalledPolicy(sim, task, output, observed, ranking)
    sim._final_installed_policy = result
    return result


def audit(sim, task, observer):
    require(observer.sim is sim and observer.task == task, 'Policy audit instance/task mismatch')
    return observer.audit()


def label_outputs(policy_dir, task, policy_audit):
    """Attach effective scientific labels without losing native protocol identity.

    Run after native write_outputs and policy audit, before condition validation
    and artifact hashing. Recompute the same semantic digest used by the native
    writer/validator, with exactly its existing timing exclusions.
    """
    policy_dir = Path(policy_dir)
    arm = task['arm']
    require(policy_audit['status'] == 'passed' and policy_audit['scientific_arm'] == arm,
            "Output labeling requires this task's passed policy audit")
    base, label = POLICIES[arm]
    metadata = {'scientific_variant': arm, 'paper_label': label, 'source_version': '1.24.0',
                'native_engine_policy': base}
    summary_path = policy_dir / 'summary.json'
    summary = json.loads(summary_path.read_text())
    summary.update(metadata)
    if arm == 'mpo_no_protection_wait':
        summary.setdefault('native_engine_label', summary['federation_policy'])
        summary['federation_policy'] = label
        summary['foreign_compute_budget_reservations'] = False
        summary['foreign_work_accounting_reservations'] = True
        summary.setdefault('nominal_protected_reference_quota', deepcopy(summary['revision_policy_settings']['quota']))
        summary['revision_policy_settings']['quota'] = policy_audit['federation']['quota_settings']
        summary['execution_floor_policy'] = 'common_fifo_wait_recheck_until_deadline'
    timing = {'semantic_digest', 'peak_rss_kib', 'simulation_elapsed_wall_s',
              'terminal_job_spool_peak_rows', 'terminal_job_spool_peak_bytes',
              'compact_terminal_job_reorder_peak_memory_bytes'}
    summary['semantic_digest'] = sha256_json({k:v for k,v in summary.items() if k not in timing})
    atomic_write_json(summary_path, summary)
    # Preserve paper_summary bytes and its native hash/compact attestation.
    # Scientific labels live in summary.json and POLICY.json; the NoProtection
    # admission section was already emitted with its effective settings.
    atomic_write_json(policy_dir / 'POLICY.json', {**metadata, 'policy_audit': policy_audit})
    return metadata
