"""One isolated authoritative-trace cell to test native validation after labeling."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'core'))
import policies
from fedmoe.common import atomic_write_json
from fedmoe.engine import Simulator
from fedmoe.validation import validate_condition
from mpo_diag.experiment import prepare_condition


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=('mpo_route_demand_4q','mpo_no_protection_wait'),required=True)
    parser.add_argument('--mode',choices=('full','compact'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    task={'arm':args.arm,'base_policy':policies.POLICIES[args.arm][0],
        'policy_label':policies.POLICIES[args.arm][1],
        'quota_fraction':.01 if args.arm=='mpo_route_demand_4q' else None,
        'stage_overhead_s':0.,'cache_refresh_s':0.,'seed':101,'rate_rpm':2.,
        'config_file':'tests/fixtures/B90_prefix_config.json','evidence_mode':args.mode,'max_requests':1}
    args.output.mkdir(parents=True,exist_ok=False)
    condition=args.output/'condition'
    cfg,env,templates,arrivals,metadata,binding=prepare_condition(ROOT,task,condition)
    metadata['evidence_architecture']=('incremental_gzip_semantic_hash_bounded_live_state'
        if args.mode=='full' else 'compact_sufficient_statistics_count_only_high_volume_streams')
    atomic_write_json(condition/'metadata.json',metadata)
    out=condition/task['base_policy']
    sim=Simulator(cfg,env,templates,arrivals,task['base_policy'],out,evidence_mode=args.mode)
    installed=policies.install(sim,task,args.output/'diagnostics')
    sim.run();sim.write_outputs(out,metadata)
    installed.finalize();audit=installed.audit()
    paper_before=(out/'paper_summary.json').read_bytes()
    attest_path=out/'COMPACT_EVIDENCE_ATTESTATION.json'
    attest_before=attest_path.read_bytes() if attest_path.exists() else None
    policies.label_outputs(out,task,audit)
    assert (out/'paper_summary.json').read_bytes()==paper_before,'Labeling altered paper summary bytes'
    if attest_before is not None:
        assert attest_path.read_bytes()==attest_before,'Labeling altered native compact attestation'
    atomic_write_json(condition/'condition_summary.json',
        {task['base_policy']:json.loads((out/'summary.json').read_text())})
    (condition/'SIMULATION_COMPLETE').write_text('complete\n')
    validated=validate_condition(condition,args.output/'VALIDATION.json',trace_override=ROOT/'data/mixtral_traces.jsonl')
    assert validated['status']=='passed'
    result={'status':'passed','arm':args.arm,'mode':args.mode,'authoritative_trace_requests':len(arrivals),
        'terminal_requests':sim.evidence.requests_completed+sim.evidence.requests_failed,
        'paper_summary_sha256_preserved':hashlib.sha256(paper_before).hexdigest(),
        'native_validation_status':validated['status'],'policy_audit_status':audit['status'],
        'labeling_preserved_paper_and_attestation_bytes':True}
    atomic_write_json(args.output/'PROBE.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
