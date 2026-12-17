"""Reconcile the matched ten-seed comparisons against verified study and reference tables."""
from collections import defaultdict
import csv, math, statistics
from pathlib import Path
import scope
import study_common as c
from reference_catalog import reference_plans

B=c.HERE/"reference_results"
TABLES=("service.csv","system_costs.csv","provider_resources.csv","policy_counters.csv")
KEYS={"service.csv":("home_provider",),"system_costs.csv":(),
      "provider_resources.csv":("provider",),"policy_counters.csv":("counter",)}
T95=2.2621571627409915

def write_csv(path, rows):
    c.require(bool(rows),"No rows to publish: "+str(path))
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)

def group(path, table, plan):
    by_id={t["id"]:t for t in plan["tasks"]}
    result=defaultdict(list);seen=set()
    for row in c.rows(path):
        t=by_id[row["task_id"]]; k=scope.key(row)
        c.require(k==scope.key(t) and row["input_id"]==t["input_id"],"Table row/task metadata differs")
        if "rate_rpm" in row:
            c.require(float(row["rate_rpm"])==float(t["rate_rpm"]),"Rate differs")
        sub=tuple(row[n] for n in KEYS[table])
        c.require((k,sub) not in seen,"Duplicate evidence row")
        seen.add((k,sub));result[k].append(row)
    c.require(set(result)=={scope.key(t) for t in plan["tasks"]},"Table cell coverage differs")
    return result

def canon(rows,table):
    ignored={"task_id","phase","purpose","input_id","case","experiment","value","policy_label"}
    return sorted([{k:v for k,v in r.items() if k not in ignored} for r in rows],
                  key=lambda r:tuple(r[n] for n in KEYS[table]))

def take_merged(analysis,plan):
    reference,federation=reference_plans(B)
    pby={scope.key(t):t for t in reference["tasks"]}
    fby={scope.key(t):t for t in federation["tasks"]}
    nby={scope.key(t):t for t in plan["tasks"]}
    grid=scope.target_grid();c.require(len(grid)==len(set(grid)),"Duplicate target grid")
    provenance={}
    for key in grid:
        if key in nby:
            t=nby[key];source="run";original=key
        elif key in pby:
            t=pby[key];source="reference";original=key
        elif key[0]=="core" and key[1]=="D1.00":
            original=(key[0],"B60",*key[2:]);t=fby[original];source="nominal_bandwidth"
        else:
            raise ValueError("Missing matched evidence for "+str(key))
        provenance[key]=(source,original,t)
    c.require(sum(v[0]=="run" for v in provenance.values())==scope.COUNT,"Study runs not all represented")
    merged={}
    for table in TABLES:
        a=group(B/("reference_"+table),table,reference)
        b=group(B/("federation_"+table),table,federation)
        d=group(analysis/table,table,plan)
        # Exact nominal D1 equivalence: 18 overlapping cells in every table.
        # The configuration hashes differ by the scenario label and explicit 1x multiplier.
        for seed in (101,102,103):
            for arm in scope.ARMS:
                k=("core","D1.00",seed,arm,0.0);q=("core","B60",seed,arm,0.0)
                c.require(canon(a[k],table)==canon(a[q],table),"D1/B60 retained outcomes differ: "+table)
                x=pby[k];y=pby[q]
                c.require(x["expected_request_identity_sha256"]==y["expected_request_identity_sha256"] and
                          {i:j for i,j in x["expected_input_binding"]["matched_inputs"].items() if i!="physical_config_sha256"}==
                          {i:j for i,j in y["expected_input_binding"]["matched_inputs"].items() if i!="physical_config_sha256"},
                          "D1/B60 reference matched inputs differ")
        result=[]
        for k,(source,original,task) in provenance.items():
            evidence=(d if source=="run" else a if source=="reference" else b)[original]
            for row in evidence:
                result.append({"analysis_case":k[1],"evidence_source":source,
                               "original_case":original[1],**row})
        merged[table]=result
    return merged,provenance

def stats(vals):
    c.require(len(vals)==10 and all(math.isfinite(v) for v in vals),"Expected ten finite seed values")
    mean=statistics.mean(vals);half=T95*statistics.stdev(vals)/math.sqrt(10)
    return {"n":10,"mean":mean,"ci95_lower":mean-half,"ci95_upper":mean+half}

def summarize(merged):
    sv={};cost={}
    def k(r):
        return (r["phase"],r["analysis_case"],int(r["seed"]),r["arm"],float(r["stage_overhead_s"]))
    for row in merged["service.csv"]:
        kk=k(row);v=sv.setdefault(kk,{})
        c.require(row["home_provider"] not in v,"Duplicate service row")
        v[row["home_provider"]]=row
    for row in merged["system_costs.csv"]:
        kk=k(row);c.require(kk not in cost,"Duplicate costs");cost[kk]=row
    c.require(set(sv)==set(scope.target_grid())==set(cost),"Missing combined cells")
    seed_rows=[]
    for key,rows in sv.items():
        c.require(set(rows)=={"all","0","1","2"},"Provider rows missing")
        n=int(rows["all"]["offered"]);done=int(rows["all"]["completed"])
        c.require(n>0 and n==sum(int(rows[str(p)]["offered"]) for p in range(3)) and
                  done==sum(int(rows[str(p)]["completed"]) for p in range(3)) and
                  0<=done<=n,"Provider counts do not reconcile")
        for r in rows.values():
            offered=int(r["offered"]); completed=int(r["completed"])
            c.require(0<=completed<=offered and int(r["failed"])==offered-completed,"Bad count")
            if offered:
                c.require(math.isclose(float(r["completion_ratio"]),completed/offered,abs_tol=1e-12),"Bad ratio")
        cr=cost[key]
        c.require(int(cr["offered"])==n and int(cr["completed"])==done,"Service/cost count mismatch")
        peer_n=sum(int(rows[str(p)]["offered"]) for p in (1,2))
        peer_done=sum(int(rows[str(p)]["completed"]) for p in (1,2))
        seed_rows.append({"phase":key[0],"case":key[1],"seed":key[2],"arm":key[3],"delay_s":key[4],
                          "offered":n,"completed":done,"completion_pct":100*done/n,
                          "peer_offered":peer_n,"peer_completed":peer_done,"peer_completion_pct":100*peer_done/peer_n,
                          "foreign_branches":int(cr["selected_foreign_branches"]),
                          "dynamic_service_energy_wh":float(cr["dynamic_service_energy_wh"]),
                          "evidence_source":rows["all"]["evidence_source"],
                          "task_id":rows["all"]["task_id"]})
    by={(r["phase"],r["case"],r["seed"],r["arm"],r["delay_s"]):r for r in seed_rows}
    groups=defaultdict(list)
    for row in seed_rows:groups[(row["phase"],row["case"],row["arm"],row["delay_s"])].append(row)
    summaries=[]
    for (phase,case,arm,delay),rows in groups.items():
        c.require({r["seed"] for r in rows}==set(scope.SEEDS),"Missing ten seed cohort")
        for metric in ("completion_pct","peer_completion_pct","foreign_branches","dynamic_service_energy_wh"):
            summaries.append({"phase":phase,"case":case,"arm":arm,"delay_s":delay,"metric":metric,
                              **stats([r[metric] for r in rows]),
                              "pooled_offered":sum(r["offered"] for r in rows),
                              "pooled_completed":sum(r["completed"] for r in rows),
                              "pooled_peer_offered":sum(r["peer_offered"] for r in rows),
                              "pooled_peer_completed":sum(r["peer_completed"] for r in rows)})
    specs=[]
    for arm in scope.ARMS:
        for case in scope.BANDWIDTH_FULL:
            if case!="D0.25":specs.append(("bandwidth_vs_0.25",("core",case,arm,0.0),("core","D0.25",arm,0.0)))
    for case in scope.DELAY_CASES:
        for delay in (.02,.05):
            specs.append(("stage_delay",("delay",case,"mpo_route_demand_4q",delay),
                          ("core",case,"mpo_route_demand_4q",0.0)))
    for case in scope.READY_CASES:
        for arm in ("eager","mpo_no_protection_wait"):
            specs.append(("readiness_control",("support",case,"route_aware_eager",0.0),("core",case,arm,0.0)))
    contrasts=[]
    for label,candidate,reference in specs:
        for metric in ("completion_pct","peer_completion_pct","foreign_branches","dynamic_service_energy_wh"):
            vals=[]
            for seed in scope.SEEDS:
                a=by[(candidate[0],candidate[1],seed,candidate[2],candidate[3])]
                b=by[(reference[0],reference[1],seed,reference[2],reference[3])]
                c.require(a["offered"]==b["offered"] and a["peer_offered"]==b["peer_offered"],"Paired input count differs")
                vals.append(a[metric]-b[metric])
            contrasts.append({"family":label,"candidate_case":candidate[1],"candidate_arm":candidate[2],
                              "candidate_delay_s":candidate[3],"reference_case":reference[1],
                              "reference_arm":reference[2],"reference_delay_s":reference[3],"metric":metric,**stats(vals)})
    return seed_rows,summaries,contrasts

def build_exports(analysis,destination,plan,status):
    c.require(status["status"]=="COMPLETE" and status["verified_tasks"]==scope.COUNT,"Incomplete study cohort")
    merged,provenance=take_merged(analysis,plan)
    seed_rows,summaries,contrasts=summarize(merged)
    for table,rows in merged.items():write_csv(destination/table,rows)
    for name,rows in (("seed_metrics.csv",seed_rows),("ten_seed_summary.csv",summaries),("paired_contrasts.csv",contrasts)):
        write_csv(destination/name,rows)
    # Preserve source task identifiers when B60 supplies nominal-bandwidth D1.00 evidence.
    prov=[{"phase":k[0],"analysis_case":k[1],"seed":k[2],"arm":k[3],"delay_s":k[4],
           "evidence_source":v[0],"original_case":v[1][1],"task_id":v[2]["id"],
           "input_identity_sha256":v[2]["expected_request_identity_sha256"],
           "matched_input_sha256":v[2]["expected_input_binding"]["matched_input_sha256"]}
          for k,v in provenance.items()]
    write_csv(destination/"cell_provenance.csv",prov)
    result={"status":"COMPLETE","schema":"orbital_moe_paper10_exports_v1",
            "new_cells":scope.COUNT,"matched_cells":len(seed_rows),"seeds":list(scope.SEEDS),
            "source_plan_sha256":plan["plan_sha256"],"source_release_sha256":status["release_sha256"],
            "retained_cells":len(seed_rows)-scope.COUNT,"interval":"pointwise paired Student-t 95%, df=9; no multiplicity adjustment",
            "D1.00_mapping":"D1.00 seeds 101-103; nominal-bandwidth B60 seeds 104-110; equivalence checked",
            "files":{p.name:{"sha256":c.sha(p),"bytes":p.stat().st_size} for p in sorted(destination.iterdir()) if p.is_file()}}
    c.write(destination/"PAPER10_READY.json",result)
    return result
