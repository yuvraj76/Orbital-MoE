#!/usr/bin/env python3
"""Generate or verify the fixed ten-seed study inputs.

Default: regenerate outside the release and compare with the frozen design.
--write: initialize an empty design directory (never replace a frozen design).

The simulator input generator supplies the physical inputs. Request identities are
independently reconstructed from CSV inputs, resource tables and raw trace JSON,
without importing the engine or its request construction/identity functions.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent / "simulator"
PARENT_SOURCE_SHA256 = "44c3859367a798051aec46670cabf4e330defaf2b7cb6db9cd21ee1f8b04ddbb"
PARENT_PLAN_SHA256 = "b7a63853ff16c1df7a38412e7b04a3405ae854f47c95fb0bee6f786672fe8a42"
TRACE_SHA256 = "ce1909e812873ac3f0de87dae1c0bbf196add945b8fa298696123aa0a4c41513"
CAMPAIGN = "orbital_moe_paper10_10seeds_extension_v1"
sys.path.insert(0, str(ROOT))
import scope as scope
SEEDS = tuple(range(104, 111))
ARMS = ("local", "lf", "eager", "random", "mpo_route_demand_4q", "mpo_no_protection_wait")
IDENTITY_FIELDS = ("request_id", "arrival_s", "deadline_s", "source_node", "home_provider",
                   "template_id", "trace_id", "stages_total", "kv_bytes")
INPUT_ARTIFACTS = ("arrivals.csv.gz", "config.json", "metadata.json", "resource_tables.json",
                   "static_memory.json", "trace_audit.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def csv_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                "Invalid CSV header: " + str(path))
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows), "Malformed CSV")
    return rows


def verify_parent():
    manifest = read(PARENT / "RELEASE_MANIFEST.json")
    require(manifest["files_sha256"] == PARENT_SOURCE_SHA256 and
            digest(manifest["files"]) == PARENT_SOURCE_SHA256, "Frozen parent identity changed")
    for relative, expected in manifest["files"].items():
        path = PARENT / relative
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts and
                not path.is_symlink() and PARENT in path.resolve().parents, "Unsafe parent path")
        require(path.is_file() and path.stat().st_size == expected["bytes"] and
                sha(path) == expected["sha256"], "Parent file changed: " + relative)
    require(all(path.relative_to(PARENT).as_posix() in manifest["files"]
                for path in PARENT.rglob("*.py")), "Unmanifested parent Python source")
    plan = read(PARENT / "design/PLAN.json")
    require(plan["plan_sha256"] == PARENT_PLAN_SHA256 and
            digest({key: value for key, value in plan.items() if key != "plan_sha256"}) ==
            PARENT_PLAN_SHA256, "Frozen parent plan changed")
    require(sha(PARENT / "data/mixtral_traces.jsonl") == TRACE_SHA256, "Frozen trace changed")
    return plan


def trace_identity_metadata():
    """Read only immutable fields directly from the fixed JSONL trace bank."""
    result = []
    with (PARENT / "data/mixtral_traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            result.append({"template_id": len(result), "trace_id": record["trace_id"],
                           "prompt_tokens": record["prompt_tokens"],
                           "decode_tokens": record["decode_tokens"],
                           "stages_total": len(record["stages"])})
    require(len(result) == 72, "Expected the complete 72-template frozen trace bank")
    return result


def request_identities(condition, trace_rows):
    """Derive the nine immutable fields without using simulator request records."""
    raw = read(condition / "config.json")
    nodes = read(condition / "resource_tables.json")["nodes"]
    owners = {int(node["node"]): int(node["provider"]) for node in nodes}
    require(len(owners) == 66, "Expected all 66 nodes")
    arrivals = csv_rows(condition / "arrivals.csv.gz")
    result = []
    for rid, arrival in enumerate(arrivals):
        template = trace_rows[int(arrival["template_index"])]
        source = int(arrival["source_node"])
        fields = {
            "request_id": rid,
            "arrival_s": float(arrival["arrival_s"]),
            "deadline_s": float(arrival["arrival_s"]) + float(raw["experiment"]["deadline_s"]),
            "source_node": source,
            "home_provider": owners[source],
            "template_id": template["template_id"],
            "trace_id": template["trace_id"],
            "stages_total": template["stages_total"],
            "kv_bytes": (template["prompt_tokens"] + template["decode_tokens"]) *
                        int(raw["memory"]["kv_bytes_per_context_token"]),
        }
        result.append({key: str(fields[key]) for key in IDENTITY_FIELDS})
    return result


def parent_task(plan, case, seed, arm):
    matches = [task for task in plan["tasks"] if task["phase"] == "core" and
               (task["case"], task["seed"], task["arm"]) == (case, seed, arm)]
    require(len(matches) == 1, "Missing or duplicate parent template")
    return matches[0]


def generate_one(work, output, template_task, seed):
    from mpo_diag.experiment import prepare_condition

    input_id = f"{template_task['case']}_s{seed}"
    source = PARENT / "design" / template_task["config_file"]
    staging = work / (output.name + "_generator")
    staging.mkdir()
    (staging / "data").mkdir()
    # This temporary link is never copied into scientific outputs.
    (staging / "data/mixtral_traces.jsonl").symlink_to(PARENT / "data/mixtral_traces.jsonl")
    shutil.copyfile(source, staging / "config.json")
    spec = {"seed": seed, "rate_rpm": template_task["rate_rpm"], "max_requests": None,
            "base_policy": template_task["base_policy"], "arm": template_task["arm"],
            "config_file": "config.json", "evidence_mode": "compact"}
    cfg, env, templates, arrivals, metadata, binding = prepare_condition(staging, spec, output)
    require((output / "config.json").read_bytes() == source.read_bytes(),
            "Generated configuration differs from its fixed reference")
    require(metadata["trace_profile"]["records_rejected"] == 0 and len(templates) == 72,
            "Trace parser dropped a template")
    require(len(arrivals) == binding["matched_inputs"]["request_count"], "Request count differs")
    return binding



def scientific_binding(binding):
    return {k:v for k,v in binding["matched_inputs"].items() if k!="physical_config_sha256"}

def existing_reference(task, directory, binding, identity):
    prior = PARENT / "design/reference_inputs" / task["input_id"]
    require(binding == task["expected_input_binding"] and identity == task["expected_request_identity_sha256"],
            "Regenerated parent input identity differs: "+task["input_id"])
    require(csv_rows(directory / "arrivals.csv.gz")==csv_rows(prior/"arrivals.csv.gz"),
            "Regenerated parent arrivals differ")
    for n in ("resource_tables.json","static_memory.json"):
        require(read(directory/n)==read(prior/n),"Regenerated parent resource tables differ")

def build_design(destination, work, parent_plan):
    sys.path.insert(0, str(PARENT/"core"))
    from mpo_diag import experiment
    require(Path(experiment.__file__).resolve()==PARENT/"core/mpo_diag/experiment.py","Wrong generator")
    trace_rows=trace_identity_metadata()
    parent_by={scope.key(t):t for t in parent_plan["tasks"]}
    destination.mkdir()
    bindings={}
    audit=[]
    cases=sorted({c for _,c,_,_,_ in scope.GRID})
    for case in cases:
        template=parent_by[("core",case,101,"mpo_route_demand_4q",0.0)]
        directory=work/(case+"_control")
        binding=generate_one(work,directory,template,101)
        identity=digest(request_identities(directory,trace_rows))
        existing_reference(template,directory,binding,identity)
        audit.append({"control":template["input_id"],"status":"passed"})
    # For seeds 104–110, regenerate D1.00 and compare it with B60,
    # including the equivalent physical realization and request stream.
    from reference_catalog import load_catalog
    fig2plan=load_catalog()["cohorts"]["federation"]
    fig2by={scope.key(t):t for t in fig2plan["tasks"]}
    for seed in scope.NEW:
        template=parent_by[("core","D1.00",101,"mpo_route_demand_4q",0.0)]
        directory=work/("D1_equivalence_s"+str(seed))
        binding=generate_one(work,directory,template,seed)
        identity=digest(request_identities(directory,trace_rows))
        b60=fig2by[("core","B60",seed,"mpo_route_demand_4q",0.0)]
        previous=ROOT/"reference_results/inputs"/b60["input_id"]
        require(scientific_binding(binding)==scientific_binding(b60["expected_input_binding"])
                and identity==b60["expected_request_identity_sha256"],"D1/B60 equivalence failed")
        require(csv_rows(directory/"arrivals.csv.gz")==csv_rows(previous/"arrivals.csv.gz"),"D1/B60 arrivals differ")
        for name in ("resource_tables.json","static_memory.json"):
            require(read(directory/name)==read(previous/name),"D1/B60 resources differ")
        audit.append({"D1_reused_from":b60["input_id"],"seed":seed,"status":"passed",
                      "D1_binding":binding,"B60_binding":b60["expected_input_binding"],"identity":identity})
    tasks=[];inputs=[]
    for phase,case,seed,arm,delay in scope.GRID:
        key=(case,seed)
        if key not in bindings:
            template=parent_by[("core",case,101,"mpo_route_demand_4q",0.0)]
            input_id=f"{case}_s{seed}"
            output=destination/"reference_inputs"/input_id
            output.parent.mkdir(parents=True,exist_ok=True)
            binding=generate_one(work,output,template,seed)
            identity=digest(request_identities(output,trace_rows))
            prior=parent_by.get(("core",case,seed,"mpo_route_demand_4q",0.0))
            if prior:
                existing_reference(prior,output,binding,identity)
            # Independent matched-seed audit: use reference B60 for bandwidth;
            # its resource bindings must differ ONLY for the link/config fields.
            if case in scope.BANDWIDTH_CASES:
                other=fig2by[("core","B60",seed,"mpo_route_demand_4q",0.0)]
                a=scientific_binding(binding);b=scientific_binding(other["expected_input_binding"])
                exclude={"link_resource_hash","physical_resource_hash"}
                require(all(a[k]==b[k] for k in a if k not in exclude) and identity==other["expected_request_identity_sha256"],
                        "Bandwidth change altered more than link resources")
            # Low load: the same physical realization as A2, with its own
            # rate/thinning-dependent stream generated by the frozen code.
            if case=="A0.5":
                other=parent_by[("core","A2",seed,"mpo_route_demand_4q",0.0)]
                a=scientific_binding(binding);b=scientific_binding(other["expected_input_binding"])
                exclude={"arrival_stream_digest","rate_rpm","request_count"}
                require(all(a[k]==b[k] for k in a if k not in exclude),"Low load changed physical resources")
            ref={"schema":"orbital_moe_paper10_input_v1","case":case,"seed":seed,"input_id":input_id,
                 "rate_rpm":template["rate_rpm"],"expected_input_binding":binding,
                 "expected_request_identity_sha256":identity,
                 "config_template":"../simulator/design/"+template["config_file"],
                 "artifact_hashes":{n:sha(output/n) for n in INPUT_ARTIFACTS},
                 "parent_source_sha256":PARENT_SOURCE_SHA256,"parent_plan_sha256":PARENT_PLAN_SHA256,
                 "regenerated_existing_parent_input":prior is not None,
                 "production_simulation_executed":False}
            write(output/"REFERENCE.json",ref);inputs.append(ref);bindings[key]=ref
            print("Frozen",input_id,flush=True)
        ref=bindings[key]
        # Copy the treatment specification from the simulator plan.
        # Route-readiness templates use seeds 104–106; other templates use 101.
        reference_seed=104 if phase=="support" else 101
        template=parent_by[(phase,case,reference_seed,arm,delay)]
        keep=("arm","base_policy","cache_refresh_s","case","evidence_mode","experiment","max_requests",
              "phase","policy_label","purpose","quota_fraction","rate_rpm","setting_id","stage_overhead_s","value")
        task={k:deepcopy(template[k]) for k in keep}
        index=len(tasks);input_id=ref["input_id"]
        suffix=("_"+str(round(delay*1000))+"ms") if phase=="delay" else ""
        task.update(index=index,id=f"P10_{index:04d}_{input_id}_{arm}"+suffix,input_id=input_id,seed=seed,
                    config_file=f"reference_inputs/{input_id}/config.json",
                    expected_input_binding=deepcopy(ref["expected_input_binding"]),
                    expected_request_identity_sha256=ref["expected_request_identity_sha256"],
                    extension_campaign=CAMPAIGN,parent_source_sha256=PARENT_SOURCE_SHA256,
                    parent_plan_sha256=PARENT_PLAN_SHA256,production_run_required=True,
                    treatment_template_task_id=template["id"])
        tasks.append(task)
    require(len(tasks)==scope.COUNT and len(inputs)==scope.INPUT_COUNT,"Wrong grid")
    plan={"schema":"orbital_moe_paper10_extension_v1","release":"Orbital_MoE",
          "extension_campaign":CAMPAIGN,"scientific_simulator_version":"1.24.0",
          "parent_source_sha256":PARENT_SOURCE_SHA256,"parent_plan_sha256":PARENT_PLAN_SHA256,
          "trace_sha256":TRACE_SHA256,"full_stream_simulations":len(tasks),"input_count":len(inputs),
          "target_matched_cells":len(scope.target_grid()),"reference_federation_plan_sha256":fig2plan["recorded_plan_sha256"],
          "scientific_controls":{"full_arrival_streams":True,"same_input_for_all_arms_within_case_seed":True,
                                "D1.00_reuse":"B60 and D1.00 have identical nominal link rates; D1.00 uses seeds 101-103 and B60 supplies seeds 104-110",
                                "delay":"Protected MPO at 20 and 50 ms per stage in B90 and D+0.10"},
          "tasks":tasks}
    plan["plan_sha256"]=digest(plan)
    write(destination/"PLAN.json",plan)
    write(destination/"INPUTS.json",{"schema":"orbital_moe_paper10_inputs_v1","input_count":len(inputs),"inputs":inputs})
    fields=("index","id","input_id","case","seed","arm","base_policy","policy_label","phase","purpose","experiment",
            "value","rate_rpm","quota_fraction","stage_overhead_s","cache_refresh_s","max_requests","config_file")
    with (destination/"EXPERIMENT_GRID.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");writer.writeheader()
        writer.writerows({k:t[k] for k in fields} for t in tasks)
    write(destination/"INPUT_FILES_SHA256.json",{p.relative_to(destination).as_posix():sha(p)
                                                 for p in sorted(destination.rglob("*")) if p.is_file()})
    require("fedmoe.engine" not in sys.modules,"Input generation imported simulator engine")
    return {"status":"passed","input_count":len(inputs),"new_cells":len(tasks),"plan_sha256":plan["plan_sha256"],
            "original_controls_and_D1_equivalence":audit,"runtime":platform.python_version(),
            "production_cells_executed":0}
def without_artifact_hashes(value):
    if isinstance(value, dict):
        return {key: without_artifact_hashes(item) for key, item in value.items() if key != "artifact_hashes"}
    if isinstance(value, list):
        return [without_artifact_hashes(item) for item in value]
    return value


def verify_design(frozen, generated):
    expected = read(frozen / "INPUT_FILES_SHA256.json")
    actual_names = {path.relative_to(frozen).as_posix() for path in frozen.rglob("*") if path.is_file()}
    require(actual_names == set(expected) | {"INPUT_FILES_SHA256.json"}, "Frozen design file coverage differs")
    for relative, expected_hash in expected.items():
        path = frozen / relative
        require(not path.is_symlink() and frozen in path.resolve().parents, "Unsafe design path")
        require(sha(path) == expected_hash, "Frozen input file changed: " + relative)
    generated_names = {path.relative_to(generated).as_posix() for path in generated.rglob("*") if path.is_file()}
    require(actual_names == generated_names, "Regenerated input file coverage differs")
    for relative in sorted(actual_names):
        if relative == "INPUT_FILES_SHA256.json":
            continue
        a, b = frozen / relative, generated / relative
        if relative.endswith(".csv.gz"):
            require(csv_rows(a) == csv_rows(b), "Regenerated arrival rows differ: " + relative)
        elif relative.endswith(".json"):
            # gzip containers may differ across zlib versions. Frozen bytes remain
            # sealed above; regeneration compares scientific JSON/CSV contents.
            require(without_artifact_hashes(read(a)) == without_artifact_hashes(read(b)),
                    "Regenerated JSON differs: " + relative)
        else:
            require(a.read_bytes() == b.read_bytes(), "Regenerated design file differs: " + relative)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    parent=verify_parent()
    target=ROOT/"design"
    with tempfile.TemporaryDirectory(prefix="study_inputs_",dir=ROOT.parent.parent) as tmp:
        work=Path(tmp);generated=work/"design"
        audit=build_design(generated,work,parent)
        verify_parent()
        if args.write:
            require(not target.exists(),"Refusing to overwrite frozen design")
            shutil.move(str(generated),str(target))
            write(ROOT/"validation/INPUT_GENERATION_AUDIT.json",audit)
        else:
            verify_design(target,generated)
        print(json.dumps({k:v for k,v in audit.items() if k!="original_controls_and_D1_equivalence"},indent=2))
if __name__=="__main__":
    main()
