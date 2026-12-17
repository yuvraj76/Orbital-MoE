"""Extract simulated decode-group joins from a validated native full-evidence condition."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math

def require(condition, message):
    if not condition:
        raise ValueError(message)

REQ_FIELDS = ("request_id","template_id","trace_id","home_provider","arrival_s","deadline_s","status",
              "failure_reason","completion_s","stages_completed","stages_total")
TX_FIELDS = ("request_id","stage_index","logical_group_index","layer_id","phase","expert_a","expert_b",
             "common_enqueue_s","common_start_s","common_finish_s","branch_a_complete_s","branch_b_complete_s","join_s")
GROUP_COLUMNS = ("request_id","trace_id","home_provider","request_status","decode_group_index","logical_group_index",
                 "layer31_join_s","elapsed_from_arrival_s","interval_since_previous_decode_join_s")
REQUEST_COLUMNS = ("request_id","trace_id","home_provider","request_status","failure_reason",
                   "observed_stage_joins","planned_decode_groups","observed_decode_groups","unobserved_decode_groups",
                   "layers_joined_in_incomplete_decode_group","arrival_to_first_decode_group_join_s","coverage")
EPS = 1e-8


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def stream(policy_dir, name, fields, summary):
    files = [p for ext in (".csv.gz", ".csv") if (p := policy_dir / (name + ext)).is_file()]
    require(len(files) == 1, f"Expected exactly one durable {name}.csv[.gz] in the full policy output")
    opener = gzip.open if files[0].suffix == ".gz" else open
    digest = hashlib.sha256()
    n = 0
    with opener(files[0], "rt", encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames is not None and set(fields) <= set(reader.fieldnames) and
                len(set(reader.fieldnames)) == len(reader.fieldnames), f"Missing or duplicated {name} columns")
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed {name} row")
            digest.update(json.dumps(row, sort_keys=True, separators=(",",":"), allow_nan=False).encode())
            digest.update(b"\n")
            n += 1
            yield row
    require(n == summary["stream_row_counts"][name] and digest.hexdigest() == summary["stream_digests"][name],
            f"{name} rows differ from the validated full output")


def finite(x):
    value = float(x)
    require(math.isfinite(value), "Nonfinite scientific timestamp")
    return value


def derive(requests, transactions, templates, emit):
    states = {}
    for row in requests:
        rid, tid = int(row["request_id"]), int(row["template_id"])
        require(rid >= 0 and rid not in states and tid in templates, "Unknown template or duplicate request")
        template = templates[tid]
        count = int(row["stages_completed"])
        require(row["trace_id"] == template.trace_id and int(row["stages_total"]) == len(template.stages)
                and 0 <= count <= len(template.stages), "Request differs from its trace template")
        require(row["status"] in ("completed","failed") and (row["status"] != "completed" or count == len(template.stages)),
                "Nonterminal request or incomplete success")
        arrival, terminal, deadline = (finite(row[f]) for f in ("arrival_s","completion_s","deadline_s"))
        require(arrival <= terminal + EPS and terminal <= deadline + EPS, "Invalid request terminal timing")
        states[rid] = {"row":row,"template":template,"limit":count,"seen":0,"arrival":arrival,"terminal":terminal,
                       "last_join":arrival,"count":0,"first":None,"last_decode":None,"partial":0}
    for row in transactions:
        rid = int(row["request_id"])
        require(rid in states, "Unknown transaction request")
        st = states[rid]
        idx = st["seen"]
        require(int(row["stage_index"]) == idx and idx < st["limit"], f"Missing, duplicate or reordered stage in request {rid}")
        stage = st["template"].stages[idx]
        group, layer = int(row["logical_group_index"]), int(row["layer_id"])
        require((group, layer) == divmod(idx,32) and (group,layer,row["phase"]) ==
                (stage.logical_group_index,stage.layer_id,stage.phase) and
                (int(row["expert_a"]),int(row["expert_b"])) == stage.expert_ids,
                f"Transaction layer, group, phase or expert disagrees with trace for request {rid}")
        enqueue,start,finish,a,b,join = (finite(row[field]) for field in TX_FIELDS[7:])
        require(st["last_join"] <= enqueue+EPS and enqueue <= start+EPS and start <= finish+EPS and
                finish <= min(a,b)+EPS and abs(max(a,b)-join) <= EPS and join <= st["terminal"]+EPS,
                f"Invalid common work, branch or join timing in request {rid}")
        st["seen"] += 1
        st["last_join"] = join
        if stage.phase == "decode":
            require(stage.token_count == 1, "Decode group represents more than one token")
            st["partial"] = (layer + 1) % 32
            if layer == 31:
                elapsed = join - st["arrival"]
                prior = st["last_decode"]
                emit({"request_id":rid,"trace_id":st["template"].trace_id, "home_provider":st["row"]["home_provider"],
                      "request_status":st["row"]["status"],"decode_group_index":st["count"],"logical_group_index":group,
                      "layer31_join_s":join,"elapsed_from_arrival_s":elapsed,
                      "interval_since_previous_decode_join_s":None if prior is None else join-prior})
                if prior is None:
                    st["first"] = elapsed
                st["count"] += 1
                st["last_decode"] = join
    summaries = []
    for rid, st in sorted(states.items()):
        require(st["seen"] == st["limit"], f"Missing terminal transaction rows for request {rid}")
        row = st["row"]
        if row["status"] == "completed":
            require(abs(st["last_join"]-st["terminal"]) <= EPS, "Final stage and request completion disagree")
        total, observed = st["template"].decode_tokens, st["count"]
        require(observed <= total, "Observed more decode groups than the template declares")
        if not total:
            coverage = "no_decode_groups_in_trace"
        elif observed == total:
            coverage = "all_decode_groups_observed"
        elif observed:
            coverage = "observed_prefix_only"
        else:
            coverage = "no_complete_decode_group_observed"
        summaries.append({"request_id":rid,"trace_id":row["trace_id"],"home_provider":row["home_provider"],
                          "request_status":row["status"],"failure_reason":row["failure_reason"],
                          "observed_stage_joins":st["seen"],"planned_decode_groups":total,"observed_decode_groups":observed,
                          "unobserved_decode_groups":total-observed,"layers_joined_in_incomplete_decode_group":st["partial"],
                          "arrival_to_first_decode_group_join_s":st["first"],"coverage":coverage})
    return summaries
