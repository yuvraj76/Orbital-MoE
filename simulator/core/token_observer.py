"""Read-only, streaming timing evidence from actual completed Top-2 joins.

Install after constructing the simulator and before running it. The observer
chains the native evidence writer, reads rows without modifying them, and never
schedules an event or changes a request, queue, ledger, decision, or random state.
Call ``finalize`` after ``sim.run`` and ``sim.write_outputs``. Timing is simulated
model-stage timing. Output delivery, tokenizer, sampling and user-visible TTFT
are not modeled by this simulator.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from types import MethodType

EPS = 1e-8
GROUP_COLUMNS = (
    "request_id", "template_id", "trace_id", "home_provider", "request_status",
    "decode_group_index", "logical_group_index", "final_layer_id",
    "final_layer_join_s", "elapsed_from_arrival_s",
    "interval_since_previous_decode_join_s",
)
REQUEST_COLUMNS = (
    "request_id", "template_id", "trace_id", "home_provider", "request_status",
    "failure_reason", "arrival_s", "deadline_s", "terminal_s",
    "observed_stage_joins", "planned_prefill_groups", "observed_prefill_groups",
    "represented_prefill_tokens", "planned_decode_groups", "observed_decode_groups",
    "unobserved_decode_groups", "layers_joined_in_incomplete_decode_group",
    "arrival_to_prefill_completion_s", "arrival_to_first_decode_group_join_s",
    "observed_successive_intervals", "coverage",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value):
    result = float(value)
    require(math.isfinite(result), "Nonfinite timing value")
    return result


def integer(value):
    require(not isinstance(value, bool), "Boolean is not an integer ID/count")
    result = int(value)
    require(str(result) == str(value), "Nonintegral ID/count")
    return result


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf8") + b"\n"


class _Csv:
    def __init__(self, path, columns):
        self.path = path
        self.raw = path.open("xb")
        self.gz = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, mtime=0)
        self.text = io.TextIOWrapper(self.gz, encoding="utf8", newline="")
        self.writer = csv.DictWriter(self.text, fieldnames=columns, lineterminator="\n")
        self.writer.writeheader()
        self.count = 0
        self.digest = hashlib.sha256()

    def write(self, row):
        self.writer.writerow(row)
        self.digest.update(canonical(row))
        self.count += 1

    def close(self):
        self.abort_close()
        return {"rows": self.count, "semantic_sha256": self.digest.hexdigest(),
                "file_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}

    def abort_close(self):
        try:
            self.text.close()
        finally:
            self.raw.close()


class TokenObserver:
    """Retains only timing records for requests awaiting native finalization."""

    def __init__(self, sim, output_dir):
        require(not getattr(sim, "_token_timing_observer", None),
                "Token observer already installed")
        require(sim.now == 0 and not sim.requests and sim.evidence.events_processed == 0,
                "Install the token observer before simulation begins")
        self.sim = sim
        self.output = Path(output_dir)
        require(not self.output.exists(), "Use a fresh token-timing output directory")
        self.layers = integer(sim.cfg.raw["model"]["layers"])
        require(self.layers > 0, "Invalid layer count")
        self.templates = {}
        for template in sim.templates:
            tid = integer(template.template_id)
            require(tid not in self.templates, "Duplicate timing template ID")
            require(len(template.stages) % self.layers == 0, "Incomplete template layer group")
            prefill = decode = prefill_tokens = 0
            for index, stage in enumerate(template.stages):
                group, layer = divmod(index, self.layers)
                require((stage.logical_group_index, stage.layer_id) == (group, layer),
                        "Template layers/groups are not contiguous")
                require(stage.phase in ("prefill", "decode"), "Unknown template phase")
                first = template.stages[group * self.layers]
                require((stage.phase, stage.token_count) == (first.phase, first.token_count),
                        "Inconsistent phase/token count within logical group")
                require(stage.token_count >= 1, "Empty token group")
                if stage.phase == "decode":
                    require(stage.token_count == 1, "Decode groups must represent one token")
                    if layer == 0:
                        decode += 1
                else:
                    require(decode == 0, "Prefill after decode is unsupported")
                    if layer == 0:
                        prefill += 1
                        prefill_tokens += stage.token_count
            require(decode == template.decode_tokens, "Declared decode count differs from groups")
            require(prefill_tokens <= template.prompt_tokens,
                    "Represented prefill tokens exceed prompt size")
            self.templates[tid] = {"template": template, "prefill": prefill,
                                   "prefill_tokens": prefill_tokens, "decode": decode}
        self.output.mkdir(parents=True)
        self.groups = _Csv(self.output / "decode_groups.csv.gz", GROUP_COLUMNS)
        self.requests = _Csv(self.output / "requests.csv.gz", REQUEST_COLUMNS)
        self.active = {}
        self.seen_terminal = set()
        self.closed = False
        self.total_joins = 0
        self.planned_decode = 0
        self.first_decode_requests = 0
        self.prefill_complete_requests = 0
        self.intervals = 0
        self.completed = 0
        self.peak_live_requests = 0
        self.peak_buffered_decode_groups = 0
        self.buffered_decode_groups = 0
        original = sim.evidence.write

        def write(_evidence, stream, row):
            # The native writer and all existing observation hooks see the exact
            # original row. Our validation observes it only after they return.
            result = original(stream, row)
            if stream in ("transactions", "requests"):
                require(not self.closed, "Timing rows written after finalization")
                self.observe(stream, row)
            return result

        sim.evidence.write = MethodType(write, sim.evidence)
        sim._token_timing_observer = self

    def _state(self, rid):
        require(rid not in self.seen_terminal, "Row after terminal request or duplicate terminal")
        if rid not in self.active:
            require(rid in self.sim.requests, "Timing row has no live request")
            request = self.sim.requests[rid]
            tid = request.template.template_id
            require(tid in self.templates and
                    request.template == self.templates[tid]["template"], "Unknown timing template")
            self.active[rid] = {
                "tid": tid, "home": request.home_provider, "arrival": request.arrival_s,
                "deadline": request.deadline_s, "seen": 0, "last_join": request.arrival_s,
                "prefill": 0, "prefill_end": None, "first_decode": None,
                "last_decode": None, "partial": 0, "groups": [],
            }
            self.peak_live_requests = max(self.peak_live_requests, len(self.active))
        return self.active[rid]

    def observe(self, stream, row):
        rid = integer(row["request_id"])
        require(rid >= 0, "Negative request ID")
        state = self._state(rid)
        spec = self.templates[state["tid"]]
        template = spec["template"]
        if stream == "transactions":
            index = integer(row["stage_index"])
            require(index == state["seen"] and index < len(template.stages),
                    "Missing, duplicate or reordered transaction stage")
            stage = template.stages[index]
            require((integer(row["logical_group_index"]), integer(row["layer_id"]),
                     row["phase"], integer(row["expert_a"]), integer(row["expert_b"])) ==
                    (stage.logical_group_index, stage.layer_id, stage.phase,
                     stage.expert_ids[0], stage.expert_ids[1]),
                    "Transaction differs from trace group/layer/phase/experts")
            enqueue, start, finish, left, right, join = (
                finite(row[name]) for name in (
                    "common_enqueue_s", "common_start_s", "common_finish_s",
                    "branch_a_complete_s", "branch_b_complete_s", "join_s"))
            require(state["last_join"] <= enqueue + EPS and enqueue <= start + EPS and
                    start <= finish + EPS and finish <= min(left, right) + EPS and
                    abs(max(left, right) - join) <= EPS and join <= state["deadline"] + EPS and
                    abs(join - self.sim.now) <= EPS, "Invalid transaction timing")
            state["seen"] += 1
            state["last_join"] = join
            self.total_joins += 1
            if stage.phase == "prefill" and stage.layer_id == self.layers - 1:
                state["prefill"] += 1
                if state["prefill"] == spec["prefill"]:
                    state["prefill_end"] = join - state["arrival"]
            if stage.phase == "decode":
                state["partial"] = (stage.layer_id + 1) % self.layers
                if stage.layer_id == self.layers - 1:
                    previous = state["last_decode"]
                    elapsed = join - state["arrival"]
                    state["groups"].append({
                        "request_id": rid, "template_id": state["tid"],
                        "trace_id": template.trace_id, "home_provider": state["home"],
                        "decode_group_index": len(state["groups"]),
                        "logical_group_index": stage.logical_group_index,
                        "final_layer_id": self.layers - 1, "final_layer_join_s": join,
                        "elapsed_from_arrival_s": elapsed,
                        "interval_since_previous_decode_join_s": (
                            None if previous is None else join - previous),
                    })
                    if previous is None:
                        state["first_decode"] = elapsed
                    state["last_decode"] = join
                    self.buffered_decode_groups += 1
                    self.peak_buffered_decode_groups = max(
                        self.peak_buffered_decode_groups, self.buffered_decode_groups)
            return
        require(stream == "requests", "Unexpected timing stream")
        require(integer(row["template_id"]) == state["tid"] and
                row["trace_id"] == template.trace_id and integer(row["home_provider"]) == state["home"] and
                integer(row["stages_total"]) == len(template.stages) and
                integer(row["stages_completed"]) == state["seen"],
                "Terminal request differs from observed stages/template")
        arrival, deadline, terminal = (finite(row[name]) for name in
                                       ("arrival_s", "deadline_s", "completion_s"))
        require(arrival == state["arrival"] and deadline == state["deadline"] and
                arrival <= terminal + EPS and state["last_join"] <= terminal + EPS and
                terminal <= deadline + EPS, "Invalid terminal request timing")
        status = row["status"]
        require(status in ("completed", "failed"), "Nonterminal timing request")
        if status == "completed":
            require(state["seen"] == len(template.stages) and
                    abs(state["last_join"] - terminal) <= EPS and not row["failure_reason"],
                    "Incomplete success or incorrect completion time")
        observed = len(state["groups"])
        require(observed <= spec["decode"], "Excess observed decode groups")
        if spec["decode"] == 0:
            coverage = "no_decode_groups_in_trace"
        elif observed == spec["decode"]:
            coverage = "all_decode_groups_observed"
        elif observed:
            coverage = "observed_prefix_only"
        else:
            coverage = "no_complete_decode_group_observed"
        for group in state["groups"]:
            self.groups.write({**group, "request_status": status})
        count_intervals = max(0, observed - 1)
        self.requests.write({
            "request_id": rid, "template_id": state["tid"], "trace_id": template.trace_id,
            "home_provider": state["home"], "request_status": status,
            "failure_reason": row["failure_reason"], "arrival_s": arrival,
            "deadline_s": deadline, "terminal_s": terminal,
            "observed_stage_joins": state["seen"], "planned_prefill_groups": spec["prefill"],
            "observed_prefill_groups": state["prefill"],
            "represented_prefill_tokens": spec["prefill_tokens"],
            "planned_decode_groups": spec["decode"], "observed_decode_groups": observed,
            "unobserved_decode_groups": spec["decode"] - observed,
            "layers_joined_in_incomplete_decode_group": state["partial"],
            "arrival_to_prefill_completion_s": state["prefill_end"],
            "arrival_to_first_decode_group_join_s": state["first_decode"],
            "observed_successive_intervals": count_intervals, "coverage": coverage,
        })
        self.planned_decode += spec["decode"]
        self.first_decode_requests += int(observed > 0)
        self.prefill_complete_requests += int(state["prefill_end"] is not None)
        self.intervals += count_intervals
        self.completed += int(status == "completed")
        self.buffered_decode_groups -= observed
        del self.active[rid]
        self.seen_terminal.add(rid)

    def finalize(self):
        require(not self.closed, "Timing observer already finalized")
        require(self.sim.horizon_seen and not self.sim.events and self.sim.evidence.closed,
                "Finalize after simulation and native output finalization")
        require(not self.active and not self.buffered_decode_groups,
                "Unfinalized timing requests")
        require(self.seen_terminal == set(range(len(self.sim.arrivals))),
                "Missing or excess terminal request IDs")
        require(self.total_joins == self.sim.evidence.stages_completed,
                "Timing join count disagrees with native evidence")
        files = {"decode_groups.csv.gz": self.groups.close(),
                 "requests.csv.gz": self.requests.close()}
        self.closed = True
        audit = {
            "schema": "mpo_actual_join_timing_v1", "status": "passed",
            "policy": self.sim.policy, "layers_per_group": self.layers,
            "offered_requests": len(self.sim.arrivals), "completed_requests": self.completed,
            "observed_stage_joins": self.total_joins, "planned_decode_groups": self.planned_decode,
            "observed_decode_groups": self.groups.count,
            "unobserved_decode_groups": self.planned_decode - self.groups.count,
            "requests_with_observed_first_decode_group": self.first_decode_requests,
            "requests_with_observed_prefill_completion": self.prefill_complete_requests,
            "observed_successive_intervals": self.intervals,
            "units": "simulated seconds",
            "scope": "Model-stage final-layer Top-2 joins. Output delivery, sampling, and user-visible TTFT are unmodeled.",
            "prefill_scope": "Completion of all represented prefill groups, which may approximate the full prompt.",
            "first_decode_scope": "Arrival to completion of the first represented single-token decode group, including represented prefill.",
            "interval_scope": "Difference between successive observed decode-group final-layer joins in the same request.",
            "censoring": "Retain failed requests and observed decode prefixes; absent boundaries remain empty, never zero.",
            "observed_memory_scope": "Decode rows buffered only for live requests; terminal request ID set scales with offered requests.",
            "peak_live_requests": self.peak_live_requests,
            "peak_buffered_decode_groups": self.peak_buffered_decode_groups,
            "files": files,
        }
        (self.output / "TOKEN_TIMING_AUDIT.json").write_text(
            json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
        return audit

    def abort_close(self):
        """Close partial files after a failed simulation without a passed audit.

        Closing is idempotent. Partial timing files remain diagnostic artifacts,
        and finalize cannot subsequently authorize them as complete evidence.
        No simulator state or existing audit file is modified.
        """
        if self.closed:
            return
        self.closed = True
        try:
            self.groups.abort_close()
        finally:
            self.requests.abort_close()


def install_token_observer(sim, output_dir):
    return TokenObserver(sim, output_dir)


def verify_token_outputs(output_dir):
    """Verify portable timing files and their internal coverage without the engine.

    The parent run receipt must bind TOKEN_TIMING_AUDIT.json and these files to
    the simulation source, input and native validation. This check establishes
    timing-table integrity and consistency, not that provenance by itself.
    """
    output = Path(output_dir)
    audit = json.loads((output / "TOKEN_TIMING_AUDIT.json").read_text(encoding="utf8"))
    require(audit["schema"] == "mpo_actual_join_timing_v1" and audit["status"] == "passed",
            "Invalid timing audit schema/status")
    layers = integer(audit["layers_per_group"])
    require(layers > 0, "Invalid timing layer count")
    for name in ("requests.csv.gz", "decode_groups.csv.gz"):
        require(hashlib.sha256((output / name).read_bytes()).hexdigest() ==
                audit["files"][name]["file_sha256"], "Timing file checksum differs")
    seen = set()
    total_joins = planned = count_groups = count_intervals = complete = first = prefill_done = 0
    with gzip.open(output / "requests.csv.gz", "rt", newline="") as requests_file, \
            gzip.open(output / "decode_groups.csv.gz", "rt", newline="") as groups_file:
        requests = csv.DictReader(requests_file)
        groups = csv.DictReader(groups_file)
        require(tuple(requests.fieldnames or ()) == REQUEST_COLUMNS and
                tuple(groups.fieldnames or ()) == GROUP_COLUMNS, "Invalid timing CSV schema")
        for row in requests:
            require(None not in row and None not in row.values(), "Malformed timing request row")
            rid = integer(row["request_id"])
            require(rid >= 0 and rid not in seen, "Duplicate timing request ID")
            seen.add(rid)
            status = row["request_status"]
            require(status in ("completed", "failed"), "Invalid timing terminal status")
            arrival, deadline, terminal = (finite(row[k]) for k in ("arrival_s", "deadline_s", "terminal_s"))
            require(arrival <= terminal + EPS and terminal <= deadline + EPS,
                    "Invalid timing request interval")
            n_prefill, n_decode, observed, joins = (integer(row[k]) for k in (
                "planned_prefill_groups", "planned_decode_groups", "observed_decode_groups", "observed_stage_joins"))
            require(min(n_prefill, n_decode, observed, joins) >= 0 and
                    joins <= (n_prefill + n_decode) * layers and
                    observed == max(0, joins // layers - n_prefill) and
                    integer(row["observed_prefill_groups"]) == min(n_prefill, joins // layers) and
                    integer(row["unobserved_decode_groups"]) == n_decode - observed and
                    integer(row["layers_joined_in_incomplete_decode_group"]) ==
                    (joins % layers if joins >= n_prefill * layers else 0),
                    "Timing coverage differs from stage count")
            require(integer(row["observed_successive_intervals"]) == max(0, observed - 1),
                    "Incorrect timing interval count")
            if status == "completed":
                require(joins == (n_prefill + n_decode) * layers and not row["failure_reason"],
                        "Timing success has incomplete stage coverage")
            prefill_end = row["arrival_to_prefill_completion_s"]
            require(bool(prefill_end) == bool(n_prefill > 0 and joins >= n_prefill * layers),
                    "Missing or spurious represented-prefill boundary")
            if prefill_end:
                require(-EPS <= finite(prefill_end) <= terminal - arrival + EPS,
                        "Invalid represented-prefill boundary")
            first_decode = row["arrival_to_first_decode_group_join_s"]
            require(bool(first_decode) == bool(observed), "Missing or spurious first-decode boundary")
            expected_coverage = ("no_decode_groups_in_trace" if n_decode == 0 else
                                 "all_decode_groups_observed" if observed == n_decode else
                                 "observed_prefix_only" if observed else
                                 "no_complete_decode_group_observed")
            require(row["coverage"] == expected_coverage, "Incorrect timing coverage label")
            last_join = None
            for index in range(observed):
                group = next(groups, None)
                require(group is not None and None not in group and None not in group.values(),
                        "Missing or malformed decode timing row")
                require(all(group[k] == row[k] for k in
                            ("request_id", "template_id", "trace_id", "home_provider", "request_status")) and
                        integer(group["decode_group_index"]) == index and
                        integer(group["logical_group_index"]) == n_prefill + index and
                        integer(group["final_layer_id"]) == layers - 1,
                        "Decode timing identity or group sequence differs")
                join, elapsed = finite(group["final_layer_join_s"]), finite(group["elapsed_from_arrival_s"])
                require(abs(join - arrival - elapsed) <= EPS and arrival <= join + EPS and
                        join <= terminal + EPS, "Invalid decode boundary time")
                interval = group["interval_since_previous_decode_join_s"]
                if last_join is None:
                    require(interval == "" and abs(elapsed - finite(first_decode)) <= EPS,
                            "Incorrect first-decode boundary or first interval")
                    if prefill_end:
                        require(finite(prefill_end) <= elapsed + EPS, "Decode precedes prefill completion")
                else:
                    require(join >= last_join - EPS and interval != "" and
                            abs(finite(interval) - (join - last_join)) <= EPS,
                            "Incorrect successive decode interval")
                last_join = join
            if status == "completed" and observed:
                require(abs(last_join - terminal) <= EPS, "Final decode boundary differs from completion")
            total_joins += joins
            planned += n_decode
            count_groups += observed
            count_intervals += max(0, observed - 1)
            complete += status == "completed"
            first += observed > 0
            prefill_done += bool(prefill_end)
        require(next(groups, None) is None, "Excess decode timing rows")
    expected = {"offered_requests": len(seen), "completed_requests": complete,
                "observed_stage_joins": total_joins, "planned_decode_groups": planned,
                "observed_decode_groups": count_groups, "unobserved_decode_groups": planned - count_groups,
                "observed_successive_intervals": count_intervals,
                "requests_with_observed_first_decode_group": first,
                "requests_with_observed_prefill_completion": prefill_done}
    require(seen == set(range(len(seen))) and all(audit[k] == v for k, v in expected.items()),
            "Timing audit totals differ from portable tables")
    require(audit["files"]["requests.csv.gz"]["rows"] == len(seen) and
            audit["files"]["decode_groups.csv.gz"]["rows"] == count_groups,
            "Timing file row counts differ")
    return expected
