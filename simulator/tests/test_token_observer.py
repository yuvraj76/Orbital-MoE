"""Timing observer checks, including native full/compact observational parity.

Uses the bundled simulation core and an independent full-transaction timing
reference. All native parity tests run by default, with no external dependencies.
"""
from __future__ import annotations

import copy
import csv
from dataclasses import replace
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE / "core"))

from token_observer import install_token_observer, verify_token_outputs


def read_csv(path):
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def stub_template(decode=3, layers=32):
    stages = tuple(SimpleNamespace(phase="prefill" if i < layers else "decode",
                                   logical_group_index=i // layers, layer_id=i % layers,
                                   expert_ids=(1, 3), token_count=2 if i < layers else 1)
                   for i in range(layers * (decode + 1)))
    return SimpleNamespace(template_id=0, trace_id="test-v1", decode_tokens=decode,
                           prompt_tokens=2, stages=stages)


def stub(template=None):
    template = template or stub_template()
    writes = []
    evidence = SimpleNamespace(events_processed=0, stages_completed=0, closed=False,
                               write=lambda stream, row: writes.append((stream, copy.deepcopy(row))))
    sim = SimpleNamespace(cfg=SimpleNamespace(raw={"model": {"layers": 32}}),
                          now=0.0, requests={}, evidence=evidence, templates=[template],
                          arrivals=[0], horizon_seen=False, events=[], policy="test")
    return sim, writes


def arrive(sim):
    sim.requests[0] = SimpleNamespace(template=sim.templates[0], home_provider=2,
                                     arrival_s=1.0, deadline_s=150.0)


def transaction(index):
    return dict(request_id=0, stage_index=index, logical_group_index=index // 32,
                layer_id=index % 32, phase="prefill" if index < 32 else "decode",
                expert_a=1, expert_b=3, common_enqueue_s=index + 1,
                common_start_s=index + 1, common_finish_s=index + 1.25,
                branch_a_complete_s=index + 1.75, branch_b_complete_s=index + 2,
                join_s=index + 2)


def terminal(cut, status="failed"):
    return dict(request_id=0, template_id=0, trace_id="test-v1", home_provider=2,
                arrival_s=1.0, deadline_s=150.0, status=status,
                failure_reason="" if status == "completed" else "request_deadline",
                completion_s=129.0 if status == "completed" else 150.0,
                stages_completed=cut, stages_total=128)


class ObserverUnitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.observers = []

    def tearDown(self):
        for observer in self.observers:
            if not observer.closed:
                observer.abort_close()
        self.temp.cleanup()

    def create(self, name="timing", template=None):
        sim, writes = stub(template)
        obs = install_token_observer(sim, self.root / name)
        self.observers.append(obs)
        arrive(sim)
        return sim, obs, writes

    def push(self, sim, row):
        original = copy.deepcopy(row)
        sim.now = row["join_s"]
        sim.evidence.write("transactions", row)
        sim.evidence.stages_completed += 1
        self.assertEqual(row, original)

    def finish(self, sim, observer, cut, status):
        row = terminal(cut, status)
        sim.now = row["completion_s"]
        sim.evidence.write("requests", row)
        sim.requests.clear()
        sim.horizon_seen = True
        sim.evidence.closed = True
        return observer.finalize()

    def test_complete_and_failed_prefixes_preserve_coverage(self):
        for cut, status, observed, partial in ((0, "failed", 0, 0),
                                               (35, "failed", 0, 3),
                                               (69, "failed", 1, 5),
                                               (128, "completed", 3, 0)):
            sim, observer, writes = self.create(str(cut))
            for index in range(cut):
                self.push(sim, transaction(index))
            audit = self.finish(sim, observer, cut, status)
            self.assertEqual(verify_token_outputs(observer.output)["observed_decode_groups"], observed)
            groups = read_csv(observer.output / "decode_groups.csv.gz")
            request = read_csv(observer.output / "requests.csv.gz")[0]
            self.assertEqual(len(writes), cut + 1)
            self.assertEqual(len(groups), observed)
            self.assertEqual(int(request["layers_joined_in_incomplete_decode_group"]), partial)
            self.assertEqual(audit["unobserved_decode_groups"], 3 - observed)
            self.assertEqual(audit["observed_successive_intervals"], max(0, observed - 1))
            self.assertEqual(request["arrival_to_prefill_completion_s"], "32.0" if cut >= 32 else "")
            self.assertEqual(request["arrival_to_first_decode_group_join_s"], "64.0" if observed else "")
            self.assertEqual([g["interval_since_previous_decode_join_s"] for g in groups],
                             ([""] + ["32.0"] * (observed - 1)) if observed else [])
            self.assertEqual([g["request_status"] for g in groups], [status] * observed)
            with self.assertRaisesRegex(ValueError, "already finalized"):
                observer.finalize()

    def test_reject_mutated_transaction_and_missing_stage(self):
        mutations = ({"stage_index": 1}, {"logical_group_index": 1}, {"layer_id": 1},
                     {"phase": "decode"}, {"expert_a": 2}, {"join_s": float("nan")},
                     {"common_start_s": 0}, {"branch_b_complete_s": 9}, {"request_id": 7})
        for i, change in enumerate(mutations):
            sim, observer, _ = self.create(str(i))
            row = transaction(0) | change
            sim.now = 2
            with self.assertRaises(ValueError):
                sim.evidence.write("transactions", row)

    def test_reject_duplicate_stage_and_terminal(self):
        sim, observer, _ = self.create()
        self.push(sim, transaction(0))
        with self.assertRaisesRegex(ValueError, "reordered"):
            self.push(sim, transaction(0))
        sim.now = 150
        sim.evidence.write("requests", terminal(1))
        with self.assertRaisesRegex(ValueError, "duplicate terminal"):
            sim.evidence.write("requests", terminal(1))

    def test_reject_incomplete_output_and_false_success(self):
        sim, observer, _ = self.create()
        with self.assertRaisesRegex(ValueError, "Finalize after"):
            observer.finalize()
        with self.assertRaisesRegex(ValueError, "observed stages"):
            sim.evidence.write("requests", terminal(1))
        with self.assertRaisesRegex(ValueError, "Incomplete success"):
            sim.evidence.write("requests", terminal(0, "completed"))

    def test_reject_inconsistent_trace_and_late_install(self):
        template = stub_template()
        template.stages[63].token_count = 2
        sim, _ = stub(template)
        with self.assertRaisesRegex(ValueError, "phase/token"):
            install_token_observer(sim, self.root / "bad")
        sim, _ = stub()
        sim.now = 1
        with self.assertRaisesRegex(ValueError, "before simulation"):
            install_token_observer(sim, self.root / "late")

    def test_existing_writer_chains_and_row_identity_is_preserved(self):
        sim, _ = stub()
        calls = []
        sim.evidence.write = lambda stream, row: calls.append((stream, id(row)))
        observer = install_token_observer(sim, self.root / "chain")
        self.observers.append(observer)
        arrive(sim)
        row = transaction(0)
        self.push(sim, row)
        self.assertEqual(calls, [("transactions", id(row))])
        with self.assertRaisesRegex(ValueError, "already installed"):
            install_token_observer(sim, self.root / "second")

    def test_portable_validation_rejects_mutation_even_with_resealed_file_hash(self):
        sim, observer, _ = self.create()
        for index in range(128):
            self.push(sim, transaction(index))
        self.finish(sim, observer, 128, "completed")
        path = observer.output / "decode_groups.csv.gz"
        original = path.read_bytes()
        text = gzip.decompress(original).decode()
        changed = text.replace(",32.0\n", ",31.0\n", 1)
        self.assertNotEqual(text, changed)
        path.write_bytes(gzip.compress(changed.encode(), mtime=0))
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_token_outputs(observer.output)
        manifest = observer.output / "TOKEN_TIMING_AUDIT.json"
        audit = json.loads(manifest.read_text())
        audit["files"][path.name]["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, "successive decode interval"):
            verify_token_outputs(observer.output)

    def test_abort_closes_partial_files_without_authorizing_output(self):
        sim, observer, writes = self.create()
        for index in range(64):
            self.push(sim, transaction(index))
        original_request = copy.deepcopy(sim.requests)
        original_clock = sim.now
        original_writes = copy.deepcopy(writes)
        observer.abort_close()
        observer.abort_close()
        self.assertTrue(observer.closed)
        self.assertFalse((observer.output / "TOKEN_TIMING_AUDIT.json").exists())
        for name in ("requests.csv.gz", "decode_groups.csv.gz"):
            self.assertEqual(read_csv(observer.output / name), [])
        self.assertEqual(sim.requests, original_request)
        self.assertEqual(sim.now, original_clock)
        self.assertEqual(writes, original_writes)
        with self.assertRaisesRegex(ValueError, "already finalized"):
            observer.finalize()


class NativeParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(os.environ.get("MPO_BASE_SOURCE", RELEASE / "core")).resolve()
        sys.path[:0] = [str(cls.base), str(Path(__file__).resolve().parent / "reference")]
        import token_timings
        cls.reference = token_timings

    def fixture(self, policy, mode, root, observed, deadline=50.0, arrivals=(0.0, 0.0), local=False):
        from fedmoe.config import StudyConfig, load_config, validate_config
        from fedmoe.engine import Simulator
        from fedmoe.environment import build_environment, ArrivalRecord
        from fedmoe.trace import Stage, TraceTemplate
        raw = copy.deepcopy(load_config(self.base / "configs/four_node_two_provider.json").raw)
        raw["name"] = "timing-three-satellite-test"
        raw["profile"] = "small_full_layer_compatibility"
        raw["providers"]["count"] = 3
        raw["model"].update(layers=32, experts_per_layer=8)
        raw["compute"]["heterogeneity"]["enabled"] = False
        raw["compute"]["nominal_gflops"] = 80.0
        raw["topology"].update(provider_by_node=[0, 1, 2], propagation_s=0.003,
                                links=[dict(u=u, v=v, kind="cross_provider", bandwidth_mbps=100.0)
                                       for u, v in ((0, 1), (0, 2), (1, 2))])
        raw["battery"].update(background_power_w=0, solar_power_w=[0, 0])
        raw["experiment"].update(arrival_horizon_s=max(arrivals) + 1 if arrivals else 1,
                                  deadline_s=deadline)
        raw["revision"] = {"quota": {"foreign_compute_fraction": 1.0, "burst_window_s": 30,
                                      "local_backlog_limit_s": 0.5, "foreign_energy_guard_fraction": 0.05},
                             "information": {"cache_refresh_s": 0, "quote_ttl_s": 5,
                                              "control_round_trip_s": 0, "control_message_bytes": 128}}
        cfg = StudyConfig(raw)
        validate_config(cfg)
        env = build_environment(cfg, 101)
        env = replace(env, placement={f"L{layer}E{expert}": (0 if local else expert + 1,)
                                      for layer in range(32) for expert in (0, 1)})
        stages = tuple(Stage(phase, group, layer, (0, 1), (0.5, 0.5), count,
                             8192 * count, context)
                       for group, (phase, count, context) in enumerate(
                           (("prefill", 32, 0), ("decode", 1, 32), ("decode", 1, 33)))
                       for layer in range(32))
        template = TraceTemplate(0, "timing-three-node", "fixture", 32, 2, stages)
        offered = [ArrivalRecord(i, time, 0.0, 0, 0) for i, time in enumerate(arrivals)]
        sim = Simulator(cfg, env, [template], offered, policy, root / "native",
                        capture_evidence=True, evidence_mode=mode)
        observer = install_token_observer(sim, root / "timings") if observed else None
        sim.run()
        summary = sim.write_outputs(root / "native", {})
        audit = observer.finalize() if observer else None
        return sim, summary, audit

    def test_full_and_compact_match_native_rows_and_reference_extractor(self):
        policies = ("provider_local_fifo", "federated_local_first_fifo", "federated_cooperative_fifo",
                    "federated_random_feasible_fifo", "federated_quota_protected_fifo")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, policy in enumerate(policies):
                case = root / str(index)
                local = index == 0
                plain, a, _ = self.fixture(policy, "full", case / "plain", False, local=local)
                watched, b, audit = self.fixture(policy, "full", case / "watched", True, local=local)
                compact, c, compact_audit = self.fixture(policy, "compact", case / "compact", True, local=local)
                self.assertEqual(a["semantic_digest"], b["semantic_digest"])
                self.assertEqual(a["stream_digests"], b["stream_digests"])
                self.assertEqual(a["aggregate_stream_digests"], c["aggregate_stream_digests"])
                self.assertEqual(a["paper_summary_sha256"], c["paper_summary_sha256"])
                self.assertEqual(a["stream_row_counts"], c["stream_row_counts"])
                self.assertEqual(a["stream_digests"]["requests"], c["stream_digests"]["requests"])
                groups = []
                sums = self.reference.derive(
                    [watched.request_row(watched.requests[i]) for i in sorted(watched.requests)],
                    watched.transactions, {0: watched.templates[0]}, groups.append)
                actual_groups = read_csv(case / "watched/timings/decode_groups.csv.gz")
                actual_requests = read_csv(case / "watched/timings/requests.csv.gz")
                key = lambda row: (int(row["request_id"]), int(row.get("decode_group_index", 0)))
                for ref, obs in zip(sorted(groups, key=key), sorted(actual_groups, key=key)):
                    self.assertAlmostEqual(ref["layer31_join_s"], float(obs["final_layer_join_s"]), places=12)
                    self.assertEqual(ref["request_status"], obs["request_status"])
                    self.assertEqual(ref["interval_since_previous_decode_join_s"] is None,
                                     obs["interval_since_previous_decode_join_s"] == "")
                    if ref["interval_since_previous_decode_join_s"] is not None:
                        self.assertEqual(ref["interval_since_previous_decode_join_s"],
                                         float(obs["interval_since_previous_decode_join_s"]))
                self.assertEqual(len(groups), len(actual_groups))
                self.assertEqual(len(sums), len(actual_requests))
                for ref, obs in zip(sorted(sums, key=key), sorted(actual_requests, key=key)):
                    for field in ("observed_stage_joins", "planned_decode_groups", "observed_decode_groups",
                                  "unobserved_decode_groups", "layers_joined_in_incomplete_decode_group"):
                        self.assertEqual(ref[field], int(obs[field]))
                    self.assertEqual(ref["coverage"], obs["coverage"])
                self.assertEqual(audit["files"], compact_audit["files"])
                self.assertEqual(verify_token_outputs(case / "watched/timings"),
                                 verify_token_outputs(case / "compact/timings"))
                self.assertEqual(watched.events, plain.events)
                self.assertEqual(watched.now, plain.now)

    def test_failure_and_empty_stream(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, arrivals, deadline in (("failed", (0.0,), 0.001), ("empty", (), 5)):
                sim, summary, audit = self.fixture("federated_cooperative_fifo", "compact", root / name,
                                                    True, arrivals=arrivals, deadline=deadline)
                self.assertEqual(audit["offered_requests"], len(arrivals))
                self.assertEqual(audit["observed_decode_groups"], 0)
                self.assertEqual(audit["requests_with_observed_first_decode_group"], 0)
                self.assertEqual(summary["completed_requests"], 0)


if __name__ == "__main__":
    unittest.main()
