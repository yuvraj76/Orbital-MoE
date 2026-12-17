"""Release integrity, immutable plans and complete-cell verification."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE / "core"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))
IDENTITY = ("request_id", "arrival_s", "deadline_s", "source_node", "home_provider",
            "template_id", "trace_id", "stages_total", "kv_bytes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=invalid)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        name = Path(f.name)
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(name, path)


def rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                "Missing or duplicate CSV columns: " + str(path))
        result = list(reader)
    require(all(None not in row and None not in row.values() for row in result),
            "Malformed CSV: " + str(path))
    return result


def files_hash(root, exclude=()):
    root = Path(root).resolve()
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            require(not p.is_symlink(), "Symlink in scientific output: " + str(p))
            rel = p.relative_to(root).as_posix()
            if rel not in exclude:
                result[rel] = sha(p)
    return result


def verify_release(root=HERE):
    root = Path(root).resolve()
    manifest = read(root / "RELEASE_MANIFEST.json")
    require(manifest["schema"] == "mpo_final_release_v1" and manifest["release"] == "1.24.0",
            "Unexpected release schema")
    files = manifest["files"]
    require(digest(files) == manifest["files_sha256"], "Release manifest digest differs")
    for rel, expected in files.items():
        p = root / rel
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and
                root in p.resolve().parents and not p.is_symlink(), "Unsafe release path")
        require(p.is_file() and p.stat().st_size == expected["bytes"] and
                sha(p) == expected["sha256"], "Changed release file: " + rel)
    # Code copied into an import directory must also be part of the release.
    for p in root.rglob("*.py"):
        if ".git" not in p.relative_to(root).parts:
            require(p.relative_to(root).as_posix() in files, "Unmanifested Python source: " + str(p))
    return manifest["files_sha256"]


def read_plan(path=HERE / "design/PLAN.json"):
    plan = read(path)
    require(digest({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"],
            "Plan digest differs")
    tasks = plan["tasks"]
    require(len(tasks) == 825 and [t["index"] for t in tasks] == list(range(825)),
            "Wrong final experiment grid")
    require(len({t["id"] for t in tasks}) == len(tasks), "Duplicate task ID")
    require(sum(t["phase"] == "core" for t in tasks) == 714 and
            sum(t["phase"] == "support" for t in tasks) == 99 and
            sum(t["phase"] == "delay" for t in tasks) == 12, "Experiment phase counts differ")
    require(all(t["max_requests"] is None and t["full_stream_required"] for t in tasks),
            "Every experiment task must use the complete arrival stream")
    return plan


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this operation: " + str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def identity_digest(records):
    identities = [{k: r[k] for k in IDENTITY} for r in records]
    identities.sort(key=lambda r: int(r["request_id"]))
    require(len({r["request_id"] for r in identities}) == len(identities), "Duplicate request ID")
    return digest(identities)


def verify_cell(cell, task, release_sha, plan_sha):
    """Verify full production output against its source, plan, and input identities."""
    from token_observer import verify_token_outputs
    cell = Path(cell)
    receipt = read(cell / "RUN_PASSED.json")
    require(read(cell / "TASK.json") == task, "Task specification differs: " + task["id"])
    require(receipt["status"] == "passed" and receipt["task_id"] == task["id"] and
            receipt["arm"] == task["arm"] and receipt["base_policy"] == task["base_policy"] and
            receipt["release_sha256"] == release_sha and receipt["plan_sha256"] == plan_sha and
            receipt["complete_arrival_stream"] is True and receipt["evidence_mode"] == "compact" and
            receipt["input_binding"] == task["expected_input_binding"],
            "Invalid production receipt: " + task["id"])
    require(files_hash(cell, ("RUN_PASSED.json",)) == receipt["artifact_hashes"],
            "Cell artifact closure differs: " + task["id"])
    require(read(cell / "VALIDATION.json")["status"] == "passed" and
            read(cell / "DEADLINE_AUDIT.json")["status"] == "PASS" and
            read(cell / "FINAL_CLOCK_AUDIT.json")["status"] == "passed" and
            read(cell / "POLICY_AUDIT.json")["status"] == "passed",
            "Cell validation failed: " + task["id"])
    pol = cell / "condition" / task["base_policy"]
    records = rows(pol / "requests.csv.gz")
    require(len(records) == task["expected_input_binding"]["matched_inputs"]["request_count"] and
            identity_digest(records) == task["expected_request_identity_sha256"],
            "Request identities differ: " + task["id"])
    for r in records:
        values = [float(r[k]) for k in ("arrival_s", "deadline_s", "completion_s", "latency_s")]
        require(all(math.isfinite(x) for x in values) and r["status"] in ("completed", "failed"),
                "Nonfinite or nonterminal request")
        require(values[0] <= values[2] + 1e-8 and values[2] <= values[1] + 1e-8 and
                abs(values[2] - values[0] - values[3]) <= 1e-8, "Invalid request interval")
        if r["status"] == "completed":
            require(r["stages_completed"] == r["stages_total"] and not r["failure_reason"],
                    "False successful request")
    timing = verify_token_outputs(cell / "token_timing")
    require(timing["offered_requests"] == len(records) and
            timing["completed_requests"] == sum(r["status"] == "completed" for r in records),
            "Timing/native denominators differ")
    # Use the report's independent cross-table reconciliations before allowing
    # a retry worker to reuse an existing result.
    from report import read_cell
    read_cell(cell, task)
    return receipt


def scan(run, plan, release_sha):
    verified, unverified, errors = [], [], {}
    for t in plan["tasks"]:
        try:
            verify_cell(Path(run) / "cells" / t["id"], t, release_sha, plan["plan_sha256"])
            verified.append(t["index"])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            unverified.append(t["index"])
            errors[str(t["index"])] = str(exc)
    return {"expected_tasks": len(plan["tasks"]), "verified_indices": verified,
            "unverified_indices": unverified, "errors": errors,
            "release_sha256": release_sha, "plan_sha256": plan["plan_sha256"]}
