#!/usr/bin/env python3
"""Submit qualified, bounded Slurm work and preserve every submission receipt.

Only source verification, receipt checks and Slurm submission run on the login
node. Simulations, qualification and reporting execute inside worker.sbatch.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REGISTRY = "SUBMISSIONS.json"
JOB_RE = re.compile(r"^([1-9][0-9]*)(?:;([A-Za-z0-9_.-]+))?$")


class LaunchError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise LaunchError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with tmp.open("x", encoding="utf8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def clean_slurm_environment():
    # Explicit resources and cluster routing must not be changed by exported
    # SBATCH/SQUEUE defaults from an earlier interactive session.
    result = {key: value for key, value in os.environ.items()
              if not key.startswith(("SBATCH_", "SQUEUE_")) and
              key not in ("SLURM_CLUSTERS", "PYTHONOPTIMIZE")}
    result["PYTHONDONTWRITEBYTECODE"] = "1"
    return result


def command(argv, *, cwd=None, timeout=45):
    try:
        result = subprocess.run(argv, cwd=cwd, env=clean_slurm_environment(),
                                text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaunchError(f"Cannot complete {argv[0]}: {exc}") from exc
    require(result.returncode == 0,
            f"{argv[0]} failed ({result.returncode}): {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


@contextmanager
def submission_lock(run):
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".submission.lock").open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LaunchError("Another launcher is updating this run. Wait for it to finish.") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def array_expression(indices, concurrency):
    require(type(concurrency) is int and 1 <= concurrency <= 8,
            "Concurrency must be an integer from 1 to 8")
    require(indices and all(type(index) is int and index >= 0 for index in indices) and
            indices == sorted(set(indices)), "Array indices must be unique, sorted nonnegative integers")
    groups = []
    first = previous = indices[0]
    for index in indices[1:]:
        if index == previous + 1:
            previous = index
            continue
        groups.append(str(first) if first == previous else f"{first}-{previous}")
        first = previous = index
    groups.append(str(first) if first == previous else f"{first}-{previous}")
    return ",".join(groups) + f"%{concurrency}"


def scheduler_arguments(*, partition=None, qos=None, account=None,
                        cpus_per_task=2, memory="8G", time_limit="48:00:00"):
    """Build explicit resource options without choosing a site's queue or account."""
    require(type(cpus_per_task) is int and cpus_per_task > 0,
            "CPUs per task must be a positive integer")
    require(isinstance(memory, str) and re.fullmatch(r"[0-9]+[KMGTkmgt]?", memory) is not None,
            "Memory must be a Slurm size such as 8000M or 8G")
    require(isinstance(time_limit, str) and
            re.fullmatch(r"(?:[0-9]+-)?[0-9]+(?::[0-9]{1,2}){0,2}|UNLIMITED", time_limit) is not None,
            "Time must use a Slurm duration such as 48:00:00 or 2-00:00:00")
    arguments = ["--ntasks=1", f"--cpus-per-task={cpus_per_task}",
                 f"--mem={memory}", f"--time={time_limit}"]
    for name, value in (("partition", partition), ("qos", qos), ("account", account)):
        if value is None or value == "":
            continue
        require(isinstance(value, str) and
                not any(character.isspace() or ord(character) < 32 or ord(character) == 127
                        for character in value),
                f"Slurm {name} must be a single nonempty name")
        arguments.append(f"--{name}={value}")
    return arguments


class Launcher:
    def __init__(self, root, run, python, concurrency=8, *, partition=None, qos=None,
                 account=None, cpus_per_task=2, memory="8G", time_limit="48:00:00"):
        self.root = Path(root).resolve()
        self.run = Path(run).expanduser().resolve()
        # Preserve the virtual environment symlink path. Resolving it to the
        # system binary would change Python's virtual-environment discovery.
        self.python = Path(os.path.abspath(os.path.expanduser(str(python))))
        self.concurrency = concurrency
        self.scheduler_argv = scheduler_arguments(partition=partition, qos=qos, account=account,
                                                  cpus_per_task=cpus_per_task, memory=memory,
                                                  time_limit=time_limit)
        require(type(concurrency) is int and 1 <= concurrency <= 8,
                "Concurrency must be an integer from 1 to 8")
        require(self.python.is_file() and os.access(self.python, os.X_OK),
                f"Python interpreter is not executable: {self.python}")
        require(self.run != self.root and self.root not in self.run.parents and
                self.run not in self.root.parents, "Use a run directory outside the release source")
        if (self.root.parent / "verify_package.py").is_file():
            source = self.root.parent
            require(self.run != source and source not in self.run.parents and self.run not in source.parents,
                    "Use a run directory outside the repository source")
        require((self.root / "SHA256SUMS").is_file(), "Missing release SHA256SUMS")
        command(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=self.root)
        from common import read_plan, verify_release
        self.release_sha = verify_release(self.root)
        self.plan = read_plan(self.root / "design/PLAN.json")
        self.plan_sha = self.plan["plan_sha256"]
        self.count = len(self.plan["tasks"])
        require(self.count > 0 and [row["index"] for row in self.plan["tasks"]] == list(range(self.count)),
                "Plan indices must be a nonempty contiguous sequence")
        self.username = pwd.getpwuid(os.getuid()).pw_name
        self.prefix = "mpo124-" + hashlib.sha256(str(self.run).encode()).hexdigest()[:8] + "-"

    def registry(self):
        path = self.run / REGISTRY
        if not path.exists():
            return {"schema": "mpo_slurm_submissions_v1", "run_directory": str(self.run),
                    "release_sha256": self.release_sha, "plan_sha256": self.plan_sha,
                    "submissions": []}
        data = read_json(path)
        require(data.get("schema") == "mpo_slurm_submissions_v1" and
                data.get("run_directory") == str(self.run) and
                data.get("release_sha256") == self.release_sha and data.get("plan_sha256") == self.plan_sha,
                "Submission registry belongs to another source, plan or run directory")
        require(isinstance(data.get("submissions"), list), "Malformed submission registry")
        return data

    def save_registry(self, registry):
        atomic_json(self.run / REGISTRY, registry)

    def queue_rows(self, cluster=None):
        argv = ["squeue", "--noheader", f"--user={self.username}", "--format=%i|%100j|%T"]
        if cluster:
            require(re.fullmatch(r"[A-Za-z0-9_.-]+", cluster) is not None, "Invalid saved Slurm cluster")
            argv.append(f"--clusters={cluster}")
        rows = []
        for line in command(argv).splitlines():
            if not line.strip() or line.startswith("CLUSTER:"):
                continue
            fields = [field.strip() for field in line.split("|")]
            require(len(fields) == 3 and re.match(r"^[1-9][0-9]*(?:[_+]|$)", fields[0]),
                    "Unexpected squeue output; no jobs were submitted")
            rows.append(tuple(fields))
        return rows

    def require_inactive(self, registry):
        clusters = {record.get("cluster") for record in registry["submissions"]
                    if record.get("status") == "submitted"} or {None}
        active = []
        known = {str(record["job_id"]) for record in registry["submissions"] if record.get("job_id")}
        for cluster in sorted(clusters, key=lambda value: value or ""):
            for job_id, name, state in self.queue_rows(cluster):
                if job_id.split("_", 1)[0] in known or name.startswith(self.prefix):
                    active.append((job_id, name, state))
        require(not active, "This run still has pending/running/completing jobs: " +
                ", ".join(f"{job} ({state})" for job, _, state in active))
        uncertain = [row for row in registry["submissions"]
                     if row.get("status") in ("submitting", "uncertain")]
        require(not uncertain,
                "An earlier sbatch response was uncertain. No automatic resubmission is permitted. "
                "Use squeue/sacct and launcher.py reconcile --job-id JOBID to bind the accepted job. "
                "Unresolved names: " + ", ".join(row["job_name"] for row in uncertain))

    def qualified(self):
        path = self.run / "QUALIFIED.json"
        require(path.is_file(), "Run submit_qualification.sh and wait for its passed QUALIFIED.json first")
        data = read_json(path)
        require(data.get("status") == "passed" and data.get("release_sha256") == self.release_sha and
                data.get("plan_sha256") == self.plan_sha,
                "Qualification is absent, failed, or bound to different source/plan bytes")
        program = ("import json,platform,sys; from pathlib import Path; "
                   "print(json.dumps({'python':platform.python_version(), "
                   "'executable':str(Path(sys.executable).resolve()), "
                   "'platform':platform.system(), 'machine':platform.machine()}))")
        runtime = json.loads(command([str(self.python), "-B", "-c", program]))
        require(data.get("runtime") == runtime,
                "Selected Python runtime differs from the passed qualification. Use the qualified interpreter.")
        return data

    def status(self):
        text = command([str(self.python), "-B", str(self.root / "run.py"), "status",
                        "--run", str(self.run), "--json"], cwd=self.root, timeout=60)
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise LaunchError("run.py status did not return valid JSON") from exc
        require(data.get("release_sha256") == self.release_sha and data.get("plan_sha256") == self.plan_sha and
                data.get("expected_tasks") == self.count, "Status belongs to different source or plan")
        verified, unverified = data.get("verified_indices"), data.get("unverified_indices")
        require(isinstance(verified, list) and isinstance(unverified, list) and
                all(type(index) is int for index in verified + unverified) and
                verified == sorted(set(verified)) and unverified == sorted(set(unverified)) and
                not set(verified).intersection(unverified) and
                sorted(verified + unverified) == list(range(self.count)),
                "Status indices do not form a disjoint complete plan partition")
        return data

    def submit(self, registry, mode, attempt, indices=None, dependency=None):
        job_name = self.prefix + mode + "-" + uuid.uuid4().hex[:6]
        argv = ["sbatch", "--parsable", "--no-requeue", *self.scheduler_argv,
                f"--job-name={job_name}", f"--chdir={self.root}", "--open-mode=append",
                f"--output={attempt}/{mode}-%A_%a.out", f"--error={attempt}/{mode}-%A_%a.err"]
        if indices is not None:
            argv.append("--array=" + array_expression(indices, self.concurrency))
        if dependency:
            require(re.fullmatch(r"[1-9][0-9]*", str(dependency)) is not None, "Invalid dependency ID")
            argv.append("--dependency=afterany:" + str(dependency))
        argv += [str(self.root / "worker.sbatch"), mode, str(self.root), str(self.run), str(self.python)]
        record = {"job_name": job_name, "mode": mode, "indices": indices,
                  "dependency_afterany": dependency, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "argv": argv, "attempt_directory": str(attempt), "status": "submitting"}
        registry["submissions"].append(record)
        self.save_registry(registry)
        try:
            result = subprocess.run(argv, cwd=self.root, env=clean_slurm_environment(),
                                    text=True, capture_output=True, timeout=45)
            (attempt / f"{mode}-submission.stdout").write_text(result.stdout, encoding="utf8")
            (attempt / f"{mode}-submission.stderr").write_text(result.stderr, encoding="utf8")
            parsed = JOB_RE.fullmatch(result.stdout.strip()) if result.returncode == 0 else None
            if parsed is None:
                record.update(status="uncertain", returncode=result.returncode,
                              error="sbatch returned failure or an unrecognized job receipt")
                self.save_registry(registry)
                raise LaunchError("sbatch did not return a trustworthy job ID. Submission details are in "
                                  f"{attempt}. Check Slurm before retrying; the launcher will not submit duplicates.")
            record.update(status="submitted", job_id=parsed.group(1), cluster=parsed.group(2))
            self.save_registry(registry)
            print(f"Submitted {mode} job {record['job_id']}")
            if result.stderr.strip():
                print(result.stderr.strip(), file=sys.stderr)
            return record["job_id"]
        except (OSError, subprocess.TimeoutExpired) as exc:
            record.update(status="uncertain", error=str(exc))
            self.save_registry(registry)
            raise LaunchError("The sbatch outcome is uncertain. Inspect Slurm and the saved submission "
                              f"record before retrying: {self.run / REGISTRY}") from exc

    def start(self, action):
        with submission_lock(self.run):
            registry = self.registry()
            self.require_inactive(registry)
            if action == "qualification":
                if (self.run / "QUALIFIED.json").exists():
                    self.qualified()
                    print("Qualification already passed for these exact source and plan bytes.")
                    return
                modes = [("qualify", None)]
            elif action == "report":
                self.qualified()
                # Aggregate status can be damaged independently of valid cell
                # evidence. Rebuild it under Slurm without consulting that
                # status or scheduling any simulation again.
                modes = [("report", None)]
                print("Submitting a report-only rebuild; no simulation cells are scheduled.")
            else:
                self.qualified()
                previous_cells = any(row.get("mode") == "cell" for row in registry["submissions"])
                require(action == "retry" or not previous_cells,
                        "Cells have previously been submitted. Use retry_missing.sh to select only unverified indices.")
                status = self.status()
                indices = status["unverified_indices"]
                modes = [("cell", indices), ("report", None)] if indices else [("report", None)]
                print(f"Verified {len(status['verified_indices'])}/{self.count}; submitting {len(indices)} cells.")
            attempt = self.run / "logs" / (datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%SZ_") +
                                           uuid.uuid4().hex[:8])
            attempt.mkdir(parents=True, exist_ok=False)
            dependency = None
            for mode, indices in modes:
                job = self.submit(registry, mode, attempt, indices=indices,
                                  dependency=dependency if mode == "report" else None)
                if mode == "cell":
                    dependency = job
            print(f"Run directory {self.run}")
            print(f"Submission receipts {self.run / REGISTRY}")

    def reconcile(self, job_id, submission_name=None):
        require(re.fullmatch(r"[1-9][0-9]*", job_id) is not None, "Supply the numeric Slurm job ID")
        with submission_lock(self.run):
            registry = self.registry()
            candidates = [row for row in registry["submissions"]
                          if row.get("status") in ("submitting", "uncertain") and
                          (submission_name is None or row["job_name"] == submission_name)]
            require(len(candidates) == 1,
                    "Select exactly one unresolved submission with --submission-name NAME")
            record = candidates[0]
            matches = [row for row in self.queue_rows()
                       if row[0].split("_", 1)[0] == job_id and row[1] == record["job_name"]]
            if not matches:
                argv = ["sacct", "--noheader", "--parsable2", f"--jobs={job_id}",
                        f"--user={self.username}", "--starttime=" + record["created_utc"][:10],
                        "--format=JobIDRaw,JobName%100,State"]
                for line in command(argv).splitlines():
                    fields = [field.strip() for field in line.split("|")]
                    if len(fields) == 3 and fields[0].split("_", 1)[0] == job_id and fields[1] == record["job_name"]:
                        matches.append(tuple(fields))
            require(matches, "Slurm did not confirm that this job ID has the saved submission's exact job name")
            record.update(status="submitted", job_id=job_id, cluster=None,
                          reconciled_utc=datetime.now(timezone.utc).isoformat())
            self.save_registry(registry)
            print(f"Reconciled {record['job_name']} with job {job_id}; no new job was submitted.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("qualification", "experiments", "retry", "report", "reconcile"))
    parser.add_argument("--run", type=Path,
                        default=Path.home() / "orbital_moe/runs/paper_reproduction")
    parser.add_argument("--python", default=os.environ.get("MPO_PYTHON", sys.executable))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--partition", default=os.environ.get("MPO_SLURM_PARTITION"),
                        help="Slurm partition (MPO_SLURM_PARTITION); omitted by default")
    parser.add_argument("--qos", default=os.environ.get("MPO_SLURM_QOS"),
                        help="Slurm QoS (MPO_SLURM_QOS); omitted by default")
    parser.add_argument("--account", default=os.environ.get("MPO_SLURM_ACCOUNT"),
                        help="Slurm account (MPO_SLURM_ACCOUNT); omitted by default")
    parser.add_argument("--cpus-per-task", type=int,
                        default=os.environ.get("MPO_SLURM_CPUS_PER_TASK", "2"),
                        help="CPUs per job (MPO_SLURM_CPUS_PER_TASK; default 2)")
    parser.add_argument("--mem", dest="memory", default=os.environ.get("MPO_SLURM_MEM", "8G"),
                        help="Memory per job (MPO_SLURM_MEM; default 8G)")
    parser.add_argument("--time", dest="time_limit", default=os.environ.get("MPO_SLURM_TIME", "48:00:00"),
                        help="Wall-time limit (MPO_SLURM_TIME; default 48:00:00)")
    parser.add_argument("--job-id")
    parser.add_argument("--submission-name")
    args = parser.parse_args(argv)
    try:
        launcher = Launcher(HERE, args.run, args.python, args.concurrency,
                            partition=args.partition, qos=args.qos, account=args.account,
                            cpus_per_task=args.cpus_per_task, memory=args.memory,
                            time_limit=args.time_limit)
        if args.action == "reconcile":
            require(args.job_id is not None, "Reconciliation requires --job-id")
            launcher.reconcile(args.job_id, args.submission_name)
        else:
            require(args.job_id is None and args.submission_name is None,
                    "Job-reconciliation arguments apply only to reconcile")
            launcher.start(args.action)
    except (LaunchError, ValueError, KeyError, FileNotFoundError, PermissionError) as exc:
        print(f"Submission stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
