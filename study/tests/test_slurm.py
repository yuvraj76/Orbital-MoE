"""Executable fake-Slurm checks for safe submission and failure handling.

These tests never contact a scheduler and never run a production simulation.
They invoke the actual launcher/worker against a small, checksummed fixture.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

RELEASE = Path(__file__).resolve().parents[1]
RELEASE_SHA = "a" * 64
PLAN_SHA = "b" * 64

FAKE_SLURM = r'''#!PYTHON
import json,os,sys
from pathlib import Path
state_path=Path(os.environ['FAKE_SLURM_STATE'])
data=json.loads(state_path.read_text())
name=Path(sys.argv[0]).name
args=sys.argv[1:]
if name=='squeue':
    if os.environ.get('FAKE_QUEUE_FAIL'):
        print('slurm_load_jobs error: Unable to contact slurm controller',file=sys.stderr)
        raise SystemExit(1)
    for job in data['jobs']:
        if job.get('active'):
            print(job['id']+'|'+job['name']+'|RUNNING')
elif name=='sbatch':
    if os.environ.get('FAKE_SBATCH_FAIL'):
        print('sbatch: error: connection interrupted',file=sys.stderr)
        raise SystemExit(1)
    number=str(data['next'])
    data['next']+=1
    jobname=next(a.split('=',1)[1] for a in args if a.startswith('--job-name='))
    data['jobs'].append({'id':number,'name':jobname,'active':True,'args':args})
    state_path.write_text(json.dumps(data))
    if os.environ.get('FAKE_MALFORMED_RECEIPT'):
        print('unknown accepted response')
    else:
        print(number+(';' + os.environ['FAKE_CLUSTER'] if os.environ.get('FAKE_CLUSTER') else ''))
elif name=='sacct':
    query=next(a.split('=',1)[1] for a in args if a.startswith('--jobs='))
    for job in data['jobs']:
        if job['id']==query:
            print(job['id']+'|'+job['name']+'|COMPLETED')
else:
    raise SystemExit('Unexpected fake scheduler command')
'''

FAKE_RUN = r'''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('action');p.add_argument('--run',type=Path,required=True)
p.add_argument('--index',type=int);p.add_argument('--json',action='store_true')
a=p.parse_args();a.run.mkdir(parents=True,exist_ok=True)
with (a.run/'cli_calls.jsonl').open('a') as f:
    f.write(json.dumps({'action':a.action,'index':a.index})+'\n')
if a.action=='status':
    file=a.run/'status_fixture.json'
    print(file.read_text() if file.exists() else json.dumps({'verified_indices':[],
        'unverified_indices':list(range(301)),'expected_tasks':301,'release_sha256':'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        'plan_sha256':'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'}))
else:
    print(json.dumps({'worker_action':a.action,'index':a.index}))
'''


class SlurmLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.top = Path(self.temp.name)
        self.root = self.top / "release with spaces"
        self.root.mkdir()
        (self.root / "design").mkdir()
        self.run = self.top / "run with spaces"
        self.bin = self.top / "bin"
        self.bin.mkdir()
        for name in ("slurm.py", "worker.sbatch"):
            shutil.copyfile(RELEASE / name, self.root / name)
        (self.root / "study_common.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "SOURCE_ROOT = Path(__file__).resolve().parent\n"
            f"def verify_release(root): return {RELEASE_SHA!r}\n"
            "def read_plan(path): return json.loads(Path(path).read_text())\n")
        (self.root / "design/PLAN.json").write_text(json.dumps({
            "plan_sha256": PLAN_SHA, "tasks": [{"index": i} for i in range(301)]}))
        (self.root / "study_run.py").write_text(FAKE_RUN)
        (self.root / "study_report.py").write_text("import sys\nprint('report worker',sys.argv[1:])\n")
        self.seal()
        self.state = self.top / "fake_slurm.json"
        self.state.write_text(json.dumps({"next": 1001, "jobs": []}))
        for name in ("sbatch", "squeue", "sacct"):
            path = self.bin / name
            path.write_text(FAKE_SLURM.replace("#!PYTHON", "#!/usr/bin/env python3", 1))
            path.chmod(0o755)
        self.env = {**os.environ, "PATH": os.pathsep.join((str(self.bin), str(Path(sys.executable).parent), os.environ.get("PATH", ""))),
                    "FAKE_SLURM_STATE": str(self.state), "MPO_PYTHON": sys.executable,
                    "PYTHONDONTWRITEBYTECODE": "1"}
        for key in ("FAKE_QUEUE_FAIL", "FAKE_SBATCH_FAIL", "FAKE_MALFORMED_RECEIPT", "FAKE_CLUSTER"):
            self.env.pop(key, None)
        for key in tuple(self.env):
            if key.startswith("MPO_SLURM_"):
                self.env.pop(key)

    def seal(self):
        rows = []
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                rows.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(path.relative_to(self.root)))
        (self.root / "SHA256SUMS").write_text("\n".join(rows) + "\n")

    def execute(self, action, *arguments, success=True):
        result = subprocess.run([sys.executable, "-B", str(self.root / "slurm.py"), action,
                                 "--run", str(self.run), *map(str, arguments)],
                                env=self.env, capture_output=True, text=True, timeout=20)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def jobs(self):
        return json.loads(self.state.read_text())["jobs"]

    def inactive(self):
        data = json.loads(self.state.read_text())
        for row in data["jobs"]:
            row["active"] = False
        self.state.write_text(json.dumps(data))

    def qualify(self, **updates):
        self.run.mkdir(exist_ok=True)
        (self.run / "QUALIFIED.json").write_text(json.dumps({
            "status": "passed", "release_sha256": RELEASE_SHA, "plan_sha256": PLAN_SHA,
            "runtime": {"python": platform.python_version(), "executable": str(Path(sys.executable).resolve()),
                        "platform": platform.system(), "machine": platform.machine()}, **updates}))

    def status(self, verified, missing, **updates):
        (self.run / "status_fixture.json").write_text(json.dumps({
            "verified_indices": verified, "unverified_indices": missing, "expected_tasks": 301,
            "release_sha256": RELEASE_SHA, "plan_sha256": PLAN_SHA, **updates}))

    def test_qualification_is_slurm_only_and_uses_explicit_resource_caps(self):
        self.execute("qualification")
        self.assertEqual(len(self.jobs()), 1)
        args = self.jobs()[0]["args"]
        for flag in ("--ntasks=1", "--cpus-per-task=2", "--mem=8G", "--time=48:00:00", "--no-requeue"):
            self.assertIn(flag, args)
        self.assertFalse(any("gpu" in arg or arg.startswith("--array") for arg in args))
        self.assertFalse(any(arg.startswith(("--partition=", "--qos=", "--account=")) for arg in args))
        worker = (self.root / "worker.sbatch").read_text()
        self.assertNotIn("#SBATCH --partition", worker)
        self.assertNotIn("#SBATCH --qos", worker)
        self.assertFalse((self.run / "cli_calls.jsonl").exists())
        self.assertEqual(args[-5:], [str(self.root / "worker.sbatch"), "qualify", str(self.root), str(self.run), sys.executable])
        self.assertTrue(self.jobs()[0]["name"].startswith("paper10-"))


    def test_custom_scheduler_resources_and_interpreter_path_with_spaces(self):
        python_path = self.top / "environment with spaces" / "bin" / "python"
        python_path.parent.mkdir(parents=True)
        python_path.symlink_to(sys.executable)
        self.execute("qualification", "--partition", "cpu-short", "--qos", "normal",
                     "--account", "research42", "--cpus-per-task", "4", "--mem", "12G",
                     "--time", "1-06:30:00", "--python", python_path)
        args = self.jobs()[0]["args"]
        for flag in ("--partition=cpu-short", "--qos=normal", "--account=research42",
                     "--cpus-per-task=4", "--mem=12G", "--time=1-06:30:00"):
            self.assertIn(flag, args)
        self.assertEqual(args[-4:], ["qualify", str(self.root), str(self.run), str(python_path)])
        self.assertIn("--chdir=" + str(self.root), args)
        self.assertTrue(any(arg.startswith("--output=" + str(self.run / "logs")) for arg in args))

    def test_scheduler_environment_defaults_and_cli_precedence(self):
        self.env.update(MPO_SLURM_PARTITION="batch", MPO_SLURM_QOS="regular",
                        MPO_SLURM_ACCOUNT="project-a", MPO_SLURM_CPUS_PER_TASK="3",
                        MPO_SLURM_MEM="6000M", MPO_SLURM_TIME="03:15:00")
        self.execute("qualification")
        args = self.jobs()[0]["args"]
        for flag in ("--partition=batch", "--qos=regular", "--account=project-a",
                     "--cpus-per-task=3", "--mem=6000M", "--time=03:15:00"):
            self.assertIn(flag, args)
        self.inactive()
        self.execute("qualification", "--partition", "cpu", "--qos", "",
                     "--account", "project-b", "--cpus-per-task", "5",
                     "--mem", "10G", "--time", "45")
        args = self.jobs()[1]["args"]
        for flag in ("--partition=cpu", "--account=project-b", "--cpus-per-task=5",
                     "--mem=10G", "--time=45"):
            self.assertIn(flag, args)
        self.assertFalse(any(arg.startswith("--qos=") for arg in args))

    def test_invalid_scheduler_options_do_not_submit(self):
        for arguments in (("--cpus-per-task", "0"), ("--cpus-per-task", "-1"),
                          ("--mem", "8 G"), ("--time", "tomorrow"),
                          ("--partition", "batch\nextra"), ("--account", "two names")):
            with self.subTest(arguments=arguments):
                self.execute("qualification", *arguments, success=False)
        self.assertEqual(self.jobs(), [])

    def test_worker_preserves_interpreter_path_with_spaces(self):
        python_path = self.top / "environment with spaces" / "bin" / "python"
        python_path.parent.mkdir(parents=True)
        python_path.symlink_to(sys.executable)
        result = subprocess.run(
            ["bash", str(self.root / "worker.sbatch"), "cell",
             str(self.root), str(self.run), str(python_path)],
            env={**self.env, "SLURM_JOB_ID": "1001", "SLURM_ARRAY_TASK_ID": "2"},
            text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"index": 2', result.stdout)

    def test_duplicate_active_submission_is_rejected(self):
        self.execute("qualification")
        result = self.execute("qualification", success=False)
        self.assertIn("still has", result.stderr)
        self.assertEqual(len(self.jobs()), 1)

    def test_experiments_require_source_bound_passed_qualification(self):
        self.execute("experiments", success=False)
        self.qualify(status="failed")
        self.execute("experiments", success=False)
        self.qualify(plan_sha256="wrong")
        self.execute("experiments", success=False)
        self.assertEqual(self.jobs(), [])

    def test_stale_qualification_and_different_runtime_do_not_queue_work(self):
        self.qualify(plan_sha256="wrong")
        self.execute("qualification", success=False)
        self.qualify(runtime={"python": "0.0.0"})
        result = self.execute("experiments", success=False)
        self.assertIn("runtime differs", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_initial_array_and_afterany_report_use_safe_argument_boundaries(self):
        self.qualify()
        self.execute("experiments")
        array, report = self.jobs()
        self.assertIn("--array=0-300%8", array["args"])
        self.assertIn("--dependency=afterany:1001", report["args"])
        self.assertEqual(array["args"][-4:], ["cell", str(self.root), str(self.run), sys.executable])
        self.assertEqual(report["args"][-4:], ["report", str(self.root), str(self.run), sys.executable])
        calls = [json.loads(line) for line in (self.run / "cli_calls.jsonl").read_text().splitlines()]
        self.assertEqual([row["action"] for row in calls], ["status"])

    def test_retry_only_unverified_cells_after_all_prior_jobs_are_inactive(self):
        self.qualify()
        self.execute("experiments")
        self.status([i for i in range(301) if i not in (1, 3, 300)], [1, 3, 300])
        self.execute("retry", success=False)
        self.inactive()
        self.execute("retry", "--concurrency", "3")
        self.assertIn("--array=1,3,300%3", self.jobs()[2]["args"])
        self.assertIn("--dependency=afterany:1003", self.jobs()[3]["args"])
        registry = json.loads((self.run / "PAPER10_SUBMISSIONS.json").read_text())
        self.assertEqual(registry["submissions"][2]["indices"], [1, 3, 300])
        self.assertNotEqual(registry["submissions"][0]["attempt_directory"],
                            registry["submissions"][2]["attempt_directory"])

    def test_completed_retry_submits_only_report(self):
        self.qualify()
        self.status(list(range(301)), [])
        self.execute("retry")
        self.assertEqual(len(self.jobs()), 1)
        self.assertEqual(self.jobs()[0]["args"][-4], "report")
        self.assertFalse(any(arg.startswith("--array") for arg in self.jobs()[0]["args"]))

    def test_report_only_repairs_broken_status_without_repeating_cells(self):
        self.qualify()
        self.execute("experiments")
        self.execute("report", success=False)
        self.inactive()
        (self.run / "STATUS.json").write_text('{"status":')
        (self.run / "status_fixture.json").write_text("not valid JSON")
        self.execute("report")
        self.assertEqual(len(self.jobs()), 3)
        self.assertEqual(self.jobs()[2]["args"][-4], "report")
        self.assertFalse(any(arg.startswith("--array") for arg in self.jobs()[2]["args"]))
        calls = [json.loads(line) for line in (self.run / "cli_calls.jsonl").read_text().splitlines()]
        self.assertEqual([row["action"] for row in calls], ["status"])

    def test_scheduler_connect_failure_prevents_submission(self):
        self.env["FAKE_QUEUE_FAIL"] = "1"
        result = self.execute("qualification", success=False)
        self.assertIn("Unable to contact", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_sbatch_error_retains_uncertain_record_and_stops_repeat(self):
        self.env["FAKE_SBATCH_FAIL"] = "1"
        self.execute("qualification", success=False)
        data = json.loads((self.run / "PAPER10_SUBMISSIONS.json").read_text())
        self.assertEqual(data["submissions"][0]["status"], "uncertain")
        self.env.pop("FAKE_SBATCH_FAIL")
        result = self.execute("qualification", success=False)
        self.assertIn("uncertain", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_passed_qualification_and_repeat_initial_submission_are_idempotent(self):
        self.qualify()
        self.execute("qualification")
        self.assertEqual(self.jobs(), [])
        self.execute("experiments")
        self.inactive()
        result = self.execute("experiments", success=False)
        self.assertIn("slurm.py retry", result.stderr)
        self.assertEqual(len(self.jobs()), 2)

    def test_malformed_sbatch_receipt_preserves_uncertainty_and_reconciles_exact_job(self):
        self.env["FAKE_MALFORMED_RECEIPT"] = "1"
        self.execute("qualification", success=False)
        data = json.loads((self.run / "PAPER10_SUBMISSIONS.json").read_text())
        self.assertEqual(data["submissions"][0]["status"], "uncertain")
        self.env.pop("FAKE_MALFORMED_RECEIPT")
        self.inactive()
        self.execute("qualification", success=False)
        self.assertEqual(len(self.jobs()), 1)
        self.execute("reconcile", "--job-id", "9999", success=False)
        self.execute("reconcile", "--job-id", "1001")
        data = json.loads((self.run / "PAPER10_SUBMISSIONS.json").read_text())
        self.assertEqual(data["submissions"][0]["status"], "submitted")
        self.assertEqual(len(self.jobs()), 1)

    def test_cluster_suffix_in_parsable_job_receipt(self):
        self.env["FAKE_CLUSTER"] = "cluster_a"
        self.execute("qualification")
        data = json.loads((self.run / "PAPER10_SUBMISSIONS.json").read_text())
        self.assertEqual((data["submissions"][0]["job_id"], data["submissions"][0]["cluster"]),
                         ("1001", "cluster_a"))
        self.execute("qualification", success=False)
        self.assertEqual(len(self.jobs()), 1)

    def test_invalid_status_partition_and_concurrency_are_rejected(self):
        self.qualify()
        self.execute("experiments", "--concurrency", "9", success=False)
        self.execute("experiments", "--concurrency", "0", success=False)
        self.status([0], [0, 1, 2, 3])
        self.execute("experiments", success=False)
        self.status([], [0, 1, 2, 9])
        self.execute("experiments", success=False)
        self.assertEqual(self.jobs(), [])

    def test_source_mutation_is_rejected_before_scheduler_contact(self):
        with (self.root / "worker.sbatch").open("a") as stream:
            stream.write("\n# unexpected source edit\n")
        result = self.execute("qualification", success=False)
        self.assertIn("sha256sum", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_worker_rejects_login_execution_and_forwards_exact_array_index(self):
        args = ["bash", str(self.root / "worker.sbatch"), "cell", str(self.root), str(self.run), sys.executable]
        env = {**self.env}
        env.pop("SLURM_JOB_ID", None)
        result = subprocess.run(args, env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must run through Slurm", result.stderr)
        env["SLURM_JOB_ID"] = "1001"
        env.pop("SLURM_ARRAY_TASK_ID", None)
        result = subprocess.run(args, env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        env["SLURM_ARRAY_TASK_ID"] = "3"
        result = subprocess.run(args, env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"index": 3', result.stdout)

    def test_launcher_works_from_different_directory_and_spaces(self):
        result = subprocess.run([sys.executable, "-B", str(self.root / "slurm.py"), "qualification", "--run", str(self.run)],
                                cwd=self.top, env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.jobs()), 1)

    def test_array_range_compression(self):
        spec = importlib.util.spec_from_file_location("tested_launcher", RELEASE / "slurm.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.array_expression([0, 1, 2, 5, 7, 8, 9], 8), "0-2,5,7-9%8")
        for values in ([], [1, 1], [2, 1], [-1], [True]):
            with self.assertRaises(module.LaunchError):
                module.array_expression(values, 8)


    def test_study_rejects_incorrect_task_count_even_with_valid_checksums(self):
        path = self.root / "design/PLAN.json"
        data = json.loads(path.read_text())
        data["tasks"] = data["tasks"][:300]
        path.write_text(json.dumps(data))
        self.seal()
        result = self.execute("qualification", success=False)
        self.assertIn("exactly 301", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_submission_lock_prevents_concurrent_launcher(self):
        import fcntl
        self.run.mkdir()
        with (self.run / ".submission.lock").open("a+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.execute("qualification", success=False)
            self.assertIn("Another launcher", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_registry_from_another_study_cannot_authorize_submission(self):
        self.run.mkdir()
        (self.run / "PAPER10_SUBMISSIONS.json").write_text(json.dumps({
            "schema": "mpo_slurm_submissions_v1", "run_directory": str(self.run),
            "release_sha256": RELEASE_SHA, "plan_sha256": PLAN_SHA, "submissions": []}))
        result = self.execute("qualification", success=False)
        self.assertIn("another source", result.stderr)
        self.assertEqual(self.jobs(), [])

    def test_qualification_and_report_workers_use_study_entrypoints(self):
        env = {**self.env, "SLURM_JOB_ID": "1001"}
        for mode in ["qualify", "report"]:
            result = subprocess.run(["bash", str(self.root / "worker.sbatch"), mode,
                                     str(self.root), str(self.run), sys.executable],
                                    env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('"worker_action": "qualify"' if mode == "qualify" else "report worker", result.stdout)
        calls = [json.loads(line) for line in (self.run / "cli_calls.jsonl").read_text().splitlines()]
        self.assertEqual([row["action"] for row in calls], ["qualify"])

    def test_slurm_environment_does_not_inherit_resource_overrides(self):
        spec = importlib.util.spec_from_file_location("tested_slurm_environment", RELEASE / "slurm.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from unittest.mock import patch
        with patch.dict(os.environ, {"SBATCH_MEM": "999G", "SBATCH_PARTITION": "other",
                                     "SQUEUE_CLUSTERS": "other", "SLURM_CLUSTERS": "other",
                                     "PYTHONOPTIMIZE": "1"}):
            clean = module.clean_slurm_environment()
        self.assertFalse(any(k.startswith(("SBATCH_", "SQUEUE_")) for k in clean))
        self.assertNotIn("SLURM_CLUSTERS", clean)
        self.assertNotIn("PYTHONOPTIMIZE", clean)
        self.assertEqual(clean["PYTHONDONTWRITEBYTECODE"], "1")


if __name__ == "__main__":
    unittest.main()
