# Slurm execution

`study/slurm.py` submits qualification, cell arrays, and reports through `study/worker.sbatch`. Source verification, receipt-header checks, and scheduler submission run in the login shell. Qualification, simulations, and full output verification run in allocations. The 825-cell simulator plan uses `simulator/launcher.py` with the same options and a separate run directory.

## Paths and interpreter

From the repository root, with the external Python environment activated:

```bash
ORBITAL_STUDY="$(pwd)/study"
ORBITAL_RUN="$(pwd)/../orbital-moe-results/study"
ORBITAL_PYTHON="$(command -v python)"
ORBITAL_CONCURRENCY=4
"$ORBITAL_PYTHON" --version
```

Source, run directory, and interpreter paths must be accessible on compute nodes. Paths may contain spaces; keep them quoted. Qualification and execution must use the same interpreter. A virtual-environment interpreter path is preserved rather than replaced by the underlying system executable.

## Scheduler settings

The launchers request one task and no GPU. Partition, QoS, and account are omitted by default, allowing the cluster to select its defaults.

| CLI option | Environment variable | Default |
| --- | --- | --- |
| `--partition` | `MPO_SLURM_PARTITION` | Omitted |
| `--qos` | `MPO_SLURM_QOS` | Omitted |
| `--account` | `MPO_SLURM_ACCOUNT` | Omitted |
| `--cpus-per-task` | `MPO_SLURM_CPUS_PER_TASK` | `2` |
| `--mem` | `MPO_SLURM_MEM` | `8G` |
| `--time` | `MPO_SLURM_TIME` | `48:00:00` |

CLI values override environment variables. An explicit empty value, such as `--partition ""`, omits that option even when its environment variable is set. Unrelated `SBATCH_*`, `SQUEUE_*`, and `SLURM_CLUSTERS` variables are removed from scheduler subprocesses so they cannot silently change a submission.

Use a positive integer for CPUs, a Slurm memory amount such as `8G` or `12000M`, and a Slurm time value such as `12:00:00` or `2-00:00:00`. Select resources and concurrency within your cluster's limits. Concurrency ranges from 1 to 8. Four concurrent cells at the default settings request eight CPUs and 32G of memory in total. The wall-time limit is an allocation ceiling; it does not change the simulated duration or predict runtime.

For example, if your site has partition `cpu` and account `research`, configure them in your shell:

```bash
export MPO_SLURM_PARTITION=cpu
export MPO_SLURM_ACCOUNT=research
export MPO_SLURM_CPUS_PER_TASK=4
export MPO_SLURM_MEM=12G
export MPO_SLURM_TIME=12:00:00
```

These names are examples, not required site settings. You may instead pass the corresponding CLI options to each submission command. Resource options apply to all jobs submitted by that invocation, including its report job.

## Qualify the study

```bash
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/slurm.py" qualification \
  --run "$ORBITAL_RUN" --python "$ORBITAL_PYTHON"
squeue --me
```

After the job ends, inspect `"$ORBITAL_RUN/QUALIFIED.json"`. A passing study record has `status: passed`, `expected_tasks: 301`, `verified_inputs: 69`, and `verified_profiles: 11`. The launcher requires this record before submitting cells.

## Execute and report

```bash
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/slurm.py" experiments \
  --run "$ORBITAL_RUN" --python "$ORBITAL_PYTHON" \
  --concurrency "$ORBITAL_CONCURRENCY"
```

The launcher submits indices 0–300 and a report job with an `afterany` dependency on the array. Each cell executes a complete arrival stream. To inspect progress:

```bash
squeue --me
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/study_run.py" status \
  --run "$ORBITAL_RUN" --json
```

Status checks receipt metadata. Completion is established by the allocated report and `STATUS.json`, with all 301 cells verified and `paper10_status: COMPLETE_10_SEEDS`. An empty queue alone does not establish completeness. The matched result tables are written to `paper_10seeds/` within the run directory.

## Retry or repeat a report

After all tracked jobs finish, submit only the unverified indices:

```bash
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/slurm.py" retry \
  --run "$ORBITAL_RUN" --python "$ORBITAL_PYTHON" \
  --concurrency "$ORBITAL_CONCURRENCY"
```

To verify and assemble existing cell outputs again:

```bash
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/slurm.py" report \
  --run "$ORBITAL_RUN" --python "$ORBITAL_PYTHON"
```

The report action schedules no simulation cells. A timed-out cell remains unverified and is eligible for selective retry. Its partial output does not enter the complete matched export.

## Recover an uncertain submission receipt

Retain the `SUBMISSIONS/` registry and run outputs. The launcher refuses overlapping submissions and records an uncertain `sbatch` response before blocking new submissions. After checking the scheduler for the job that was actually accepted, associate its confirmed numeric job ID with the saved submission:

```bash
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/slurm.py" reconcile \
  --run "$ORBITAL_RUN" --python "$ORBITAL_PYTHON" --job-id JOBID
```

Replace `JOBID` with the confirmed ID. If more than one saved submission needs attention, select it with `--submission-name`. Reconciliation records the receipt; it does not submit another job. Preserve the registry rather than deleting it to bypass an overlap or uncertainty check.

## Use an existing allocation

If your site provides an allocation through another workflow, run the study entry points inside it:

```bash
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/study_run.py" qualify --run "$ORBITAL_RUN"
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/study_run.py" cell --run "$ORBITAL_RUN" --index 0
"$ORBITAL_PYTHON" -B "$ORBITAL_STUDY/study_report.py" --run "$ORBITAL_RUN"
```

Run cells only after qualification passes. The example executes one index; further indices come from `study/design/EXPERIMENT_GRID.csv`. For direct execution on a Linux workstation outside Slurm, add `--local` to each command. Keep run outputs outside the repository in either case.
