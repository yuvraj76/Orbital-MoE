# Simulator execution

This directory contains the physical engine, provider policies, fixed trace and inputs, experiment plan, and validation tools. Replay requires CPython 3.12 on Linux for the reference workflow (the source requires Python 3.10 or newer) without optimization and uses only the standard library. It needs no GPU, model download, or network access.

Run the commands below from the repository root with an activated Python environment. Keep that environment and all results outside the source tree, as shown in the [Linux quick start](../README.md#linux-quick-start). Source verification rejects unmanifested Python files inside the repository.

## Qualify a local runtime

```bash
python -B verify_package.py
python -B simulator/run.py qualify --run ../orbital-moe-results/simulator --local
```

Qualification verifies the source manifest and runtime, runs the test suite, regenerates all 119 matched input references, compares full and compact evidence for 17 policy/overhead profiles, and checks overlapping demand. A successful `QUALIFIED.json` authorizes the exact source, plan, and interpreter to execute cells in that run directory. Use the same interpreter and run path throughout.

## Run a cell and inspect its result

After qualification passes:

```bash
python -B simulator/run.py cell --run ../orbital-moe-results/simulator --index 0 --local
python -B simulator/run.py status --run ../orbital-moe-results/simulator --json
```

Indices 0–824 are listed in `design/EXPERIMENT_GRID.csv`. Each index runs one complete planned arrival stream for one condition, seed, and policy. The command above runs only index 0. Short qualification probes are separate from production cells.

The status command checks receipt metadata. A report performs the full output-integrity and numerical reconciliation checks:

```bash
python -B simulator/report.py --run ../orbital-moe-results/simulator
```

The report writes `STATUS.json` and analysis tables under the run directory. `COMPLETE` requires all 825 planned cells to verify. An incomplete report identifies missing or invalid cells and returns a nonzero exit code.

## Optional Slurm execution

The launcher uses the cluster's default partition, QoS, and account unless you supply them. Its default resource request is one task with two CPUs, 8G of memory, and a 48-hour wall-clock limit. No GPU is requested. The source, results path, and selected interpreter must be accessible on compute nodes.

```bash
python -B simulator/launcher.py qualification \
  --run ../orbital-moe-results/simulator \
  --python "$(command -v python)"
```

After that run's qualification reports `passed`, submit the planned cells:

```bash
python -B simulator/launcher.py experiments \
  --run ../orbital-moe-results/simulator \
  --python "$(command -v python)" \
  --concurrency 4
```

Use `--partition`, `--qos`, and `--account` only for values available on your cluster. `--cpus-per-task`, `--mem`, and `--time` set per-job resources. The [Slurm guide](../study/docs/SLURM.md) documents these options, their environment-variable equivalents, and receipt recovery. The same options apply to both launchers.

The launcher submits an array followed by an allocated reporting job. Source verification and scheduler submission run in the login shell; qualification, simulations, and reports run in allocations. The convenience shell scripts in this directory forward options to the launcher and use `MPO_PYTHON`, or `python3` if it is unset.

Monitor with `squeue --me`. An empty queue does not establish scientific completeness: require `status: COMPLETE`, `expected_tasks: 825`, and `verified_tasks: 825` in `STATUS.json`. After tracked jobs have ended, retry only missing or invalid cells or request a report:

```bash
python -B simulator/launcher.py retry --run ../orbital-moe-results/simulator --python "$(command -v python)" --concurrency 4
python -B simulator/launcher.py report --run ../orbital-moe-results/simulator --python "$(command -v python)"
```

The launcher records submissions under `SUBMISSIONS/`, preserves failed-attempt evidence, and refuses overlapping submissions. An uncertain scheduler receipt blocks further submissions until it is reconciled. A wall-clock timeout leaves an incomplete cell; it does not shorten the simulated horizon or validate a partial result.

## Integrity and interpretation

`RELEASE_MANIFEST.json` binds source and input files. `design/PLAN.json` binds tasks to exact trace, placement, resource, arrival, and request-identity hashes. The supported reproduction workflow uses these fixed inputs unchanged. Broad seed and rate lists in a configuration template do not replace the exact task definitions in the plan.

See [configuration](../docs/CONFIGURATION.md), [methods](../METHODS.md), [experiment definitions](../docs/EXPERIMENTS.md), and [validation](../docs/VALIDATION.md) for assumptions and acceptance checks. The separate [paper workflow](../paper/README.md) explains which artifacts can be regenerated from retained tables and which simulations are available for individual paper cohorts.
