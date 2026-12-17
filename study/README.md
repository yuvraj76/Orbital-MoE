# Ten-seed study

This directory runs the bandwidth, low-load, coordination-delay, and route-readiness comparisons using the Orbital MoE simulator in `../simulator/`. The plan fixes each condition, seed, policy, and treatment before execution. A cell is one complete arrival stream for one such combination.

The runnable plan contains **301 cells across 69 matched input sets**. The report combines their verified outputs with **279 selected reference cells** to form **580 matched cells**, with seeds 101–110 in every reported comparison. The reference tables are included in `reference_results/`; the 301 runnable cells produce fresh outcomes in the chosen run directory. [EXPERIMENTS.md](docs/EXPERIMENTS.md) gives the exact coverage and metric definitions.

## Linux execution

Use CPython 3.12 on Linux for the reference workflow (the source requires Python 3.10 or newer) without optimization. Bundled replay uses only the standard library and needs no GPU, model download, or network access. Follow the [root quick start](../README.md#linux-quick-start) to create an environment outside the repository. Run these commands from the repository root:

```bash
python -B verify_package.py
python -B study/study_run.py qualify --run ../orbital-moe-results/study --local
```

Qualification checks the source and runtime, runs the tests, regenerates all 69 fixed input sets, and verifies full/compact agreement for 11 profiles and overlapping demand. A passing `QUALIFIED.json` binds the exact source, plan, and interpreter to the run directory.

After qualification passes, run a cell by its index in `design/EXPERIMENT_GRID.csv`:

```bash
python -B study/study_run.py cell --run ../orbital-moe-results/study --index 0 --local
python -B study/study_run.py status --run ../orbital-moe-results/study --json
python -B study/study_report.py --run ../orbital-moe-results/study --local
```

Indices range from 0 to 300. Running one index executes one cell. Keep all results outside the source tree and use the same interpreter throughout. Status checks receipt metadata; the report validates outputs and creates the complete matched export only when every required cell passes. An incomplete report returns a nonzero exit status and identifies unverified indices.

## Optional Slurm execution

`slurm.py` submits qualification, experiment arrays, selective retries, and reports through `worker.sbatch`. It uses the cluster's default partition, QoS, and account unless you supply values. CPU, memory, wall-time, and concurrency settings are configurable. See [SLURM.md](docs/SLURM.md) for the full contract and receipt-recovery commands.

From the repository root:

```bash
python -B study/slurm.py qualification --run ../orbital-moe-results/study --python "$(command -v python)"
```

After qualification passes:

```bash
python -B study/slurm.py experiments --run ../orbital-moe-results/study --python "$(command -v python)" --concurrency 4
```

## Model and outputs

The study uses 66 satellites, three providers, and a 32-layer Top-2 trace. The six main policies are Local-only, Local-first, Eager, Random, Protected MPO, and MPO-NoProtection. A Route-aware Eager control isolates readiness information. The coordination-delay treatment inserts 20 or 50 ms before each stage evaluation, including local stages, and then evaluates fresh offers. See [METHODS.md](../METHODS.md) and [CONFIGURATION.md](../docs/CONFIGURATION.md) for assumptions and settings.

The complete `paper_10seeds/` export contains service, system-cost, provider-resource, and policy-counter tables; per-seed metrics; confidence intervals; paired contrasts; and cell provenance. `STATUS.json` records run completeness, and `PAPER10_READY.json` binds the export to its source and plan. [VALIDATION.md](docs/VALIDATION.md) describes the acceptance checks.

The 580-cell export is a defined reporting subset. It does not imply that the study plan freshly executes every cohort used in the paper figures. The separate [paper workflow](../paper/README.md) identifies retained-table artifact reproduction and available paper-specific simulations.
