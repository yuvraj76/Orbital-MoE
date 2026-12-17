# Reproducing Orbital MoE

Start in the repository root on Linux. Use a new output directory beside the source tree for the quick check. Use a separate, persistent directory for production runs.

| Question | First command or guide | Evidence on success |
| --- | --- | --- |
| Is this checkout complete? | `python3 -B verify_package.py --strict` | Every distributed file matches the manifest and there are no extra files outside Git metadata. |
| Do the published values follow from the records? | `python3 -B reproduce_paper.py --output ../numbers` | `VERIFICATION.json`, numerical tables, figure data and the study export |
| Does the simulator match recorded requests? | Add `--smoke` to the preceding command with a new path, or use the [overlapping requests](#check-simulator-behavior) below. | Six policy comparisons in `MATCH.json` |
| Can I re-run a paper result from the inputs? | [Full arrival streams](#run-full-arrival-streams) | Verified full cells, per-field comparisons, matched observations and coverage by claim |

## Environment

The reference workflow uses Linux x86-64 and CPython 3.12. Source checks require Python 3.10 or later with assertions enabled. Use Bash for the examples. The numerical workflow, qualifications, simulations and comparisons require only the standard library. A writable parent directory, a writable temporary directory and a filesystem supporting POSIX file locks are needed. The launcher tests execute temporary scripts. On systems with a `noexec` temporary mount, point `TMPDIR` at an executable scratch directory outside the checkout.

For a clean runtime, run the following once. If you already activated the [plotting environment](../README.md#generate-the-pdf-and-png-figures), you can use it instead.

~~~bash
python3 -m venv ../orbital-env
source ../orbital-env/bin/activate
python3 -VV
python3 -B verify_package.py --strict
~~~

Use the same interpreter and checkout for qualification and execution. Keep the bundled routing bank and all fixed inputs unchanged. [Extracting new traces](../trace_extraction/README.md) is a separate experiment. A GPU, service credentials and an internet connection are unnecessary for the bundled runs.

The numerical workflow was exercised with CPython 3.12.16 and 3.13.5 on one Linux x86-64 system. For plots, install [the plotting requirement](../paper/requirements.txt). The [reference environment](../paper/plot-environment.json) records the package versions used for plotting. The backend is headless. Compare the CSV coordinates and uncertainties across machines. Font rendering, compression and file metadata can change PDF and PNG bytes.

## Check simulator behavior

The short check simulates one request per policy for B45, seed 109. The overlap check uses the first 14 requests of B75, seed 106. Both stop at a gap in arrivals. All included requests have finished before the next arrival under all six policies. This allows a direct comparison to the corresponding rows in the complete recorded runs.

~~~bash
python3 -B paper/check_replay.py --profile overlap --workers 2 --output ../overlap
~~~

Expect 84 matched request outcomes across six policies, with 31,648 completed stages per policy. The check compares 15 fields per request. It allows an absolute difference of 0.0000001 seconds for latency and completion time. Every other field must match exactly. Use one to six workers. Allow several minutes. A prefix taken at an arbitrary point can omit later arrivals that would compete for queues. A prefix never counts as a full-stream result.

## Run full arrival streams

The index joins the experiment plans to the observations behind each claim. A task ID identifies one condition, seed, policy and treatment. List the IDs, request counts and input hashes before starting a large run.

~~~bash
python3 -B paper/run_claims.py --list --claim paper > ../paper-cells.csv
python3 -B paper/run_claims.py --dry-run --claim random --seed 105 --output ../orbital-runs
~~~

| `--claim` | Simulator | Study | Figure 2 extension | Total IDs |
| --- | ---: | ---: | ---: | ---: |
| `table3` | 300 | 0 | 0 | 300 |
| `figure2` | 174 | 0 | 126 | 300 |
| `figure3` | 60 | 0 | 0 | 60 |
| `paper` | 354 | 0 | 126 | 480 |
| `random` | 3 | 7 | 0 | 10 |
| `bandwidth` | 108 | 210 | 42 | 360 |
| `all` | 465 | 217 | 126 | 808 |

`paper` is the union of Table III and Figures 2–3. `all` adds low-load Random and the bandwidth sweep. Shared IDs are counted once. The B90 observations feed all three paper displays. At nominal bandwidth the D1.00 and B60 inputs coincide. The plans retain separate task IDs for seeds 101–103 and use the same 42 B60 observations for seeds 104–110. Reuse adds no independent seeds. For the complete 825-cell and 301-cell campaigns, including additional controls and treatments, see the [simulator](../simulator/README.md) and [study](../study/README.md) guides. The [126-cell extension](../paper/README.md#replay-the-additional-figure-2-cells) has its own inputs and runner.

### Low-load Random

The commands below qualify the two plans, run all ten full streams sequentially and compare their results with the retained data. To try just one stream first, use the [seed 105 example](../README.md#run-the-full-arrival-stream-for-one-seed). Selecting a single seed qualifies only the plans it uses.

~~~bash
python3 -B paper/run_claims.py --qualify --claim random --output ../orbital-runs
python3 -B paper/run_claims.py --execute --claim random --output ../orbital-runs
python3 -B paper/run_claims.py --check --claim random --output ../orbital-runs
~~~

The expected outcome is 148/155 for seed 105 and full completion for the other nine seeds. The ten percentages have equal weight. Their mean is **99.5483870968%** (99.5% in the paper). Pooling all 1,505 completions and 1,512 offers gives a different statistic.

### Parallel execution and restart

First qualify all plans needed for the unsharded selection. Verify `QUALIFIED.json` for each native plan or `INPUTS_VALIDATED.json` for the Figure 2 extension. A qualification regenerates inputs and checks the environment. It launches no production cells.

~~~bash
python3 -B paper/run_claims.py --qualify --claim paper --output ../paper-runs
~~~

The example below starts four workers on a single machine. Adjust the worker count to available resources. For a single worker, omit `--shard` and run one `--execute` command. To distribute work, assign each worker a distinct one-based `I/N` with the same denominator, filters and shared run directory. Use a consistent runtime and paths across workers.

~~~bash
(
  set -e
  pids=()
  for i in 1 2 3 4; do
    python3 -B paper/run_claims.py --execute --claim paper --shard "$i/4" --output ../paper-runs &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  exit "$status"
)
~~~

After all shards succeed, run one unsharded comparison. Add `--plots` if the plotting dependency is installed.

~~~bash
python3 -B paper/run_claims.py --check --claim paper --output ../paper-runs
~~~

Each invocation creates a distinct `claim-run-…` directory. Inspect `selection.csv`, `commands.jsonl`, the individual logs, `compared_cells.csv` and `comparison.json`. Complete ten-seed groups receive intervals. Paired gains require the matched Local-only group. A complete `paper` selection writes the paper outputs to that invocation’s `paper/` directory, using only the compared full streams. The retained results supply comparison targets. Missing cells cause failure.

Re-run an interrupted `--execute` command with its original selection, shard and path. The runners check passed cells before reuse. Partial attempts do not count. Start in a fresh external directory to force a new experiment or change interpreters. `--check` compares existing cells without simulating them. The following command checks the seed 105 study cell directly.

~~~bash
python3 -B paper/compare_fresh.py --plan study --run ../orbital-runs/study --index 219
~~~

## Costs and scope

Allow a few minutes for the quick start. Qualification can take tens of minutes per plan. Each full cell uses one simulation process. Budget separately for output storage, comparison processes and working files. Measure a representative cell with your hardware before scaling. Compact mode retains the scientific summaries and request records while reducing the volume of event logs.

The 126 recorded Figure 2 extension runs took about **81.2 summed worker-hours**. Median elapsed minutes per cell were 18.4 for Local-only, 23.4 for Local-first, 50.6 for Eager, 69.2 for Random, 31.8 for Protected MPO and 39.1 for MPO-NoProtection. Peak recorded resident memory in this cohort was about 245 MiB per worker. These measurements describe that cohort. Other workloads, full evidence mode and concurrent jobs can require more memory, storage and time.

## What constitutes a match

- **Inputs and outcomes.** Require the planned task, policy, configuration, request stream and receipts. IDs, counts, discrete states and policy counters must match exactly. The [field list](../paper/compare_fresh.py) defines continuous measurements. A finite pair passes when its absolute difference is bounded by the larger of 10⁻⁷ in the field's units and 10⁻⁹ times the larger magnitude.
- **Available records.** All plans include service, system cost, provider resource and policy-counter tables. The 301 study and 126 extension cells also have request, node and link records. Comparisons use every available table. Original per-request records are unavailable for the 825 baseline cells.
- **Paper statistics.** Use seeds 101–110, equal-weight seed means and pointwise Student-t intervals with nine degrees of freedom. For gains, subtract Local-only within each matched seed first. For latency, take the mean and interpolated 95th percentile over completions per seed and then average across seeds. For energy and data, divide totals including failed work by total completions.
- **Numerical acceptance.** The [fixed targets](../paper/expected/README.md) require all 84 printed values in Table III at their displayed precision, exact counts and absolute agreement within 10⁻⁸ percentage points for the specified figure and study statistics. File hashes validate integrity within a run. A successful comparison covers only the selection identified in its output.

## Troubleshooting

| Symptom | How to proceed |
| --- | --- |
| Verification reports a missing or changed file | Start with a clean clone or extract the full release. Preserve hidden files and exact line endings. Keep environments and generated results outside the tree. Use `-B` to avoid bytecode caches. |
| Runtime or qualification mismatch | Check `python3 -VV`, disable `-O` and `PYTHONOPTIMIZE`, and qualify a new directory with the interpreter you will use throughout. |
| A check reports an existing output directory | Choose a new destination for `reproduce_paper.py` or `check_replay.py`. Production runs use a persistent parent and support verified reuse. |
| A figure looks different | Check the per-seed data and CSV coordinates first. Compare the plotting environment and fonts if the numbers agree. |
| A simulation or comparison fails | Preserve the first error, exact command, interpreter and platform, manifest SHA-256, task ID, input hashes and the applicable receipt or attempt log. Check the actual selection and the first differing field before rerunning. |
| A report says the campaign is incomplete | Use `--check` with the same filters for a subset. A native campaign report requires every cell in its own plan. |

For a reproducibility issue, share the minimal command and the first discrepancy with the software version, Python version and relevant checksums. Remove personal paths and scheduler identifiers from logs before sharing.
