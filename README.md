# Orbital MoE

**Multi-Provider Orbital Mixture-of-Experts Inference: Architecture, Challenges, and Opportunities**  
Yuvraj Sahni, Jiannong Cao, and Lei Yang

When demand concentrates at one satellite provider, its neighbors can help execute selected experts. How much service does this gain, and what happens to requests from the providers doing the helping? Orbital MoE studies these questions with 66 satellites, three providers, and 72 fixed Mixtral routing traces.

| Completion gain over Local-only | Completion by request origin |
| :---: | :---: |
| [![Figure 2. Gain increases as demand concentrates at P0.](docs/figures/figure_2.png)](docs/figures/figure_2.png) | [![Figure 3. In the hotspot, Protected MPO preserves service for both assisting providers.](docs/figures/figure_3.png)](docs/figures/figure_3.png) |

At 90% of requests originating at P0, Protected MPO gains **14.7 percentage points** over Local-only while completing every P1 and P2 request in the ten seeds. MPO-NoProtection gains **42.8 points**, with 86.2% and 84.6% completion at P1 and P2. The figures show pointwise 95% confidence intervals. [Numerical data and definitions](paper/expected/README.md)

## Reproduce the six-condition Table III

The [v1.0.0 release](https://github.com/yuvraj76/Orbital-MoE/releases/tag/v1.0.0) contains all the numerical results used in the revised manuscript. Its original LaTeX export shows five conditions and four service costs. The [additional table script](paper/rebuild_table_iii.py) on this branch includes the light-load results at 0.5 requests/min and the estimated control traffic. The simulator, configurations, traces and recorded runs are unchanged.

Run the [Linux quick start](#linux-quick-start) below. From the repository root, use the same results directory and a new output directory.

~~~bash
python3 -B paper/rebuild_table_iii.py ../orbital-numbers ../orbital-table-iii
~~~

The script checks all 102 reported values and writes `table_iii_6_conditions.csv` and `table_iii_6_conditions.tex` in the new directory. The LaTeX table uses `booktabs`. The [paper guide](paper/README.md#six-condition-table-iii) explains the calculations.

**Using the original tag?** Keep that checkout intact. Download [the standalone script](paper/rebuild_table_iii.py) from this branch and save it **outside** your checkout. Run it with Python 3.12, the path to your existing reproduction output and a new destination. There is no need to rerun simulations.

## Release and licensing

Version **1.0.0** identifies the public reproducibility release prepared for
the revised IEEE Network manuscript. See [release notes](RELEASE_NOTES.md)
and [citation information](CITATION.cff). The simulator and original
software documentation are distributed under the [MIT License](LICENSE);
the trace bank, research records, numerical results, and figures are
separate research artifacts. See [licensing scope](LICENSE_SCOPE.md)
and [data sources and reuse](DATA_SOURCES.md) for the applicable distinctions.

Use the official release tag `v1.0.0` or record the exact checkout commit
when reporting reproduced results.

To check the full distribution on Linux before running experiments:

~~~bash
python3 -B verify_package.py --strict
~~~

## Linux quick start

Use an unpacked release or a clean clone on Linux. Run the commands from the directory containing this README. The numerical workflow and simulator use the Python standard library. They run offline on a CPU with the bundled traces.

~~~bash
python3 -B reproduce_paper.py --output ../orbital-numbers --smoke
~~~

Use CPython 3.12 as the reference environment. Allow a few minutes for the first check. Use a new external output directory each time. A successful run prints **PASS**, writes `VERIFICATION.json`, and produces the following results.

| Directory | What to look for |
| --- | --- |
| `paper/` | Five-condition Table III export, figure coordinates, per-seed data, and hotspot metrics |
| `study/` | Recomputed study cells, 580 matched observations, 232 summaries, and 160 paired contrasts |
| `replay/` | One fresh, isolated request under each of the six policies, compared with the same requests in the recorded runs |

The statistics come from the bundled experiment records. The `--smoke` option also exercises the simulator. Omit it for a numerical check alone. A failed check exits with a nonzero status. [How to interpret a difference](docs/REPRODUCIBILITY.md#troubleshooting)

### Generate the PDF and PNG figures

Only plotting needs Matplotlib. Install it in a separate environment outside the repository. Keep generated results there or in another external directory.

~~~bash
python3 -m venv ../orbital-moe-env
source ../orbital-moe-env/bin/activate
python -m pip install -r paper/requirements.txt
python -B reproduce_paper.py --plots --output ../orbital-figures
~~~

Open `paper/figure_2.pdf` and `paper/figure_3.pdf` under the new output directory. The [paper workflow](paper/README.md) details each file and its inputs.

### Run the full arrival stream for one seed

A simulation cell is one policy, condition, and seed. The example below runs Random at 0.5 requests/min for seed 105, checks the outcome against the recorded requests, and reports **148 of 155** completed. The **99.5%** result is the mean across seeds 101–110. A single seed has its own completion rate.

~~~bash
python3 -B paper/run_claims.py --list --claim random
python3 -B paper/run_claims.py --qualify --claim random --seed 105 --output ../orbital-runs
python3 -B paper/run_claims.py --execute --claim random --seed 105 --output ../orbital-runs
~~~

Qualification runs tests and regenerates inputs for the selected plan. Allow substantially more time for full simulation than for the quick start. Use the [reproduction guide](docs/REPRODUCIBILITY.md) for resource estimates, exact cell lists, parallel runs, resume instructions, and the rules for comparing results.

## Model and experiments

Each request executes all layers of its prefill and cached decode passes. At each stage, two selected experts return outputs to the source. The simulator models FIFO queues, transmission and propagation, compute and radio energy, and deadlines. It replays the recorded routing workload. The reported latencies are simulated service times.

| Policy | Identifier | Provider selection |
| --- | --- | --- |
| Local-only | `local` | Keep both experts at home. |
| Local-first | `lf` | Seek peers when the local pair is predicted infeasible. |
| Eager | `eager` | Consider local and peer offers at every stage. |
| Random | `random` | Draw uniformly from distinct feasible ordered provider pairs. |
| Protected MPO | `mpo_route_demand_4q` | Seek peers selectively and protect the serving provider's home workload. |
| MPO-NoProtection | `mpo_no_protection_wait` | Use the same discovery rule and retain physical energy waiting without the additional safeguards. |

The experiment grids call the final arm `MPO-NoProtection-Wait`. The paper uses the shorter label shown here. Both select the same code.

| Resource | Contents |
| --- | --- |
| [Methods](METHODS.md) · [Pseudocode](docs/PSEUDOCODE.md) · [Configuration](docs/CONFIGURATION.md) | Workload, feasibility, energy, admission, routing, and cleanup |
| [Experiment design](docs/EXPERIMENTS.md) · [Validation](docs/VALIDATION.md) | Conditions, matched inputs, measurements, and tests |
| [Simulator](simulator/README.md) · [Ten-seed study](study/README.md) · [Slurm](study/docs/SLURM.md) | Production plans and batch execution |
| [Data sources](DATA_SOURCES.md) · [Trace extraction](trace_extraction/README.md) | Data coverage, upstream terms, and optional GPU extraction |
| [Citation](CITATION.cff) | Cite the accompanying paper and record the release or commit used. |

The public data include per-run results for every planned cell, plus request and resource records for the 301 study cells and 126 additional Figure 2 cells. For the 825 baseline cells, use the per-run tables or rerun individual cells to generate detailed records. The exact plans determine the seeds and workloads for each comparison.
