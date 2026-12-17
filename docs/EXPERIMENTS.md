# Experiment design and measurements

## Simulator plan

`simulator/design/PLAN.json` is the authoritative task specification. `EXPERIMENT_GRID.csv` gives its tabular form. Each task identifies one condition, seed, policy, and treatment, with hashes for the required inputs and request identities.

| Component | Coverage | Cells |
| --- | --- | ---: |
| Core policy comparison | Six policies on 119 matched condition/seed inputs | 714 |
| Demand-gate control | Route-aware Local-first at A2 and B90, seeds 101–110 | 20 |
| Admission/ranking controls | Seven allowance/ranking treatments at B90, seeds 101–110 | 70 |
| Route-readiness control | Route-aware Eager at B90, C0.20, and D+0.10, seeds 104–106 | 9 |
| Coordination delay | Protected MPO at B90 and D+0.10, 20/50 ms, seeds 101–103 | 12 |
| **Total** | Full planned arrival streams | **825** |

The core inputs cover 28 conditions: A2, A6, B90, C0.20, and D+0.10 use seeds 101–110; the remaining 23 conditions use 101–103. The exact mapping in the plan takes precedence over default seed lists in a configuration template.

| Condition family | Varied quantity |
| --- | --- |
| A | Total request arrival rate with balanced provider demand |
| B | Share of requests originating at P0, with fixed total arrival rate |
| C | P0's initial usable energy above reserve |
| D and D+ | ISL bandwidth scale with 60% of demand at P0 |

Within a condition and seed, policies receive matching requests, expert templates, placement, physical resources, and provider membership. Some nominal anchor cases share the same realized input; they do not supply independent replications merely by appearing under different labels.

## Ten-seed study

`study/design/PLAN.json` specifies 301 full-stream cells across 69 input sets. The plan covers 210 bandwidth cells, 42 low-load cells, 28 coordination-delay cells, and 21 Route-aware Eager control cells. These execute the same physical model and policy definitions as the simulator plan.

The study report combines those 301 verified outputs with 279 selected reference cells to form 580 matched condition/seed/treatment cells. Every reported comparison contains seeds 101–110. The selected cells cover six bandwidth settings, low load, two coordination-delay settings at two conditions, the readiness control, and its zero-delay comparison policies. [The study coverage map](../study/docs/EXPERIMENTS.md) gives the exact assignments and statistical summaries.

`study/reference_results/` provides scientific tables and a catalog of their recorded source, plan, task, and file identities. Its completed 825-cell and 126-cell cohorts provide the reference observations selected for reporting. The 301 study outcomes are generated in the chosen run directory and enter the matched export only after verification. The 580-cell subset is distinct from the broader project evidence, whose seed coverage is specified by its plans.

For reproduction from retained study records, `paper/reproduce_study.py` checks the bundled 301-cell request and resource tables and reconstructs the 580-cell export using the identified reference observations. This is a separate workflow from executing new study cells. Its output records the original study provenance and the checks performed; it does not certify a fresh simulation campaign.

## Additional Figure 2 replay

`paper/figure2_plan.json` specifies the 126 additional Figure 2 cells: six policies at B45, B60, and B75 for seeds 104–110. The other 174 Figure 2 observations are in the 825-cell simulator plan. The replay adapter uses the shared simulator and policy code with 21 preserved configuration and arrival-stream pairs. It verifies regenerated input identities and compares each completed cell with its retained service and cost results.

`paper/replay_figure2.py` supports either a labeled request-prefix probe or a full arrival-stream cell. A prefix does not count as a completed scientific cell. See [the paper workflow](../paper/README.md) for commands and evidence scope.

## Completion and provider attribution

An offered request belongs to its request-origin provider. Experts may execute at other providers, but that request's completion is still attributed to its origin. Overall completion divides completed requests by all offered requests. Provider-own completion uses that provider's offered requests as its denominator.

Successful requests finish every prescribed stage before the request deadline. Failures retain their reason, reached stage count, and consumed resource costs. A completed expert branch alone does not establish request completion.

## Costs and timing

- **Success latency:** arrival-to-completion time among the policy's successful requests. Per-policy latency and latency on common successful request IDs answer different questions.
- **Dynamic energy:** compute, transmit, and receive energy, including work spent on requests that fail. Energy per completion divides the specified accumulated energy by completed requests.
- **Data traffic:** actual modeled serialized bytes and byte-hops. Boundary traffic counts transfers across provider boundaries.
- **Control traffic:** an analytical message-volume estimate. It is not a packet simulation or a measurement of control-radio energy.
- **Represented decode timing:** final-layer join times for one-token decode groups, including observed prefixes of requests that later fail. Missing boundaries remain missing, with coverage and censoring reported explicitly.

The matched input seed is the replication unit. Equal-seed mean completion rates and pooled request counts are distinct summaries. Pointwise intervals do not imply simultaneous coverage across all policy comparisons. A conditional latency decrease can accompany lower completion, so report these measures together.

## Result acceptance

`simulator/report.py` verifies cell receipts and reconstructs measurements from request, timing, and resource records. `study/study_report.py` also validates the reference-result catalog and exact matched reporting grid before assembling ten-seed tables and paired contrasts. Both reports preserve incomplete coverage in `STATUS.json` and identify exact tasks requiring another attempt. Reported sample sizes must match the verified cohort used for each statistic.
