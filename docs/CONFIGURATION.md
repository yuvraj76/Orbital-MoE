# Configuration and supported workflows

The packaged reproduction uses fixed scientific inputs and explicit experiment plans. Runtime settings choose where and how a planned cell executes. Changing a scheduler resource request does not change the simulation's physical parameters, arrival stream, policy, or deadline.

## Find the authoritative settings

| Setting | Authoritative source |
| --- | --- |
| Simulator tasks, condition, seed, policy, and treatment | `simulator/design/PLAN.json` and `simulator/design/EXPERIMENT_GRID.csv` |
| Study tasks and matched ten-seed coverage | `study/design/PLAN.json`, `study/design/EXPERIMENT_GRID.csv`, and [study coverage](../study/docs/EXPERIMENTS.md) |
| Realized placement, resources, arrivals, and request identities | Each task's expected input binding and its fixed input files under the corresponding `design/reference_inputs/` directory |
| Physical and model parameters | The `config.json` for the task's input set |
| Routing templates | `simulator/data/mixtral_traces.jsonl` |
| Reported metrics and acceptance checks | [Experiment definitions](EXPERIMENTS.md) and [validation](VALIDATION.md) |
| Output location and task selection | `--run` and `--index` on the applicable runner |
| Interpreter and scheduler resources | `--python` and the [Slurm options](../study/docs/SLURM.md#scheduler-settings) |

The exact task fields select the seed, rate, policy, and treatment. Broad seed, rate, or policy lists in a configuration template do not expand the task plan. Select an existing task by its index; the reproduction runners do not expose arbitrary `--seed` or `--rate` overrides.

The simulator plan has 825 cells and 119 matched input sets. The study plan has 301 cells and 69 input sets. The study report combines those 301 outputs with 279 selected reference cells to form its 580-cell matched subset. The separate [paper workflow](../paper/README.md) identifies paper artifacts and any additional paper-specific simulation cohorts. These scopes are distinct.

## Nominal physical and model settings

The table below describes the nominal input `simulator/design/reference_inputs/A2_s101/config.json`. Other conditions apply the changes specified in their own input configuration and plan. Read the selected task's files rather than assuming every condition uses the nominal values.

| Component | Nominal setting | Configuration key |
| --- | --- | --- |
| Topology | 6 planes × 11 satellites; 66 satellites | `topology.num_planes`, `topology.satellites_per_plane` |
| Providers | 3 providers; two adjacent planes per provider | `providers.count`, `topology.provider_by_plane` |
| Intra-plane link bandwidth | 800–1200 Mbit/s | `topology.intra_plane_bandwidth_mbps` |
| Inter-plane link bandwidth | 400–600 Mbit/s | `topology.inter_plane_bandwidth_mbps` |
| Link propagation | 3 ms | `topology.propagation_s` |
| Compute | 80 GFLOP/s nominal, with 0.8–1.2 heterogeneity multipliers | `compute.nominal_gflops`, `compute.heterogeneity` |
| Active compute power | 160 W | `compute.active_power_w` |
| Memory | 8 GiB per satellite | `memory.capacity_bytes` |
| KV-cache accounting | 131072 bytes per context token | `memory.kv_bytes_per_context_token` |
| MoE trace | 32 layers, 8 experts per layer, Top-2 routing | `model.layers`, `model.experts_per_layer`, `model.top_k` |
| Expert weight storage | 4 bits per weight | `model.expert_weight_storage_bits` |
| Resident allocation per expert replica | 176160768 bytes | `model.expert_weight_bytes` |
| Battery capacity | 80–120 Wh | `battery.capacity_wh` |
| Initial state of charge | 35–55% | `battery.initial_soc` |
| Physical battery reserve | 20% of capacity | `battery.reserve_fraction` |
| Solar input | 10–20 W outside eclipse | `battery.solar_power_w` |
| Background / transmit / receive power | 8 / 10 / 6 W | `battery.background_power_w`, `battery.tx_power_w`, `battery.rx_power_w` |
| Orbit and eclipse | 6030 s; eclipse fraction 0.36 | `battery.orbit_period_s`, `battery.eclipse_fraction` |
| Arrival horizon | 18090 s, or three modeled orbits | `experiment.arrival_horizon_s` |
| Request deadline | 250 s after arrival | `experiment.deadline_s` |

The weight-storage field states the assumed quantization. Resident memory is accounted for separately using `expert_weight_bytes`; the simulator does not derive this allocation from a packed model checkpoint or resize it automatically from the bit width.

Scenario families vary total demand, P0's share of demand, P0's initial energy, or ISL bandwidth. The bandwidth sweep uses 60% of demand at P0. The defined study sweep uses 0.25×, 0.50×, 0.75×, 1.00×, 1.50×, and 2.00× nominal bandwidth. Consult the [experiment tables](EXPERIMENTS.md) and the task's configuration for the exact scenario; a case label alone is not a substitute for its input binding.

## MPO settings and parameter coupling

The configuration column below uses the field paths within the policy settings block. The packaged JSON files group the parameters under `quota` and `information`.

| Behavior | Packaged setting | Source |
| --- | --- | --- |
| Demand observation window | `cfg.deadline_s`; 250 s in the nominal configuration | `simulator/core/demand_policy/policy.py` |
| High-demand threshold | Strictly greater than 1 request/min | `HIGH_LOAD_HOME_RPM = 1.0` in that module |
| Foreign compute allowance | 1% of provider compute capacity | `quota.foreign_compute_fraction` |
| Allowance burst window | 2 s | `quota.burst_window_s` |
| Local-backlog limit | 0.5 s | `quota.local_backlog_limit_s` |
| Additional foreign-service energy margin | 5% of battery capacity above the common physical reserve | `quota.foreign_energy_guard_fraction` |
| Control message size for accounting | 128 bytes | `information.control_message_bytes` |
| Offer lifetime | 5 s | `information.quote_ttl_s` |
| Nominal aggregate coordination delay | 0 s | Plan treatment and nominal control-delay settings |

The demand gate permits remote discovery when the current local pair is infeasible, or when another home request is active and the recently observed home arrival rate exceeds 1 request/min. It reads owner-local demand. The observation window is taken directly from the configured deadline; it is not an independently adjustable window. The threshold is a module constant, not a JSON or command-line parameter.

With the packaged three providers and Top-2 routing, the bounded discovery path requests at most four fresh remote offers per dispatch: one offer for each selected expert from each of the two peer providers. It retains one ingress choice per peer/expert for this path. The demand overlay accepts two or three providers with Top-2 routing; the packaged experiment plans use three. This does not establish support or validation for arbitrary provider counts or larger constellations.

Protected MPO applies its foreign-service restrictions in addition to the physical energy floor. MPO-NoProtection removes those extra protections while retaining common physical feasibility and FIFO energy-recovery waiting. It does not authorize operation below the physical reserve.

The coordination-delay treatments insert 20 or 50 ms before stage evaluation, including local stages, and then evaluate fresh offers. They represent an aggregate delay sensitivity. They do not simulate packet-level control traffic, stale advertisements, or a distributed protocol implementation. Control-message accounting is separate from that treatment. [METHODS.md](../METHODS.md) gives the detailed information and execution assumptions.

## Choose runtime settings safely

For bundled reproduction, keep the source and fixed inputs unchanged. Create the virtual environment and results directory outside the repository, verify the package, and qualify a new run with the intended interpreter:

```bash
python -B verify_package.py
python -B study/study_run.py qualify --run ../orbital-moe-results/study --local
```

After qualification passes, choose a task index from the corresponding grid. The run receipt binds the source, plan, interpreter, and input identities. Use a separate run directory for the simulator plan and for the study plan. Do not move outputs between plans or reuse a qualification record for different source or inputs.

`--local` selects direct execution outside Slurm. The optional launchers select compute allocations and support partition, QoS, account, CPU, memory, wall-time, and concurrency settings. These options affect job scheduling and capacity, not scientific input values. A wall-clock timeout leaves an incomplete cell, which must be retried and verified before reporting. [SLURM.md](../study/docs/SLURM.md) documents the options and recovery process.

## Develop a separate scientific variant

Changing a scientific parameter, policy, trace, or task definition creates a different experiment. Develop it in a separate working copy with a new output directory and explicit source and plan identities. Regenerate matched inputs for every affected condition and seed, define the intended policy comparisons and metrics, and validate the new design before qualification and full execution.

The bundled plan builders reproduce the defined plans; they are not a general parameter-sweep interface. The package's manifests are integrity checks. Do not remove verification, copy a passing qualification record, or reseal a changed input merely to make it appear equivalent to the packaged experiment. A valid new experiment needs its own inputs, plan, checks, and provenance.

The retained 72-template trace bank fixes routing and represents prefill groups with a dominant Top-2 pair per layer. It supports execution and resource-use studies under those traces. It does not evaluate new routing decisions, model-output quality, arbitrary model architectures, or measured hardware inference speed. The [trace extraction guide](../trace_extraction/README.md) describes the separate workflow for creating a new routing bank.
