# Validation

The simulator checks inputs, execution, and outputs at separate boundaries. These checks establish the behavior of the implementation on declared inputs; they do not establish hardware calibration or guarantee correctness for every possible configuration.

## Source and input identity

The source manifest binds the executable files, tests, documentation, plan, and fixed data. Qualification verifies that binding and records the Python runtime. Production cells require a matching qualification receipt.

Input preparation regenerates placement, physical resources, arrivals, and request identities for the chosen seed and compares them with the fixed references. It verifies the trace hash, provider membership, token counts, planned stage totals, and full arrival stream. Qualification prefixes are distinct from production cells.

## Stage coverage and timing

The trace parser verifies all 32 layers of every represented group, exactly two selected experts per layer, contiguous decode groups, and valid token/payload accounting. Each executed stage records common computation, both expert branches, and their join.

The timing observer requires contiguous stage progression and checks layer, group, phase, expert identities, branch finishes, and deadlines. A request marked complete must reach every planned stage. Missing or duplicate stages, false completion, and inconsistent terminal records are rejected.

An independent parser reconstructs represented timing boundaries from full transaction records. The tests compare it with compact timing output and exercise failed prefixes and altered records. Simulated group joins remain distinct from token sampling or end-user delivery.

## Physical execution and provider behavior

Analytical and integration tests cover:

- FIFO service and nonpreemption, including queue changes after cancellation;
- compute/link serialization and propagation;
- battery reserve, solar recovery, active power, and consumed energy;
- deadline handling, cancellation, and cleanup of KV and provisional reservations;
- Top-2 synchronization and progression to the next stage;
- provider-local information boundaries, query limits, admission, and protection;
- fixed per-stage coordination delay and full/compact outcome agreement.

Protection tests check the declared admission mechanism. They do not establish a universal guarantee that a provider's own requests always complete.

## Output reconciliation

Before accepting a cell, the runner checks the complete simulated drain horizon, terminal request coverage, and resource cleanup. It independently reconciles request outcomes with provider, node, link, timing, and cost summaries. An accepted receipt binds every retained artifact to the source, plan, task, runtime, and input.

The report checks those bindings again. A changed artifact, incomplete stream, inconsistent count, false success, or invalid numerical record prevents acceptance. Only fully verified tasks contribute to the complete result set. Timeouts and interrupted attempts remain visible and can be retried selectively.

Compact mode retains request outcomes, resource tables, diagnostics, and decode boundaries while summarizing high-volume event streams. Its validation does not claim to replay individual rows that were not retained.

## Study and reference-result checks

The ten-seed study has its own source, plan, and runtime qualification. Its checks regenerate the 69 study input sets, verify the exact 301-cell task grid, compare 11 profiles in full and compact modes, and run the pressure probe. The simulator test suite also runs during study qualification.

The study report checks every accepted study cell and the supplied reference-result catalog. Recorded source and plan identities, table hashes, task metadata, and the nominal-bandwidth equivalence remain explicit. The complete matched export requires all 301 study cells, all 580 target cells, reconciled provider counts, and exactly seeds 101–110 in every comparison. Qualification does not itself establish that these production cells have completed. See [study validation](../study/docs/VALIDATION.md) for the detailed acceptance criteria.

## Running the checks

On Linux, qualify the ten-seed study from the repository root:

```bash
python3 -B verify_package.py
python3 -B study/study_run.py qualify --run ../orbital_moe_study --local
```

To qualify the broader simulator plan separately, run these commands from `simulator/`:

```bash
python3 -B -m unittest discover -s tests -v
python3 -B run.py qualify --run ../../orbital_moe_run --local
```

The first command runs the unit and integration tests. The second also verifies the complete source/runtime binding, regenerates the 119 input references, and executes the 17 full/compact qualification profiles. Use allocated execution for these workloads on a shared cluster.

Read the produced `QUALIFIED.json` and associated evidence for actual results. Qualification checks the runtime and implementation; completing the scientific plan separately requires every planned cell to pass the production report.
