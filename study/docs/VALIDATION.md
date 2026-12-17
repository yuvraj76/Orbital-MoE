# Study validation

Validation checks the source, inputs, execution, and result assembly at separate boundaries. A completed qualification authorizes a particular source, plan, and Python runtime; accepted production cells must match that binding.

## Qualification

The qualification command performs the following checks:

1. Run the simulator tests and study tests in separate Python processes.
2. Regenerate the fixed experiment design and compare its scientific contents and sealed files.
3. Regenerate all 69 matched input sets and verify their complete arrival streams and input identities.
4. Execute 11 short profiles in full and compact evidence modes: six principal policies, the four case/delay combinations, and the Route-aware Eager control. Compare scientific outputs between the two modes.
5. Execute a nine-request pressure probe that activates discovery and shared FIFO energy-recovery behavior.
6. Recheck the source binding and record the tested runtime and evidence hashes.

Qualification uses short prefixes to test implementation behavior. The scientific cells execute their full arrival streams. A passing qualification records `status: passed`, `expected_tasks: 301`, `verified_inputs: 69`, and `verified_profiles: 11` in `QUALIFIED.json`.

## Cell acceptance

The runner checks the full simulated horizon, terminal request coverage, stage progression, deadline outcomes, and resource cleanup. It reconciles request outcomes with resource, policy, timing, and cost summaries. Each accepted receipt binds the cell to its input, task, source, plan, and runtime. A prefix probe cannot be accepted as a complete scientific cell.

The simulator's physical and stage-level checks are described in [the repository validation guide](../../docs/VALIDATION.md). Compact evidence retains request and aggregate resource outcomes plus represented timing boundaries; it does not retain every causal event row.

## Matched reporting

The allocated report verifies all 301 cell receipts and their retained artifacts. It also checks the supplied reference-result identities and table hashes, the nominal-bandwidth equivalence, and the exact 580-cell reporting grid. Provider and system counts must reconcile, each metric must be finite, and every summary and contrast must contain exactly the ten specified seeds.

The `paper_10seeds/` export is accepted only after these checks pass. Its readiness record identifies source and plan hashes and hashes the exported tables. The portable results archive includes verified retained outputs and the matched tables; keep the full run directory for evidence omitted from that archive.

## Reading status

The status command reads receipt metadata without performing the full allocated report. Use it to inspect expected and unverified indices. Final acceptance requires `STATUS.json` to report:

```json
{
  "status": "COMPLETE",
  "expected_tasks": 301,
  "verified_tasks": 301,
  "paper10_status": "COMPLETE_10_SEEDS",
  "target_matched_cells": 580
}
```

An empty scheduler queue does not establish acceptance. Interrupted or timed-out cells remain unverified, and the retry command selects those cells after tracked jobs finish. Source checks, numerical reconciliation, and qualification establish the tested implementation behavior under the declared model assumptions; simulated timings remain distinct from hardware measurements.
