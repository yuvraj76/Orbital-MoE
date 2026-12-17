# Simulation model and policy definitions

This document defines the computation, communication, execution, and provider-selection models implemented by the simulator. Exact experiment settings and seeds are in `simulator/design/PLAN.json` and the associated configurations.

## Work, memory and traffic

A represented expert call costs 352,321,536 FLOPs per token. Common computation costs 84,246,528 FLOPs per token/layer. For a decode group, common work additionally includes `16,384 * max(1, context_start_tokens)` FLOPs per token/layer and, at layer 31, `262,144,000` FLOPs per token for the vocabulary term. Prefill uses the recorded group token count. Service duration is modeled FLOPs divided by a node's FLOP/s. These constants are in `simulator/core/fedmoe/engine.py`, functions `common_workload_flops` and `expert_workload_flops`.

Common work is an aggregate cost model. It has no separate context-dependent prefill-attention term, and it charges the final vocabulary term before that layer's expert execution. The join is a synchronization event without a separately timed numerical combination kernel. These choices define simulated timing boundaries rather than a hardware operator schedule.

The fixed bank represents 32 layers and Top-2 expert identities. Every prefill group and every one-token decode group traverses all 32 layers. Prefill groups contain up to 32 prompt tokens and use one dominant observed Top-2 pair per layer. Their full token counts scale work and traffic, while token-specific routing diversity within a prefill group is approximated. Decode preserves the recorded pair for each token/layer.

In this trace format, `decode_tokens` counts cached forward passes after prefill. Prefill produces the first next-token prediction; each recorded decode pass then processes one predicted token. `generated_token_ids` records the tokens fed into those passes. The 16/64/128 budgets therefore define replay work, rather than an end-user emitted-token latency boundary: emitting N tokens ordinarily requires prefill and N−1 cached passes, while these traces include N cached passes. Completion latency covers all prescribed replay stages. Hardware inference and output delivery are outside this timing model.

Input and return payloads are each 8,192 bytes per represented token. KV is reserved at the source for prompt plus planned decode tokens at 131,072 bytes/context token. Each satellite has 8 GiB memory, 3,211,272,192 bytes of common weights and 176,160,768 bytes per resident expert allocation. The resident allocation is a model parameter, not a derived packed checkpoint footprint. Weights are statically resident; weight download and migration are outside the execution model.

One expert replica of each of the 256 layer/expert identities is present per provider, balanced across its satellites. Static placement and resources are drawn before any policy run and matched within the input seed. The six-plane topology has rings within planes and links between corresponding satellites in neighboring planes, with wraparound. Each provider owns two adjacent planes. Services use physically incident provider boundaries; arbitrary non-neighbor transit is not evaluated.

## Execution procedure

The nominal arrival window is 18,090 simulated seconds, and each request has a 250-second deadline. The engine drains work through the final horizon and checks terminal outcomes and resource release. A request completes only when every prescribed stage finishes by its deadline. Failed requests retain their consumed computation, communication, and energy costs.

1. Check source static model memory, active KV and the incoming KV allocation. Reject insufficient memory; otherwise reserve KV. Execute common computation at the source before each represented expert stage.
2. For each expert and queried ingress, the provider selects its private expert replica, preferring predicted compute-energy feasibility and then estimated return time. Paths minimize serialization plus propagation; availability estimates add the observed current link/compute queues.
3. Combine the two branch offers into ordered provider pairs. Both branches may use the same provider. Advisory feasibility requires both branch flags and a latest return estimate within the request deadline. For MPO, route/radio readiness is part of the flag. An advisory flag does not reserve future link slots or guarantee later stages.
4. MPO orders feasible canonical provider pairs by latest return, summed return and deterministic ties. Foreign admissions revalidate the serving provider's conditions and reserve compute work. If one branch's admission is rejected, refund unstarted provisional reservations before trying another pair. An available all-local pair is a final fallback through the physical FIFO checks; rejected foreign work does not bypass admission.
5. All policies use the same nonpreemptive FIFO physical execution, including wait/recheck at an energy-blocked head. Once physically eligible, protected foreign compute remains subject to the extra donor veto. Both outputs must join before advancing. A failed request cancels queued work and releases unstarted reservations; started work remains charged. Release request KV once outstanding work has ended.

An energy-blocked FIFO head retries after at most one second (`battery.recheck_s` in the bundled configurations). A request deadline, sunlight boundary, or known active-load completion can trigger an earlier retry. Activity completion also wakes affected servers, and cancellation of a queued head wakes its successor. This discrete retry model does not solve for the exact continuous instant when sufficient energy becomes available.

The shared scheduler does not prioritize home jobs. An energy-blocked foreign head can delay later home work. Local-service protection is an admission mechanism, not a universal no-harm guarantee.

## Policy selection

- **Local-only:** required experts remain within the request-origin provider.
- **Local-first:** query remote providers only when the local pair is predicted infeasible. Prefer feasible pairs if any exist, then minimize the count of compute-energy-infeasible branches, latest and summed return, and deterministic provider ties.
- **Eager:** consider home and remote offers at every stage; minimize predicted compute-energy-infeasible branches, then latest/summed return and ties. Its estimates use computation-energy feasibility and queued return timing.
- **Random:** uniformly sample unique feasible ordered provider-ID pairs, with one canonical gateway combination per pair. If no feasible pair exists, use the documented deterministic fallback.
- **Protected MPO:** query peers when the local pair is infeasible or another home request is active and the observed home-arrival rate exceeds one request/min over the preceding 250 s. This window uses only already-observed arrivals with a fixed 250-s denominator, including startup. One ingress per peer/expert bounds fresh discovery to four queries per dispatch attempt in the three-provider Top-2 configuration. The provider uses private route/radio readiness and extra local-service admission protection.
- **MPO-NoProtection:** the `mpo_no_protection_wait` arm has the same discovery, requester gate, ranking and readiness as Protected MPO. It removes the extra quota/outstanding-work cap, home-backlog veto and extra energy margin, retaining ordinary physical energy feasibility and FIFO waiting.

The nominal protected allowance refills at 1% of the provider's physical aggregate FLOP/s, with a two-second burst/outstanding-work cap. The host home-compute backlog limit is 0.5 s and extra battery headroom is 5% of capacity. Removal of these controls does not provide free compute, memory or energy.

## Information and delay assumptions

Providers keep expert replicas, internal paths, queues and batteries private. They return compact offers with estimates, readiness and opaque identifiers. Requesters observe their own state and incident boundary availability, including whether a boundary head is blocked. Providers know their own deterministic solar evolution for predictions. No future arrivals enter policy selection. Runtime objects implement role boundaries, not adversarial security sandboxes.

Nominal quotes use fresh, model-based estimates with zero simulated coordination delay. They are advisory: later arrivals, shared-resource contention, and energy waits can change actual completion times. The 20/50 ms sensitivity imposes an aggregate delay before each stage, including local stages, and reevaluates fresh offers afterward. It is not a stale-cache, packet-network or measured control-energy experiment. The four-query bound is per dispatch attempt, not per complete request or arbitrary provider count.

## Experiment and measurement scope

The fixed plan has 714 six-policy core cells, 99 supporting cells and 12 delay cells. The five ten-seed settings are A2, A6, B90, C0.20 and D+0.10. The 119 named condition/seed inputs include 110 distinct realized resource/arrival signatures because several nominal anchor cases coincide. Counts of those anchors must not be treated as extra independent replications.

Production uses compact evidence: request outcomes, resource tables, diagnostics, and represented decode boundaries are retained, while high-volume event streams are summarized. Full-event mode is available for the qualification comparisons. Reports identify which evidence is present and do not reconstruct omitted event streams.

The simulation replays expert identities and costs. It does not numerically evaluate the model, generate text, measure output quality, or model tokenization, sampling, or end-user output delivery. Fixed topology, analytical resource rates, and the stated provider-information assumptions define the scope of the results. Simulated group joins should be reported with their observed coverage and failure censoring, rather than labeled hardware time to first token.
