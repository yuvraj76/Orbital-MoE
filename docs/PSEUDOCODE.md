# How a request runs

This pseudocode covers the six main policies in the paper. A stage is one layer of a prefill group or a single decode pass. The trace fixes both expert identities and their order. The policy chooses where to serve them. Each provider has one replica of each expert in this experiment.

## 1. Request and stage execution

```text
On arrival at the source
    Record the arrival for the home provider and mark the request active.
    Set the deadline to the arrival time plus 250 s.
    KV bytes = 131072 × (prompt tokens + planned decode passes).
    If resident weights, active KV and new KV exceed source memory, fail.
    Reserve the new KV at the source.

For each stage while the request is active
    Enqueue common computation at the source and wait for it to finish.
    Apply the configured MPO coordination delay, zero in the main experiment.
    Obtain local offers for both experts.
    If the policy requests peer offers, add them to the respective expert lists.
    If either list is empty, fail.
    Form all ordered pairs with one offer from each list.
    Select a pair, including foreign admission for MPO.
    Discard unused offers. If no pair was selected, fail.
    Start both branches. Each branch proceeds in this order
        Send the input one hop at a time to the chosen replica.
        Enqueue the expert computation and wait for it to finish.
        Return the output along the reverse path.
    Advance only after both outputs reach the source.

Complete the request if all stages finish by the deadline.
On failure or expiry, stop advancing the request and apply the cleanup below.
```

Waiting suspends only the relevant request or branch. Other events continue. The 20 ms and 50 ms sensitivity settings add delay once per stage before offer evaluation, including stages that stay local. Deadline comparisons allow the engine's `1e-10` s numerical tolerance.

## 2. Provider offers and peer discovery

```text
Estimate an offer inside a provider, starting at the source or peer ingress
    For each compatible replica
        Find an internal path minimizing total serialization plus propagation.
        Estimate input arrival over that path, accounting for link queues.
        Estimate compute start from input arrival and compute queue availability.
        Check predicted compute energy over the committed workload.
        Estimate output return over the reverse path, accounting for link queues.
    Prefer compute-energy feasibility, then earliest return, then lowest node ID.
    Keep the chosen replica and internal paths within the provider.
    For MPO, also check radio readiness on the chosen input and return paths.
    For a peer, send a compact estimate with a quote ID and readiness information.
```

Each link's serialization time is `8 × bytes / (Mbit/s × 10⁶)`. Dijkstra's algorithm prefers the smaller predecessor ID for path costs tied within `1e-15` s. Queue estimates include remaining active service and queued live work. The requester adds its own paths and the shared boundary link in both directions to the peer's internal delay. Each side checks its own radio endpoints for MPO. A blocked link head or insufficient predicted transfer energy makes the path unready. Offers reserve no link slots.

An ordered pair is **predicted feasible** if both branch energy checks pass and the later estimated return is within the deadline. MPO includes radio readiness in those checks. This test concerns the current stage. Both experts may use the same provider.

| Policy | When to seek peer offers | Boundary choices per peer and expert |
| --- | --- | --- |
| Local-only | Never | None |
| Local-first | No predicted feasible local pair | All available |
| Eager and Random | Every stage | All available |
| Both MPO policies | No predicted feasible local pair, or high demand with another active home request | One with the earliest predicted arrival at the peer ingress |

MPO counts observed home arrivals in the last 250 s, including the left endpoint. High demand means `60 × count / 250 > 1` request/min, even during startup. Equal ingress arrival times are resolved by gateway ID, ingress ID, link ID, then path. With two peers and two experts the limit is four fresh queries per dispatch attempt.

## 3. Selecting the provider pair

The ordinary pair key, in ascending order, is the number of failed branch energy checks, later return time, sum of return times, first provider ID and second provider ID. An exact tie keeps the first enumerated pair. The canonical key extends the ordinary key with the two branches' concrete choices in order. Each branch contributes its visible target, gateway, ingress, local path and home path to the gateway, using `-1` or an empty path for absent fields.

```text
P = all candidate pairs
F = predicted feasible pairs in P
C = one pair per ordered provider-ID group of F, minimizing the canonical key

Local-only    Take the local pair.
Local-first   Minimize the ordinary key in F, falling back to P if F is empty.
Eager         Minimize the ordinary key in P.
Random        If C is empty, minimize the ordinary key in P.
              Otherwise sort C by ordered provider IDs and draw one uniform index.
Both MPO      Try C in ascending canonical key order using the admission rule below.
```

Random gives each feasible ordered provider pair one entry, regardless of how many boundary combinations it offers. Its separate random generator uses `stable_int_seed` with `federated_random_feasible_fifo`, the environment seed, the common random namespace, the request ID and the stage index. The physical input streams remain unchanged.

## 4. MPO admission and rollback

```text
For each candidate in order
    For each foreign branch in expert order
        Ask its provider to check quote freshness and recompute expected readiness.
        Protected MPO checks home backlog, battery headroom and the work allowance.
        MPO-NoProtection checks compute energy against the common physical floor.
        If accepted, reserve the branch workload under its request, stage and branch ID.
        If rejected, release every provisional reservation for this candidate
            and advance to the next candidate.
    If all required admissions succeed, select this pair and stop.
If none succeeds, use the best all-local pair in P by canonical key, if available.
```

Protected MPO limits unfinished home compute at the target to 0.5 s and requires extra headroom of 5% of battery capacity above the common floor. The provider starts with two seconds of credit at a refill rate of 1% of its aggregate compute rate. Both available credit and outstanding work are capped at two seconds of refill. A reservation deducts credit and increases outstanding work. Canceling unstarted compute restores credit up to the cap. Starting compute commits the charge. Finishing releases outstanding work. MPO-NoProtection tracks the same reservation lifecycle without these limits.

## 5. FIFO service and cleanup

```text
When a compute server or shared physical link is idle
    Remove dead requests from the queue head. Stop if the queue is empty.
    Consider only the first live job.
    If service plus any post-service propagation cannot meet the deadline, fail.
    If compute energy or either radio endpoint is unsafe, leave the job at the head.
        Schedule a retry at the next relevant event or within one second,
        subject to expiry. Stop this service attempt.
    Otherwise, for Protected MPO foreign compute, recheck home backlog and headroom.
        If either protection fails, fail the request.
    Begin nonpreemptive service and account for power.
    At service completion, free the server and advance only a live request.
    For a link, schedule arrival after propagation. The link is already free.

On failure or expiry
    Release unstarted foreign reservations and cancel queued jobs.
    Allow started jobs to finish and count their energy and work.
    Wake an idle server if cancellation exposes a new queue head.

On any terminal outcome
    Release reserved KV when no outstanding jobs remain.
```

The common floor for starting work is the 20% reserve plus a numerical guard of 0.0001 Wh. Idle background consumption can take a node below reserve. A new operation then waits for recovery. Battery forecasts account for solar input, background consumption, the proposed operation and already active loads through their latest finish. The simulator resolves same-time events by event priority and insertion sequence.

## Implementation map

| Operation | Source |
| --- | --- |
| Policy bindings and selection | [Policy installation](../simulator/core/policies.py), [pair rules, dispatch and FIFO service](../simulator/core/fedmoe/engine.py) |
| Paths and private offers | [Network](../simulator/core/fedmoe/environment.py), [provider controllers](../simulator/core/fedmoe/controllers.py) |
| Demand and radio readiness | [Home demand](../simulator/core/demand_policy/policy.py), [route estimates](../simulator/core/route_policy.py) |
| Work allowance and its removal | [Foreign work budget](../simulator/core/fedmoe/quota.py), [MPO-NoProtection](../simulator/core/policy_switch.py) |
| Random seed derivation | [Stable seed helper](../simulator/core/fedmoe/common.py) |
