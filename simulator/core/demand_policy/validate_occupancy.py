"""Reconcile requester decisions with independently recorded terminal lifetimes."""

from collections import defaultdict
import math


def validate_occupancy(diagnostic, records):
    """Check private occupancy at every arrival and retained last gate.

    At exact simultaneous timestamps the terminal table does not record event
    order. Bounds then allow only the other lifetimes touching that timestamp.
    An ongoing request strictly inside its lifespan must always count.
    """
    gate_rows = diagnostic["owner_gate"]["by_request"]
    if len(gate_rows) != len(records) or set(records) != {r["request_id"] for r in gate_rows}:
        raise ValueError("Occupancy audit: request identities differ")
    lifetimes = defaultdict(list)
    for rid, record in records.items():
        start, end = record["arrival_s"], record["completion_s"]
        if start is None or end is None or not all(math.isfinite(t) for t in (start, end)) or end < start:
            raise ValueError(f"Occupancy audit: invalid lifetime for {rid}")
        lifetimes[record["home_provider"]].append((rid, start, end))

    summary = {"request_count": len(records), "arrival_checks": 0, "last_gate_checks": 0,
               "exact_checks": 0, "checks_with_timestamp_ties": 0}
    for row in gate_rows:
        rid, owner = row["request_id"], row["home_provider"]
        record = records[rid]
        if row["status"] != record["status"] or owner != record["home_provider"]:
            raise ValueError(f"Occupancy audit: status or home provider differs for {rid}")
        events = [("arrival", record["arrival_s"], row["other_active_at_arrival"])]
        last = row["last_gate"]
        if last is not None:
            events.append(("last_gate", last["time_s"], last["other_active_home_requests"]))
        for label, t, count in events:
            if type(count) is not int or not record["arrival_s"] <= t <= record["completion_s"]:
                raise ValueError(f"Occupancy audit: invalid {label} time or count for {rid}")
            # A direct scan is independent of the running-counter implementation.
            # The fixed diagnostic has at most 613 requests per case.
            certain = possible = 0
            for other, start, end in lifetimes[owner]:
                if other != rid:
                    certain += start < t < end
                    possible += start <= t <= end
            if not certain <= count <= possible:
                raise ValueError(f"Occupancy audit: {label} {rid} recorded {count}, "
                                 f"terminal lifetimes require [{certain}, {possible}]")
            summary[label + "_checks"] += 1
            summary["exact_checks" if certain == possible else "checks_with_timestamp_ties"] += 1
    return summary
