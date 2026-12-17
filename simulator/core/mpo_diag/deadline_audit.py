"""Independent, strict request-deadline checks for the diagnostic add-on.

This is a supplementary lifecycle audit, not a replacement for the simulator's
full/compact validator. Its semantic cutoff is authored here rather than
imported from the simulator. General reconstruction tolerances must never extend
the accepted request deadline.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


DEADLINE_TOLERANCE_S = 1e-10


def effective_deadline(deadline_s: float) -> float:
    """The specified binary64 cutoff, including exactly one semantic tolerance."""
    return deadline_s + DEADLINE_TOLERANCE_S


def _number(row: Mapping[str, Any], name: str, context: str) -> float:
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{context}: missing or invalid {name}") from exc
    if not math.isfinite(value):
        raise RuntimeError(f"{context}: nonfinite {name}")
    return value


def audit_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit all terminal rows, raising on the first violated requirement.

    Terminal rows may be emitted in completion order. Monotonicity means that
    each request terminates no earlier than its arrival; it does not require
    arrivals or request IDs to be ordered in the output stream.

    Deadline comparisons use no ULP allowance and no reconstruction tolerance.
    The optional latency-field reconstruction permits four ULPs to accommodate
    a separate subtraction/serialization path, exclusively for that field.
    """
    seen: set[int] = set()
    counts = {"completed": 0, "failed": 0}
    expirations = 0
    maximum_lateness = -math.inf
    for row in rows:
        try:
            request_id = int(str(row["request_id"]))
        except (KeyError, ValueError) as exc:
            raise RuntimeError("Invalid request_id in deadline audit") from exc
        context = f"request {request_id}"
        if request_id < 0 or request_id in seen:
            raise RuntimeError(f"{context}: negative or duplicate request ID")
        seen.add(request_id)
        arrival = _number(row, "arrival_s", context)
        deadline = _number(row, "deadline_s", context)
        terminal = _number(row, "completion_s", context)
        if arrival < 0 or deadline < arrival or terminal < arrival:
            raise RuntimeError(f"{context}: nonmonotone request lifecycle")
        cutoff = effective_deadline(deadline)
        if terminal > cutoff:
            raise RuntimeError(
                f"{context}: terminal {terminal:.17g} exceeds exact effective "
                f"deadline {cutoff:.17g} (nominal {deadline:.17g})"
            )
        status = str(row.get("status", ""))
        if status not in counts:
            raise RuntimeError(f"{context}: nonterminal or unknown status {status!r}")
        reason = str(row.get("failure_reason", ""))
        if status == "completed" and reason:
            raise RuntimeError(f"{context}: completed request has a failure reason")
        if status == "failed" and not reason:
            raise RuntimeError(f"{context}: failed request lacks a failure reason")
        if reason == "request_deadline":
            if status != "failed" or terminal != cutoff:
                raise RuntimeError(
                    f"{context}: deadline expiration must equal effective cutoff "
                    f"{cutoff:.17g}, observed {terminal:.17g}; no extra tolerance allowed"
                )
            expirations += 1
        if "latency_s" in row:
            latency = _number(row, "latency_s", context)
            reconstructed = terminal - arrival
            arithmetic_allowance = 4 * max(math.ulp(reconstructed), math.ulp(latency))
            if latency < 0 or abs(latency - reconstructed) > arithmetic_allowance:
                raise RuntimeError(f"{context}: latency is inconsistent with terminal minus arrival")
        if "stages_completed" in row and "stages_total" in row:
            try:
                completed = int(str(row["stages_completed"]))
                total = int(str(row["stages_total"]))
            except ValueError as exc:
                raise RuntimeError(f"{context}: nonintegral stage counts") from exc
            if not 0 <= completed <= total or total <= 0:
                raise RuntimeError(f"{context}: invalid stage counts")
            if status == "completed" and completed != total:
                raise RuntimeError(f"{context}: successful request did not finish all stages")
        counts[status] += 1
        maximum_lateness = max(maximum_lateness, terminal - deadline)
    if seen and seen != set(range(len(seen))):
        raise RuntimeError("Request IDs must be contiguous from zero in the complete request table")
    return {
        "schema": "mpo_diagnostic_independent_deadline_audit_v1",
        "status": "PASS",
        "request_count": len(seen),
        **counts,
        "deadline_expirations": expirations,
        "deadline_tolerance_s": DEADLINE_TOLERANCE_S,
        "deadline_comparison_additional_allowance_s": 0.0,
        "maximum_terminal_minus_nominal_deadline_s": maximum_lateness if seen else 0.0,
        "scope": "Terminal request lifecycle only; operation admission and intermediate events require separate checks.",
    }


def audit_requests(path: str | Path) -> dict[str, Any]:
    """Strictly audit one complete requests.csv or requests.csv.gz table."""
    source = Path(path)
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8", newline="") as stream:
        result = audit_rows(csv.DictReader(stream))
    result["source"] = str(source)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit_requests(args.requests)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
