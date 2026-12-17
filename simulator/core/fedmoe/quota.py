"""Provider-local foreign-work admission budget.

The budget is expressed in FLOPs.  It is an operator-chosen token bucket,
not a claim that provisioned compute is continuously available.  Pending
reservations are bounded separately so a backlog cannot accumulate merely
because tokens replenish while accepted work waits for a link or battery.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .common import require


DEFAULT_QUOTA = {
    "foreign_compute_fraction": 0.01,
    "burst_window_s": 2.0,
    "local_backlog_limit_s": 0.5,
    "foreign_energy_guard_fraction": 0.05,
}
DEFAULT_INFORMATION = {
    "cache_refresh_s": 0.0,
    "quote_ttl_s": 5.0,
    "control_round_trip_s": 0.0,
    "control_message_bytes": 128,
}


@dataclass
class WorkReservation:
    workload_flops: float
    started: bool = False


class ForeignWorkBudget:
    """A token bucket and a bound on total reserved foreign compute work.

    The bucket starts full and refills at ``fraction * provisioned_flops_s``.
    Both its burst capacity and its outstanding-work bound equal the refill
    rate times ``burst_window_s``.  Unstarted cancellation refunds the charge;
    started work is never refunded, including after its request fails.
    """

    def __init__(self, provisioned_flops_s: float, fraction: float, burst_window_s: float):
        require(math.isfinite(provisioned_flops_s) and provisioned_flops_s > 0, "Invalid provider compute capacity")
        require(math.isfinite(fraction) and 0 <= fraction <= 1, "Invalid foreign-work fraction")
        require(math.isfinite(burst_window_s) and burst_window_s > 0, "Invalid quota burst window")
        self.refill_flops_s = provisioned_flops_s * fraction
        self.capacity_flops = self.refill_flops_s * burst_window_s
        self.tokens_flops = self.capacity_flops
        self.last_time_s = 0.0
        self.reservations: dict[str, WorkReservation] = {}
        self.outstanding_flops = 0.0
        self.peak_outstanding_flops = 0.0
        self.executed_charge_flops = 0.0
        self.refunded_flops = 0.0

    @property
    def tolerance(self) -> float:
        return max(1e-7, self.capacity_flops * 1e-12)

    def advance(self, now_s: float) -> None:
        require(math.isfinite(now_s) and now_s + 1e-10 >= self.last_time_s, "Quota time moved backwards")
        self.tokens_flops = min(self.capacity_flops, self.tokens_flops + max(0.0, now_s - self.last_time_s) * self.refill_flops_s)
        self.last_time_s = max(self.last_time_s, now_s)

    def reserve(self, reservation_id: str, workload_flops: float, now_s: float) -> str | None:
        """Return a rejection reason, or None after an atomic reservation."""
        self.advance(now_s)
        require(reservation_id not in self.reservations, "Duplicate foreign-work reservation")
        require(math.isfinite(workload_flops) and workload_flops > 0, "Invalid reserved workload")
        if self.tokens_flops + self.tolerance < workload_flops:
            return "quota_tokens"
        if self.outstanding_flops + workload_flops > self.capacity_flops + self.tolerance:
            return "quota_outstanding"
        self.tokens_flops = max(0.0, self.tokens_flops - workload_flops)
        self.outstanding_flops += workload_flops
        self.reservations[reservation_id] = WorkReservation(workload_flops)
        self.peak_outstanding_flops = max(self.peak_outstanding_flops, self.outstanding_flops)
        self.check()
        return None

    def start(self, reservation_id: str) -> None:
        require(reservation_id in self.reservations, "Foreign compute started without reservation")
        reservation = self.reservations[reservation_id]
        require(not reservation.started, "Foreign reservation started twice")
        reservation.started = True
        self.executed_charge_flops += reservation.workload_flops

    def release(self, reservation_id: str, now_s: float, *, cancel: bool) -> bool:
        """Release a terminal reservation, or cancel one that has not started.

        A failed request does not stop active nonpreemptive compute.  Therefore
        cancel=True leaves a started reservation held until compute completes.
        Returns True only when an existing reservation was actually released.
        """
        self.advance(now_s)
        reservation = self.reservations.get(reservation_id)
        if reservation is None or (cancel and reservation.started):
            return False
        self.reservations.pop(reservation_id)
        self.outstanding_flops -= reservation.workload_flops
        if not reservation.started:
            self.tokens_flops = min(self.capacity_flops, self.tokens_flops + reservation.workload_flops)
            self.refunded_flops += reservation.workload_flops
        if abs(self.outstanding_flops) <= self.tolerance:
            self.outstanding_flops = 0.0
        self.check()
        return True

    def check(self) -> None:
        require(-self.tolerance <= self.tokens_flops <= self.capacity_flops + self.tolerance, "Quota tokens outside bounds")
        require(-self.tolerance <= self.outstanding_flops <= self.capacity_flops + self.tolerance, "Quota outstanding work outside bounds")
        actual = sum(item.workload_flops for item in self.reservations.values())
        require(abs(actual - self.outstanding_flops) <= max(self.tolerance, abs(actual) * 1e-12), "Quota reservation accounting mismatch")

    def summary(self) -> dict[str, float | int]:
        return {
            "refill_flops_s": self.refill_flops_s,
            "burst_capacity_flops": self.capacity_flops,
            "outstanding_limit_flops": self.capacity_flops,
            "remaining_tokens_flops": self.tokens_flops,
            "outstanding_flops": self.outstanding_flops,
            "outstanding_reservation_count": len(self.reservations),
            "peak_outstanding_flops": self.peak_outstanding_flops,
            "started_work_charge_flops": self.executed_charge_flops,
            "unstarted_work_refunded_flops": self.refunded_flops,
        }
