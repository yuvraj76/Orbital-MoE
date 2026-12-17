"""MPO-NoProtection-Wait provider admission and accounting.

Requester selection and readiness remain identical to Protected MPO.  Provider
work caps, home-backlog admission veto and additional energy margin are disabled.
Physical feasibility at admission, common FIFO energy waiting, accounting,
nonpreemptive service and request deadlines remain enforced.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import MethodType

from fedmoe import controllers, engine, quota
from fedmoe.common import require


NATIVE_SOURCES = {
    "engine": "7d4d626bc1c9ccb4595c2fcb9db20bf54e6e92875e3b7c92fecf6ad337447d64",
    "controllers": "67aeeecac74fd8518e5a46e3864470047f3b480ab8e66402b12251d59d753c8e",
    "quota": "98e779908bd6e317b7b641b2107272ea2b2bd51d72a09776e2f5ae16c7eab629"
}
EFFECTIVE_QUOTA = {
    "foreign_compute_fraction": None,
    "burst_window_s": None,
    "local_backlog_limit_s": None,
    "foreign_energy_guard_fraction": 0.0,
}
ARM = "MPO-NoProtection-Wait"


def verify_native_sources():
    for module in (engine, controllers, quota):
        name = module.__name__.rsplit(".", 1)[-1]
        require(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == NATIVE_SOURCES[name],
                f"Unexpected fedmoe.{name} implementation for MPO-NoProtection")


class UncappedWorkLedger:
    """Reserve and account for real foreign work without a token or backlog limit."""

    def __init__(self):
        self.reservations = {}
        self.outstanding_flops = 0.0
        self.peak_outstanding_flops = 0.0
        self.executed_charge_flops = 0.0
        self.refunded_flops = 0.0
        self.last_time_s = 0.0

    def advance(self, now_s):
        require(math.isfinite(now_s) and now_s + engine.EPS >= self.last_time_s,
                "Foreign-work ledger clock moved backwards")
        self.last_time_s = max(self.last_time_s, now_s)

    def reserve(self, reservation_id, workload_flops, now_s):
        self.advance(now_s)
        require(reservation_id not in self.reservations, "Duplicate foreign-work reservation")
        require(math.isfinite(workload_flops) and workload_flops > 0, "Invalid reserved workload")
        self.reservations[reservation_id] = quota.WorkReservation(workload_flops)
        self.outstanding_flops += workload_flops
        self.peak_outstanding_flops = max(self.peak_outstanding_flops, self.outstanding_flops)
        self.check()
        return None

    # Native start checks the reservation, charges its workload once, and marks it started.
    start = quota.ForeignWorkBudget.start

    def release(self, reservation_id, now_s, *, cancel):
        self.advance(now_s)
        reservation = self.reservations.get(reservation_id)
        if reservation is None or (cancel and reservation.started):
            return False
        self.reservations.pop(reservation_id)
        self.outstanding_flops -= reservation.workload_flops
        if not reservation.started:
            self.refunded_flops += reservation.workload_flops
        self.check()
        return True

    def check(self):
        actual = sum(item.workload_flops for item in self.reservations.values())
        require(math.isfinite(self.outstanding_flops) and self.outstanding_flops >= 0.0 and
                math.isclose(actual, self.outstanding_flops, rel_tol=1e-12, abs_tol=1e-7),
                "Foreign-work reservation accounting mismatch")

    def summary(self):
        return {
            "enforcement": "accounting_only",
            "refill_flops_s": None,
            "burst_capacity_flops": None,
            "outstanding_limit_flops": None,
            "remaining_tokens_flops": None,
            "outstanding_flops": self.outstanding_flops,
            "outstanding_reservation_count": len(self.reservations),
            "peak_outstanding_flops": self.peak_outstanding_flops,
            "started_work_charge_flops": self.executed_charge_flops,
            "unstarted_work_refunded_flops": self.refunded_flops,
        }


def _check_floor(controller, view, node, start, duration, phase):
    # Native common floor is reserve_wh + admission_guard_wh. The same
    # provider-local forecast is used; the extra 5% capacity margin is absent.
    power = controller._node(node).compute_power_w
    controller.admission_stats[phase + "_physical_floor_checks"] += 1
    if view.estimate_operation_battery(node, start, duration, power):
        return None
    controller.admission_stats[phase + "_physical_floor_rejections"] += 1
    # Keep the native rejection vocabulary for downstream deadline/lineage validation.
    return "foreign_energy_guard"


def _admission_guard(controller, state, target, workload, ready):
    duration = workload / (controller._node(target).compute_gflops * 1e9)
    finish = state.estimate_compute_finish(target, workload, ready)
    return _check_floor(controller, state, target, max(ready, finish - duration), duration, "admission")


def _execution_guard(sim, job):
    # No additional donor execution veto. The shared FIFO server
    # checks the physical floor and waits/retries before calling this method.
    return None


def _quota_summary(sim):
    result = engine.Simulator.quota_summary(sim)
    result["scientific_arm"] = ARM
    result["nominal_protected_reference_settings"] = dict(sim.quota_settings)
    result["quota_settings"] = dict(EFFECTIVE_QUOTA)
    result["execution_floor_policy"] = "common_fifo_wait_recheck_until_deadline"
    result["protection_scope"] = "donor_work_caps_home_backlog_and_extra_energy_margin_disabled"
    return result


def install_wait(sim):
    verify_native_sources()
    require(type(sim) is engine.Simulator and sim.policy == engine.QUOTA_POLICY,
            "Install MPO-NoProtection on the qualified MPO FIFO simulator")
    require(sim.now == 0.0 and sim.jobs_created == 0 and not sim.requests,
            "Install donor ablation before processing any request")
    require(sim.foreign_execution_guard_reason.__func__ is engine.Simulator.foreign_execution_guard_reason and
            sim.quota_summary.__func__ is engine.Simulator.quota_summary,
            "Donor switch requires a fresh simulator")
    require(sim.quota_settings == quota.DEFAULT_QUOTA, "Expected the frozen nominal MPO donor settings")
    providers = [sim.directory.controller(p) for p in range(sim.cfg.provider_count)]
    for host in providers:
        require(host.foreign_guard_reason.__func__ is controllers.ProviderController.foreign_guard_reason and
                type(host.foreign_budget) is quota.ForeignWorkBudget and not host.foreign_budget.reservations and
                not host.assignments and not host.admission_stats, "Install before the requester/diagnostic overlay")
    for host in providers:
        host.foreign_budget = UncappedWorkLedger()
        host.foreign_guard_reason = MethodType(_admission_guard, host)
    sim.foreign_execution_guard_reason = MethodType(_execution_guard, sim)
    sim.quota_summary = MethodType(_quota_summary, sim)


def switch_evidence(sim):
    require(sim.foreign_execution_guard_reason.__func__ is _execution_guard, "Missing donor switch")
    summary = sim.quota_summary()
    return {
        "scientific_arm": ARM,
        "native_engine_policy": sim.policy,
        "native_sources_sha256": dict(NATIVE_SOURCES),
        "ledger_mode": "accounting_only",
        "execution_floor_policy": "common_fifo_wait_recheck_until_deadline",
        "nominal_protected_reference_settings": summary["nominal_protected_reference_settings"],
        "effective_settings": summary["quota_settings"],
        "physical_reserve_fraction": sim.cfg.raw["battery"]["reserve_fraction"],
        "physical_admission_guard_wh": sim.cfg.raw["battery"]["operation_admission_guard_wh"],
        "information_settings": summary["information_settings"],
        "provider_rows": summary["provider_rows"],
    }
