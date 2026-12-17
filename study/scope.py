"""Fixed experimental scope for the ten-seed study."""
ARMS = ("local", "lf", "eager", "random", "mpo_route_demand_4q", "mpo_no_protection_wait")
BANDWIDTH_CASES = ("D0.25", "D0.50", "D0.75", "D1.50", "D2.00")
BANDWIDTH_FULL = ("D0.25", "D0.50", "D0.75", "D1.00", "D1.50", "D2.00")
CORE_CASES = BANDWIDTH_CASES + ("A0.5",)
DELAY_CASES = ("B90", "D+0.10")
READY_CASES = ("B90", "C0.20", "D+0.10")
SEEDS = tuple(range(101,111))
NEW = tuple(range(104,111))
NEW_READY = tuple(s for s in SEEDS if s not in (104,105,106))
def grid():
    result=[]
    for case in CORE_CASES:
        for seed in NEW:
            for arm in ARMS:
                result.append(("core",case,seed,arm,0.0))
    for case in DELAY_CASES:
        for seed in NEW:
            for delay in (.02,.05):
                result.append(("delay",case,seed,"mpo_route_demand_4q",delay))
    for case in READY_CASES:
        for seed in NEW_READY:
            result.append(("support",case,seed,"route_aware_eager",0.0))
    return result
GRID=grid()
COUNT=len(GRID)
INPUT_COUNT=len({(c,s) for _,c,s,_,_ in GRID})
PROFILES=11
assert COUNT==301 and INPUT_COUNT==69
def target_grid():
    """Matched comparison grid, with B60 supplying the equivalent nominal-bandwidth condition."""
    return (
        [("core",c,s,a,0.0) for c in BANDWIDTH_FULL+("A0.5",) for s in SEEDS for a in ARMS]
        +[("core",c,s,a,0.0) for c in READY_CASES for s in SEEDS for a in ("eager","mpo_route_demand_4q","mpo_no_protection_wait")]
        +[("delay",c,s,"mpo_route_demand_4q",d) for c in DELAY_CASES for s in SEEDS for d in (.02,.05)]
        +[("support",c,s,"route_aware_eager",0.0) for c in READY_CASES for s in SEEDS]
    )
def key(t):
    return (t["phase"],t["case"],int(t["seed"]),t["arm"],float(t["stage_overhead_s"]))
