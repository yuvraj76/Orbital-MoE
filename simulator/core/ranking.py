"""Instance-local order ablation of the verified quota selector.

Only candidate order changes.  The native feasibility, atomic reservation,
rollback and fallback implementation is reused with separate function globals.
"""
from collections import Counter
from hashlib import sha256
import inspect
import random
from types import FunctionType, MethodType
from fedmoe.common import require

NATIVE_SELECTOR_SHA256 = "9a348d91e68ac0c98a5893c41a14843b7e4a1c542ca8be0bdd81b2ea554b5d21"

def random_order(rows, seed, namespace, rid, stage):
    """Uniform permutation without replacement, seeded by request and stage."""
    from fedmoe.common import stable_int_seed
    pool = list(rows)  # Native canonical order is sorted by (left provider, right provider).
    if len(pool) < 2:
        return pool
    rng = random.Random(stable_int_seed("federated_random_feasible_fifo", seed, namespace, rid, stage))
    ordered = []
    while len(pool) > 1:
        ordered.append(pool.pop(rng.randrange(len(pool))))
    return ordered + pool


def install_ranking(sim, randomized):
    """Change only the sole candidate sort inside the verified native quota selector.

    Give this simulator instance its own global-name environment for that method.
    The original function, builtins, engine module, RNG and other instances are
    untouched. The candidate gate, feasibility check, canonicalization, final
    all-local fallback and atomic admission/rollback all run their original code.
    """
    from fedmoe import engine
    original = sim.select_quota_provider_pair.__func__
    require(sha256(inspect.getsource(original).encode()).hexdigest() == NATIVE_SELECTOR_SHA256,
            "Unqualified native quota selector")
    feasible_hist = Counter()
    selected_hist = Counter()
    measure = {"first_choice_differs_from_mpo": 0}
    active = None

    def rank(canonical, *, key):
        require(active is not None and "rows" not in active and key is engine.deterministic_provider_pair_key,
                "Unexpected ranking call in the protected selector")
        best_first = sorted(canonical, key=key)
        req = active["request"]
        ordered = (random_order(canonical, sim.env.seed, sim.cfg.common_random_namespace,
                                req.request_id, req.stage_index) if randomized else best_first)
        feasible_hist[len(ordered)] += 1
        if ordered and ordered[0] is not best_first[0]:
            measure["first_choice_differs_from_mpo"] += 1
        active["rows"] = ordered
        return ordered

    native = FunctionType(original.__code__, dict(original.__globals__, sorted=rank), original.__name__)

    def choose(instance, request, stage, pairs):
        nonlocal active
        require(active is None, "Nested quota selection")
        active = {"request": request}
        try:
            selected = native(instance, request, stage, pairs)
            choices = active["rows"]
            # Rank zero covers native overload fallback or the no-admissible-pair outcome.
            selected_hist[next((i for i, row in enumerate(choices, 1) if row is selected), 0)] += 1
            return selected
        finally:
            active = None

    sim.select_quota_provider_pair = MethodType(choose, sim)

    def result():
        return {
            "ranking": "uniform_feasible_provider_pair_order" if randomized else "frozen_mpo_finish_order",
            "foreign_compute_fraction": sim.quota_settings["foreign_compute_fraction"],
            "feasible_pair_count_histogram": {str(k): n for k, n in sorted(feasible_hist.items())},
            "selected_order_rank_histogram": {str(k): n for k, n in sorted(selected_hist.items())},
            **measure,
        }
    return result

