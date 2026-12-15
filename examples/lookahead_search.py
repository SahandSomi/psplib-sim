"""Rollout lookahead with ``clone()`` and numba rollouts (the core of MCTS-style agents).

At every decision each legal action (including WAIT) is tried on a clone of the
simulator and scored by the best of a few biased-random rollouts run entirely in
numba. The best action is played. Compare with a single LFT pass.

    python examples/lookahead_search.py [set] [instances]
"""

from __future__ import annotations

import sys
import time

import psplib_sim as ps


def lookahead(sim: ps.Simulator, passes: int = 16, seed: int = 0) -> int:
    best_action, best_value = -1, None
    for a in sim.legal_actions():
        child = sim.clone()  # one memcpy of the state buffer
        child.step(int(a))
        value = child.makespan if child.done else child.rollout("lft", passes=passes, seed=seed)
        if value >= 0 and (best_value is None or value < best_value):
            best_action, best_value = int(a), value
    return best_action


def main() -> None:
    spec = sys.argv[1] if len(sys.argv) > 1 else "sm:j30"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    try:
        pool = ps.InstancePool(spec)
    except FileNotFoundError:
        pool = ps.InstancePool([ps.toy_instance("toy_sm"), ps.toy_instance("toy_mm")])
    ps.warmup()
    for i in range(min(count, len(pool))):
        inst = pool[i]
        work = ps.reduce_instance(inst)
        sim = ps.Simulator(work)  # parallel scheme: START or WAIT at each completion time
        if not sim.nr_feasible:
            continue
        t0 = time.perf_counter()
        while not sim.done:
            sim.step(lookahead(sim, seed=sim.n_decisions))
        secs = time.perf_counter() - t0
        assert sim.schedule().validate().ok
        single = ps.solve(inst, rule="lft", scheme="serial").makespan
        print(
            f"{inst.name:12s} lookahead {sim.makespan:4d} | single LFT pass {single:4d} | "
            f"best known {inst.meta.get('best_known', '-')} | {secs:.2f} s"
        )


if __name__ == "__main__":
    main()
