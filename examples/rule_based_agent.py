"""A priority-rule agent written against the environment API (no RL, just a baseline).

At each decision it starts the legal job with the smallest latest finish time (LFT,
from the CPM data that ``info["cpm"]`` carries) in its shortest legal mode, and
waits only when nothing can start. The result is compared with the built-in
numba heuristic, which gives the same parallel-scheme schedule on RCPSP instances.

    python examples/rule_based_agent.py [set]
"""

from __future__ import annotations

import sys

import numpy as np

import psplib_sim as ps


def lft_policy(obs: ps.Observation, static_lf: np.ndarray, instance: ps.Instance) -> int:
    legal = obs.legal_actions
    starts = legal[legal != obs.wait_action]
    if len(starts) == 0:
        return obs.wait_action
    jobs = instance.mode_job[starts]
    # smallest LFT first, ties to the lower job index, then the shortest mode
    order = np.lexsort((instance.duration[starts], jobs, static_lf[jobs]))
    return int(starts[order[0]])


def main() -> None:
    spec = sys.argv[1] if len(sys.argv) > 1 else "sm:j30"
    try:
        pool = ps.InstancePool(spec)
    except FileNotFoundError:
        pool = ps.InstancePool([ps.toy_instance("toy_sm"), ps.toy_instance("toy_mm")])
    env = ps.SchedulingEnv(pool, sampling="ordered", cpm=True)
    gaps = []
    for _ in range(min(len(pool), 20)):
        obs, info = env.reset()
        inst = env.instance  # the (preprocessed) instance the agent acts on
        lf = info["cpm"].lf  # static CPM at t = 0
        while True:
            obs, _, done, _, step_info = env.step(lft_policy(obs, lf, inst))
            if done:
                break
        ref = ps.solve(env.original_instance, rule="lft", scheme="parallel")
        if inst.problem == "sm":  # (multi-mode ties are broken differently by the kernel)
            assert step_info["makespan"] == ref.makespan, "agent and kernel heuristic disagree"
        if "gap" in step_info:
            gaps.append(100 * step_info["gap"])
        print(
            f"{info['instance']:12s} makespan {step_info['makespan']:4d} "
            f"(best known {step_info.get('best_known', '-')})"
        )
    if gaps:
        print(f"average gap to best known: {np.mean(gaps):.2f}%")


if __name__ == "__main__":
    main()
