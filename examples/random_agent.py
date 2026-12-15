"""A random agent in the Gym-like environment, plus batching for a GNN.

python examples/random_agent.py            # sm:j30 + mm:j10 if downloaded, else toy instances
python examples/random_agent.py sm:j120
"""

from __future__ import annotations

import sys

import numpy as np

import psplib_sim as ps


def make_pool(args: list[str]) -> ps.InstancePool:
    specs = args or ["sm:j30", "mm:j10"]
    try:
        return ps.InstancePool(specs)
    except FileNotFoundError as e:
        print(f"{e}\n-> using the bundled toy instances instead")
        return ps.InstancePool([ps.toy_instance("toy_sm"), ps.toy_instance("toy_mm")])


def main() -> None:
    pool = make_pool(sys.argv[1:])
    env = ps.SchedulingEnv(pool, scheme="parallel", cpm=True, seed=0)
    rng = np.random.default_rng(0)

    for _ in range(5):
        obs, info = env.reset()
        print(
            f"\n{info['instance']}: {info['n_jobs']} jobs, {info['n_modes']} modes, LB {info['lb']}"
        )
        steps = waits = 0
        while True:
            legal = obs.legal_actions  # indices of mode nodes, plus WAIT = n_modes
            action = int(rng.choice(legal))
            waits += action == obs.wait_action
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                break
        gap = f", {100 * info['gap']:.1f}% above best known" if "gap" in info else ""
        print(f"  makespan {info['makespan']} after {steps} decisions ({waits} WAITs){gap}")
        assert info["schedule"].validate().ok

    # Observations of different sizes can be batched for a graph network ...
    vec = ps.VecSchedulingEnv(pool, n_envs=4, seed=1)
    observations, _ = vec.reset()
    batch = vec.collate(observations)
    print(
        f"\nbatch of {batch.num_graphs} graphs: job_x {batch.job_x.shape}, "
        f"mode_x {batch.mode_x.shape}, actions {batch.action_mask.shape}"
    )
    # ... or padded to a fixed size for an MLP.
    padded = observations[0].to_padded(max_jobs=130, max_modes_per_job=3, max_resources=6)
    print(
        f"padded: job_x {padded.job_x.shape}, mode_x {padded.mode_x.shape}, "
        f"action_mask {padded.action_mask.shape}"
    )


if __name__ == "__main__":
    main()
