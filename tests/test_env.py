from __future__ import annotations

import numpy as np
import pytest

import psplib_sim as ps
from conftest import apply_marks, needs
from psplib_sim.observation import (
    GLOBAL_FEATURES,
    JOB_CPM_FEATURES,
    JOB_FEATURES,
    MODE_FEATURES,
    RESOURCE_FEATURES,
)


def _episode(env: ps.SchedulingEnv, rng: np.random.Generator, **reset_kw):
    obs, info = env.reset(**reset_kw)
    rewards, dts = [], []
    while True:
        a = int(rng.choice(obs.legal_actions))
        obs, r, term, trunc, step_info = env.step(a)
        rewards.append(r)
        dts.append(step_info["dt"])
        if term or trunc:
            return obs, info, step_info, rewards, dts


@pytest.mark.parametrize("scheme", ["parallel", "serial"])
@pytest.mark.parametrize("cpm", [True, False])
def test_episode_info_and_placeholder_reward(toy_mm, scheme, cpm):
    env = ps.SchedulingEnv([toy_mm], scheme=scheme, cpm=cpm, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(5):
        obs, info, final, rewards, dts = _episode(env, rng)
        assert info["instance"] == "toy_mm" and info["n_jobs"] == obs.graph.n_jobs
        assert ("cpm" in info) == cpm
        assert all(r == 0.0 for r in rewards)
        assert not final["dead_end"]
        assert sum(dts) == final["makespan"] == final["schedule"].makespan
        assert final["schedule"].instance is toy_mm  # reported on the original instance
        assert final["schedule"].validate().ok
        assert final["gap_lb"] == (final["makespan"] - final["lb"]) / final["lb"]


def test_observation_shapes_follow_instance(toy_sm, toy_mm):
    for inst in (toy_sm, toy_mm):
        env = ps.SchedulingEnv([inst], preprocess=False, seed=0)
        obs, info = env.reset()
        g = obs.graph
        assert g.n_jobs == inst.n_jobs and g.n_modes == inst.n_modes
        assert obs.action_mask.shape == (inst.n_modes + 1,)
        assert obs.n_actions == inst.n_modes + 1 and obs.wait_action == inst.n_modes == env.WAIT
        assert obs.job_x.shape == (inst.n_jobs, len(JOB_FEATURES) + len(JOB_CPM_FEATURES))
        assert obs.mode_x.shape == (inst.n_modes, len(MODE_FEATURES))
        assert obs.resource_x.shape == (inst.n_resources, len(RESOURCE_FEATURES))
        assert obs.global_x.shape == (len(GLOBAL_FEATURES),)
        for x in (obs.job_x, obs.mode_x, obs.resource_x, obs.global_x):
            assert x.dtype == np.float32 and np.all(np.isfinite(x))
        assert info["graph"] is g
        assert g.prec_edges.shape[0] == 2 and g.prec_edges.shape[1] == len(inst.succ_idx)
        assert g.mode_res_edges.shape[1] == len(g.mode_res_weight)
    env = ps.SchedulingEnv([toy_sm], cpm=False)
    obs, _ = env.reset()
    assert obs.job_x.shape[1] == len(JOB_FEATURES)


def test_mask_level_observation(toy_mm):
    env = ps.SchedulingEnv([toy_mm], obs_level="mask", seed=0)
    obs, _ = env.reset()
    assert obs.job_x is None and obs.action_mask.any()
    with pytest.raises(ValueError):
        obs.to_padded(10, 4, 5)


def test_action_formats_and_illegal_actions(toy_mm):
    env = ps.SchedulingEnv([toy_mm], preprocess=False, auto_skip=False, seed=0)
    obs, _ = env.reset()
    with pytest.raises(ps.IllegalActionError):
        env.step("wait")  # nothing runs yet
    illegal = int(np.flatnonzero(~obs.action_mask.astype(bool))[0])
    with pytest.raises(ps.IllegalActionError):
        env.step(illegal)
    legal = int(obs.legal_actions[0])
    job = int(toy_mm.mode_job[legal])
    number = int(toy_mm.mode_number[legal])
    obs, *_ = env.step((job, number))
    assert env.sim.job_mode[job] == legal
    obs, _, _, _, info = env.step("skip")
    assert info["dt"] > 0
    with pytest.raises(ValueError):
        env.step("dance")


def test_max_steps_truncates(toy_sm):
    env = ps.SchedulingEnv([toy_sm], max_steps=2, seed=0)
    obs, _ = env.reset()
    trunc = False
    for _ in range(2):
        obs, _, term, trunc, _ = env.step(int(obs.legal_actions[0]))
    assert trunc and not term


def test_custom_reward_function(toy_sm):
    seen = []

    def reward(tr: ps.Transition) -> float:
        seen.append(tr)
        return -tr.dt / tr.lb

    env = ps.SchedulingEnv([toy_sm], reward_fn=reward, seed=0)
    _, _, final, rewards, _ = _episode(env, np.random.default_rng(1))
    assert np.isclose(sum(rewards), -final["makespan"] / seen[-1].lb)
    assert seen[-1].terminated and not seen[0].terminated


def test_cpm_info_matches_simulator(toy_mm):
    env = ps.SchedulingEnv([toy_mm], seed=0)
    obs, info = env.reset()
    ref = env.sim.cpm()
    for a, b in zip(info["cpm"].as_dict().values(), ref.as_dict().values(), strict=True):
        assert np.allclose(a, b)
    obs, _, _, _, info = env.step(int(obs.legal_actions[0]))
    ref = env.cpm()
    assert np.allclose(info["cpm"].tf, ref.tf)
    assert np.allclose(info["cpm"].es, ref.es)


def test_infeasible_instances(toy_sm):
    bad = ps.toy_instance("toy_mm_infeasible")
    env = ps.SchedulingEnv([bad, toy_sm], seed=0)
    for _ in range(10):
        _, info = env.reset()
        assert info["instance"] == "toy_sm"  # skipped
    with pytest.raises(ps.InfeasibleInstanceError):
        env.reset(instance=bad)


def test_seeded_resets_are_reproducible(toy_mm):
    def run(seed):
        env = ps.SchedulingEnv(
            [toy_mm, ps.toy_instance("toy_sm")], duration_sampler=ps.TriangularFactor()
        )
        out = []
        for k in range(4):
            obs, info = env.reset(seed=seed + k)
            out.append((info["instance"], env.sim.actual_durations.tolist()))
        return out

    assert run(5) == run(5)
    assert run(5) != run(6)


def test_clone_env(toy_mm):
    env = ps.SchedulingEnv([toy_mm], seed=0)
    obs, _ = env.reset()
    env.step(int(obs.legal_actions[0]))
    snap = env.sim.snapshot()
    c = env.clone()
    rng = np.random.default_rng(0)
    o = c._observe()
    while not c.sim.done:
        o, *_ = c.step(int(rng.choice(o.legal_actions)))
    assert np.array_equal(env.sim.snapshot(), snap)


def test_padding_round_trip(toy_sm, toy_mm):
    env = ps.SchedulingEnv([toy_mm], preprocess=False, seed=0)
    obs, _ = env.reset()
    p = obs.to_padded(max_jobs=12, max_modes_per_job=4, max_resources=6)
    assert p.job_x.shape == (12, obs.job_x.shape[1])
    assert p.mode_x.shape == (12, 4, obs.mode_x.shape[1])
    assert p.action_mask.shape == (12 * 4 + 1,)
    assert p.job_mask.sum() == toy_mm.n_jobs and p.mode_mask.sum() == toy_mm.n_modes
    assert p.action_mask.sum() == obs.action_mask.sum()
    for pa in np.flatnonzero(p.action_mask):
        a = p.to_env_action(int(pa))
        assert obs.action_mask[a]
    assert p.to_env_action(12 * 4) == obs.wait_action
    with pytest.raises(ValueError):
        p.to_env_action(int(np.flatnonzero(~p.mode_mask.reshape(-1))[0]))
    assert p.adjacency.sum() == len(toy_mm.succ_idx)
    with pytest.raises(ValueError):
        obs.to_padded(max_jobs=4, max_modes_per_job=4, max_resources=6)


def test_collate_round_trip(toy_sm, toy_mm):
    obs = []
    for inst in (toy_sm, toy_mm, toy_sm):
        env = ps.SchedulingEnv([inst], preprocess=False, seed=0)
        o, _ = env.reset()
        obs.append(o)
    b = ps.collate(obs)
    assert b.num_graphs == 3
    assert b.job_x.shape[0] == sum(o.graph.n_jobs for o in obs)
    assert b.mode_x.shape[0] == sum(o.graph.n_modes for o in obs)
    assert b.action_mask.shape[0] == sum(o.n_actions for o in obs)
    assert np.bincount(b.job_batch).tolist() == [o.graph.n_jobs for o in obs]
    assert b.prec_edges.max() < b.job_x.shape[0]
    assert np.all(b.job_batch[b.mode_job] == b.mode_batch)
    for g, o in enumerate(obs):
        sl = slice(b.action_ptr[g], b.action_ptr[g + 1])
        assert np.array_equal(b.action_mask[sl], o.action_mask)
        for a in o.legal_actions:
            assert b.split_action(int(b.action_ptr[g] + a)) == (g, int(a))


def test_vec_env_auto_reset(toy_sm, toy_mm):
    vec = ps.VecSchedulingEnv([toy_sm, toy_mm], n_envs=3, seed=0)
    obs, infos = vec.reset(seed=0)
    assert len(obs) == 3
    finished = 0
    rng = np.random.default_rng(0)
    for _ in range(200):
        actions = [int(rng.choice(o.legal_actions)) for o in obs]
        obs, rew, term, trunc, infos = vec.step(actions)
        assert rew.shape == (3,)
        for i in np.flatnonzero(term):
            fi = infos[i]["final_info"]
            assert fi["schedule"].validate().ok
            assert "final_observation" in infos[i] and "reset_info" in infos[i]
            finished += 1
        batch = vec.collate(obs)
        assert batch.num_graphs == 3
    assert finished > 10


def test_pool_from_files_and_instances(tmp_path, toy_sm):
    from pathlib import Path

    toy_dir = Path(ps.__file__).parent / "toy"
    pool = ps.InstancePool(str(toy_dir))
    assert len(pool) == 3
    assert set(pool.names) == {"toy_sm", "toy_mm", "toy_mm_infeasible"}
    pool = ps.InstancePool(str(toy_dir / "*.mm"))
    assert len(pool) == 2
    pool = ps.InstancePool([toy_sm, str(toy_dir / "toy_mm.mm")])
    assert pool[0] is toy_sm and pool[1].name == "toy_mm"
    seen = {pool.next(shuffle=True).name for _ in range(4)}
    assert seen == {"toy_sm", "toy_mm"}
    with pytest.raises(ValueError):
        ps.InstancePool([])


@apply_marks(*needs("sm:j30", "mm:j10"))
def test_pool_sets_split_and_sampling():
    pool = ps.InstancePool(["sm:j30", "mm:j10"], seed=0)
    assert len(pool) == 480 + 536
    inst = pool[0]
    assert inst.meta["set"] == "j30" and inst.meta["parameter"] == 1
    assert inst.meta["optimal"] == inst.meta["best_known"] == inst.meta["bounds"].optimum
    train, val, test = pool.split((0.8, 0.1, 0.1), seed=0)
    names = [set(p.names) for p in (train, val, test)]
    assert sum(len(n) for n in names) == len(pool)
    assert not (names[0] & names[1]) and not (names[0] & names[2]) and not (names[1] & names[2])
    groups = [{(e.mode, e.set_name, e.parameter) for e in p._entries} for p in (train, val, test)]
    assert not (groups[0] & groups[2])  # parameter groups never shared
    rng = np.random.default_rng(0)
    sets = [pool.sample(rng).meta["mode"] for _ in range(200)]
    assert 60 < sets.count("sm") < 140  # both formats drawn
    env = ps.SchedulingEnv(pool, seed=0)
    kinds = {env.reset()[1]["n_jobs"] for _ in range(40)}
    assert kinds == {32, 12}
    _, info = env.reset(instance=0)
    assert info["bounds"] is not None


@apply_marks(*needs("sm:j30"))
def test_env_final_gap_against_optimum():
    env = ps.SchedulingEnv("sm:j30", seed=0)
    _, _, final, _, _ = _episode(env, np.random.default_rng(0))
    assert final["optimal"] == final["best_known"]
    assert final["gap"] >= 0
