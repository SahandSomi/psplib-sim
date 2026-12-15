from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import psplib_sim as ps
from conftest import MM_SAMPLE, SM_SAMPLE, apply_marks, has_set, needs, random_episode, sample
from psplib_sim.engine import IllegalActionError, JobStatus

TOYS = ("toy_sm", "toy_mm")


def _no_dead_end_expected(sim: ps.Simulator) -> bool:
    inst = sim.instance
    return inst.n_nonrenewable < 2 or (sim.nr_mode == "exact" and not sim.nr_exact_skipped)


def _play_and_check(
    inst: ps.Instance, scheme: str, rng: np.random.Generator, episodes: int, **kw
) -> list[ps.Schedule]:
    sim = ps.Simulator(inst, scheme=scheme, **kw)
    assert sim.nr_feasible
    out = []
    for _ in range(episodes):
        sim.reset()
        total_dt, _ = random_episode(sim, rng)
        if sim.dead_end:
            assert not _no_dead_end_expected(sim), f"dead end on {inst.name} with exact check"
            continue
        assert total_dt == sim.makespan
        sched = sim.schedule()
        res = sched.validate()
        assert res.ok, (inst.name, scheme, res.errors[:5])
        assert sched.makespan == sim.makespan
        assert sched.makespan >= inst.original.lb
        out.append(sched)
    return out


@pytest.mark.parametrize("name", TOYS)
@pytest.mark.parametrize("scheme", ["parallel", "serial"])
@pytest.mark.parametrize("preprocess", [True, False])
def test_random_policies_give_valid_schedules_toy(name, scheme, preprocess):
    inst = ps.toy_instance(name)
    if preprocess:
        inst = ps.reduce_instance(inst)
    _play_and_check(inst, scheme, np.random.default_rng(0), 60)


@apply_marks(*needs("sm:j30", "mm:j10"))
@pytest.mark.parametrize("spec", SM_SAMPLE + MM_SAMPLE)
@pytest.mark.parametrize("scheme", ["parallel", "serial"])
def test_random_policies_give_valid_schedules_data(spec, scheme):
    if not has_set(spec):
        pytest.skip(f"{spec} not downloaded")
    rng = np.random.default_rng(1)
    for i, inst in enumerate(sample(spec, 6)):
        work = ps.reduce_instance(inst) if i % 2 == 0 else inst
        if not ps.Simulator(work).nr_feasible:
            continue
        _play_and_check(work, scheme, rng, 3)


def test_infeasible_instance_detected_and_bound_dead_end():
    inst = ps.toy_instance("toy_mm_infeasible")
    assert not ps.Simulator(inst, nr_check="exact").nr_feasible
    sim = ps.Simulator(inst, nr_check="bound")
    assert sim.nr_feasible  # the bound alone cannot see it
    random_episode(sim, np.random.default_rng(0))
    assert sim.done and sim.dead_end
    with pytest.raises(RuntimeError):
        sim.schedule()
    assert ps.reduce_instance(inst) is inst  # preprocessing leaves infeasible instances alone


def test_wait_semantics(toy_sm):
    sim = ps.Simulator(toy_sm, auto_skip=False)
    assert sim.t == 0 and sim.running_jobs().size == 0
    assert not sim.wait_allowed  # nothing runs: there is no later time to jump to
    with pytest.raises(IllegalActionError):
        sim.wait()
    starts = sim.legal_actions()
    assert sim.WAIT not in starts and len(starts) >= 2
    first = int(starts[0])
    job = int(toy_sm.mode_job[first])
    sim.step(first)
    skipped = [int(toy_sm.mode_job[a]) for a in starts[1:]]
    # WAIT is legal although other jobs could still start now
    assert sim.wait_allowed
    assert sim.n_legal_starts > 0
    next_finish = int(min(sim.finish_times[sim.running_jobs()]))
    dt = sim.wait()
    assert sim.t == next_finish == dt
    assert sim.status[job] == JobStatus.FINISHED
    mask = sim.action_mask
    for j in skipped:
        assert sim.status[j] == JobStatus.ELIGIBLE
        assert any(mask[a] for a in toy_sm.modes_of(j))  # skipped jobs can still start


def test_serial_scheme_never_allows_wait(toy_mm):
    sim = ps.Simulator(toy_mm, scheme="serial")
    while not sim.done:
        assert not sim.wait_allowed and not sim.action_mask[sim.WAIT]
        sim.step(int(sim.legal_actions()[0]))


@pytest.mark.parametrize("auto_skip", [True, False])
@pytest.mark.parametrize("auto_forced", [True, False])
@pytest.mark.parametrize("name", TOYS)
def test_dt_sums_to_makespan_and_automatic_moves(name, auto_skip, auto_forced):
    inst = ps.reduce_instance(ps.toy_instance(name))
    sim = ps.Simulator(inst, auto_skip=auto_skip, auto_forced=auto_forced)
    rng = np.random.default_rng(2)
    for _ in range(30):
        sim.reset()
        total = 0
        while not sim.done:
            if auto_skip:
                assert sim.n_legal_starts > 0  # the agent is asked only when it can start
            if auto_forced:
                assert len(sim.legal_actions()) >= 2
            total += sim.step(int(rng.choice(sim.legal_actions())))
        assert total == sim.makespan
        assert sim.schedule().validate().ok


@pytest.mark.parametrize("name", TOYS)
def test_auto_forced_reduces_decisions(name):
    inst = ps.toy_instance(name)
    # without auto_skip, every "nothing can start" state is a forced WAIT
    sims = [ps.Simulator(inst, auto_skip=False, auto_forced=f) for f in (False, True)]
    for sim in sims:  # same policy: lowest legal action (starts before WAIT)
        while not sim.done:
            sim.step(int(sim.legal_actions()[0]))
    a, b = sims
    assert np.array_equal(a.start_times, b.start_times) and a.makespan == b.makespan
    assert b.n_decisions < a.n_decisions


def _replay_serial_in_parallel(inst: ps.Instance, sched: ps.Schedule) -> ps.Simulator:
    sim = ps.Simulator(inst, scheme="parallel", auto_skip=False)
    rank = np.empty(inst.n_jobs, np.int64)
    rank[inst.topo] = np.arange(inst.n_jobs)
    for j in np.lexsort((rank, sched.start)):
        j = int(j)
        while sim.t < sched.start[j]:
            sim.wait()
        assert sim.t == sched.start[j], "a serial start time is not a completion time"
        if sim.status[j] == JobStatus.ELIGIBLE:
            sim.step(int(sched.mode[j]))
        else:
            assert inst.is_dummy[j], f"job {j} not eligible at its serial start time"
    while not sim.done:
        sim.wait()
    return sim


@pytest.mark.parametrize("name", TOYS)
def test_serial_schedules_replay_through_parallel_env_toy(name):
    inst = ps.reduce_instance(ps.toy_instance(name))
    rng = np.random.default_rng(3)
    for sched in _play_and_check(inst, "serial", rng, 40):
        sim = _replay_serial_in_parallel(inst, sched)
        assert np.array_equal(sim.start_times, sched.start)
        assert np.array_equal(sim.job_mode, sched.mode)
        assert sim.makespan == sched.makespan


@apply_marks(*needs("sm:j30"))
@pytest.mark.parametrize("spec", ["sm:j30", "sm:j120", "mm:j20", "mm:n3"])
def test_serial_schedules_replay_through_parallel_env_data(spec):
    if not has_set(spec):
        pytest.skip(f"{spec} not downloaded")
    rng = np.random.default_rng(4)
    for inst in sample(spec, 4):
        work = ps.reduce_instance(inst)
        if not ps.Simulator(work).nr_feasible:
            continue
        for sched in _play_and_check(work, "serial", rng, 3):
            sim = _replay_serial_in_parallel(work, sched)
            assert np.array_equal(sim.start_times, sched.start)


def test_illegal_actions(toy_mm):
    sim = ps.Simulator(toy_mm)
    snap = sim.snapshot()
    illegal = int(np.flatnonzero(sim.action_mask == 0)[0])
    with pytest.raises(IllegalActionError):
        sim.step(illegal)
    assert sim.try_step(illegal) == -1
    assert sim.try_step(10_000) == -1
    assert np.array_equal(sim.snapshot(), snap)
    with pytest.raises(ValueError):
        sim.start(1)  # job 1 has two modes
    sim.start(1, 2)
    assert sim.job_mode[1] == toy_mm.mode_index(1, 2)


def test_clone_snapshot_restore(toy_mm):
    sim = ps.Simulator(ps.reduce_instance(toy_mm))
    rng = np.random.default_rng(5)
    for _ in range(3):
        sim.step(int(rng.choice(sim.legal_actions())))
    snap = sim.snapshot()
    c = sim.clone()
    random_episode(c, rng)
    assert c.done and not sim.done
    assert np.array_equal(sim.snapshot(), snap)
    ms = sim.rollout("lft", apply=True)
    sim.restore(snap)
    assert np.array_equal(sim.snapshot(), snap)
    assert sim.rollout("lft") == ms  # not applied
    assert np.array_equal(sim.snapshot(), snap)


def test_stochastic_durations_are_seeded(toy_sm):
    sampler = ps.UniformFactor(0.5, 2.0)
    a = ps.Simulator(toy_sm, duration_sampler=sampler, seed=7)
    b = ps.Simulator(toy_sm, duration_sampler=sampler, seed=7)
    assert np.array_equal(a.actual_durations, b.actual_durations)
    assert not np.array_equal(a.actual_durations, toy_sm.duration)
    c = a.clone()
    a.reset()
    c.reset()
    assert np.array_equal(a.actual_durations, c.actual_durations)  # RNG state cloned
    a.reset(seed=11)
    b.reset(seed=11)
    ra, rb = np.random.default_rng(0), np.random.default_rng(0)
    random_episode(a, ra)
    random_episode(b, rb)
    assert np.array_equal(a.start_times, b.start_times) and a.makespan == b.makespan
    sched = a.schedule()
    assert sched.validate().ok
    with pytest.raises(ValueError):
        ps.Simulator(toy_sm, scheme="serial", duration_sampler=sampler)


def test_samplers_keep_dummies_zero(toy_mm):
    for sampler in (ps.UniformFactor(), ps.TriangularFactor(), ps.LognormalFactor()):
        sim = ps.Simulator(toy_mm, duration_sampler=sampler, seed=1)
        d = sim.actual_durations
        assert np.all(d >= 0)
        dummy_modes = [toy_mm.modes_of(j).start for j in np.flatnonzero(toy_mm.is_dummy)]
        assert np.all(d[dummy_modes] == 0)


def test_partial_schedule(toy_sm):
    sim = ps.Simulator(toy_sm)
    sim.step(int(sim.legal_actions()[0]))
    part = sim.schedule(partial=True)
    assert (part.mode >= 0).sum() == sim.n_started
    with pytest.raises(RuntimeError):
        sim.schedule()


_EQUIV_SCRIPT = r"""
import json, sys
import numpy as np
import psplib_sim as ps
out = {}
for name in ("toy_sm", "toy_mm"):
    inst = ps.reduce_instance(ps.toy_instance(name))
    for scheme in ("parallel", "serial"):
        sim = ps.Simulator(inst, scheme=scheme)
        rng = np.random.default_rng(0)
        masks = []
        while not sim.done:
            masks.append(sim.action_mask.tolist())
            sim.step(int(rng.choice(sim.legal_actions())))
        res = ps.solve(inst, scheme=scheme, passes=5, seed=1)
        out[f"{name}/{scheme}"] = {
            "masks": masks, "start": sim.start_times.tolist(), "mode": sim.job_mode.tolist(),
            "cpm": [x.tolist() for x in ps.Simulator(inst).cpm().as_dict().values()],
            "solve": [res.makespan, res.schedule.start.tolist()],
        }
print(json.dumps({"jit": ps._jit.jit_enabled(), "out": out}))
"""


def _run_equiv(disable_jit: bool) -> dict:
    env = dict(os.environ)
    env["NUMBA_DISABLE_JIT"] = "1" if disable_jit else "0"
    src = str(Path(ps.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, "-c", _EQUIV_SCRIPT], env=env, capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.slow
def test_numba_and_plain_python_agree():
    jit = _run_equiv(False)
    plain = _run_equiv(True)
    assert not plain["jit"]
    assert jit["out"] == plain["out"]
