from __future__ import annotations

import numpy as np
import pytest

import psplib_sim as ps
from conftest import apply_marks, has_set, needs, sample
from psplib_sim import datasets as D
from psplib_sim.heuristics import MODE_RULES, RULES


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("mode_rule", list(MODE_RULES))
@pytest.mark.parametrize("scheme", ["serial", "parallel"])
def test_every_rule_gives_a_valid_schedule(toy_mm, rule, mode_rule, scheme):
    res = ps.solve(toy_mm, rule=rule, mode_rule=mode_rule, scheme=scheme, passes=3, seed=0)
    assert res.makespan >= toy_mm.lb
    assert res.schedule is not None and res.schedule.instance is toy_mm
    assert res.schedule.validate().ok
    assert res.schedule.makespan == res.makespan
    assert 1 <= res.feasible_passes <= 3


def test_explicit_priorities_and_determinism(toy_sm):
    prio = np.arange(toy_sm.n_jobs, dtype=float)[::-1]
    a = ps.solve(toy_sm, rule=prio, passes=1)
    b = ps.solve(toy_sm, rule=prio, passes=1)
    assert a.makespan == b.makespan
    assert np.array_equal(a.schedule.start, b.schedule.start)
    with pytest.raises(ValueError):
        ps.solve(toy_sm, rule=np.zeros(3))
    with pytest.raises(ValueError):
        ps.solve(toy_sm, rule="nope")


def test_more_passes_never_worse(toy_mm):
    one = ps.solve(toy_mm, passes=1, seed=3).makespan
    many = ps.solve(toy_mm, passes=50, seed=3).makespan
    assert many <= one


def test_infeasible_instance(toy_mm):
    res = ps.solve(ps.toy_instance("toy_mm_infeasible"))
    assert res.makespan == -1 and res.schedule is None


def test_simulator_rollout_from_mid_episode(toy_mm):
    sim = ps.Simulator(ps.reduce_instance(toy_mm))
    sim.step(int(sim.legal_actions()[0]))
    ms = sim.rollout("lst", passes=10, seed=1, apply=True)
    assert sim.done and sim.makespan == ms
    assert sim.schedule().validate().ok


def _check_against_bounds(inst: ps.Instance, res: ps.HeuristicResult) -> None:
    b = inst.meta.get("bounds")
    assert res.schedule is not None and res.schedule.validate().ok, inst.name
    if b is not None:
        if b.optimum is not None:
            assert res.makespan >= b.optimum, (inst.name, res.makespan, b.optimum)
        if b.lower is not None:
            assert res.makespan >= b.lower, (inst.name, res.makespan, b.lower)
    assert res.makespan >= inst.lb


@apply_marks(*needs("sm:j30"))
@pytest.mark.parametrize("scheme", ["serial", "parallel"])
def test_never_below_known_optimum_j30(scheme):
    pool = ps.InstancePool("sm:j30")
    for i in range(0, len(pool), 3):
        inst = pool[i]
        _check_against_bounds(inst, ps.solve(inst, scheme=scheme, passes=20, seed=i))


@apply_marks(*needs("mm:j10"))
@pytest.mark.parametrize("scheme", ["serial", "parallel"])
def test_never_below_known_optimum_mrcpsp(scheme):
    checked = 0
    for name in D.MM_SETS:
        spec = f"mm:{name}"
        if not has_set(spec):
            continue
        for inst in sample(spec, 12):
            res = ps.solve(inst, scheme=scheme, mode_rule="least_nr", passes=20, seed=1)
            if res.makespan < 0:
                continue
            _check_against_bounds(inst, res)
            checked += 1
    assert checked > 0


@apply_marks(pytest.mark.slow, *needs("sm:j30"))
def test_never_below_known_values_every_instance():
    for mode, names in (("sm", D.SM_SETS), ("mm", D.MM_SETS)):
        for name in names:
            spec = f"{mode}:{name}"
            if not has_set(spec):
                continue
            for inst in ps.InstancePool(spec):
                res = ps.solve(inst, passes=5, seed=0, mode_rule="least_nr")
                if res.makespan >= 0:
                    _check_against_bounds(inst, res)


def _dp_infeasible_matches_solution_files(spec: str) -> None:
    for inst in ps.InstancePool(spec):
        b = inst.meta.get("bounds")
        no_value = b is None or b.infeasible or b.best_known is None
        feasible = ps.Simulator(ps.reduce_instance(inst), nr_check="exact").nr_feasible
        assert feasible != no_value, (inst.name, feasible, b)


@apply_marks(*needs("mm:j30"))
def test_dp_infeasible_instances_are_exactly_those_without_solutions_mm_j30():
    _dp_infeasible_matches_solution_files("mm:j30")
    infeasible = [i.name for i in ps.InstancePool("mm:j30") if not ps.Simulator(i).nr_feasible]
    assert len(infeasible) == 88


@apply_marks(pytest.mark.slow, *needs("mm:j10"))
def test_dp_infeasible_instances_are_exactly_those_without_solutions_all_mm():
    for name in D.MM_SETS:
        if has_set(f"mm:{name}"):
            _dp_infeasible_matches_solution_files(f"mm:{name}")


@apply_marks(*needs("sm:j30"))
def test_benchmark_gap_in_literature_range():
    from psplib_sim.benchmark import evaluate

    single = evaluate("sm:j30", rule="lft", scheme="serial", passes=1, limit=240)
    multi = evaluate("sm:j30", rule="lft", scheme="serial", passes=100, limit=240)
    assert 2.0 < single.mean_gap_best < 9.0  # single-pass LFT: a few % above optimum
    assert multi.mean_gap_best < single.mean_gap_best
    assert single.feasible == 240
