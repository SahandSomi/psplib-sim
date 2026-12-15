from __future__ import annotations

import numpy as np
import pytest

import psplib_sim as ps


def test_toy_mm_reduction(toy_mm):
    red = ps.reduce_instance(toy_mm)
    rep = red.meta["reduction"]
    assert rep.non_executable == 1  # job 5 mode 3 needs 5 > 4 units of R1
    assert rep.inefficient == 1  # job 4 mode 3 is dominated by mode 1
    assert not rep.infeasible
    assert red.n_modes == toy_mm.n_modes - 2
    assert red.original is toy_mm and red.parent is toy_mm
    assert np.array_equal(toy_mm.mode_number[red.parent_mode], red.mode_number)
    assert 3 not in red.mode_number[red.modes_of(4)].tolist()
    assert 3 not in red.mode_number[red.modes_of(3)].tolist()
    assert ps.reduce_instance(toy_mm) is red  # cached


def test_no_dominance_keeps_inefficient_modes(toy_mm):
    red = ps.reduce_instance(toy_mm, dominance=False)
    assert red.n_modes == toy_mm.n_modes - 1
    assert red.meta["reduction"].inefficient == 0


def test_nothing_to_remove_returns_same_instance(toy_sm):
    assert ps.reduce_instance(toy_sm) is toy_sm


def test_redundant_resource_and_identical_modes():
    inst = ps.Instance.from_data(
        modes=[
            [(0, [0], [0, 0])],
            [(2, [1], [1, 4]), (2, [1], [1, 4]), (3, [1], [0, 1])],
            [(4, [2], [2, 1]), (6, [2], [2, 0])],
            [(0, [0], [0, 0])],
        ],
        successors=[[1, 2], [3], [3], []],
        r_cap=[2],
        n_cap=[10, 4],
        name="redundant",
    )
    red = ps.reduce_instance(inst)
    # of the two identical modes of job 1 the lower id is kept
    assert red.mode_number[red.modes_of(1)].tolist() == [1, 3]
    # N1: the sum of the per-job maxima (1 + 2) is within capacity 10
    assert red.n_nonrenewable == 1 and red.meta["reduction"].redundant_resources == 1
    assert list(red.resource_names) == ["R1", "N2"]


def test_schedules_on_reduced_instances_validate_on_original(toy_mm):
    res = ps.solve(toy_mm, preprocess=True, passes=5)
    assert res.schedule.instance is toy_mm
    assert res.schedule.validate().ok
    sim = ps.Simulator(ps.reduce_instance(toy_mm))
    sim.rollout(apply=True)
    s = sim.schedule()
    assert s.instance is not toy_mm
    orig = s.to_original()
    assert orig.instance is toy_mm
    assert np.array_equal(orig.mode_number, s.mode_number)
    assert ps.validate_schedule(s).ok


def test_validator_catches_errors(toy_sm):
    s = ps.solve(toy_sm).schedule
    last = int(np.argmax(s.finish))
    start, finish = s.start.copy(), s.finish.copy()
    start[last] = finish[last] = 0  # the sink before its predecessors
    r = ps.Schedule(s.instance, start, finish, s.mode, s.duration).validate()
    assert not r.ok and any("precedence" in e for e in r.errors)
    # everything at time 0: renewable capacity is exceeded
    over = ps.Schedule(s.instance, np.zeros_like(s.start), s.duration.copy(), s.mode, s.duration)
    assert any("over capacity" in e for e in over.validate().errors)
    with pytest.raises(ValueError):
        over.validate().raise_if_invalid()
