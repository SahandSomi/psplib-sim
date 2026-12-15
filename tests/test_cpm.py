from __future__ import annotations

import numpy as np
import pytest

import psplib_sim as ps
from conftest import apply_marks, has_set, needs, random_episode, sample
from psplib_sim import datasets as D


def test_hand_computed_network(chain):
    r = ps.compute_cpm(chain)
    assert r.es.tolist() == [0, 0, 0, 3, 2, 8]
    assert r.ef.tolist() == [0, 3, 2, 7, 8, 8]
    assert r.ls.tolist() == [0, 1, 0, 4, 2, 8]
    assert r.lf.tolist() == [0, 4, 2, 8, 8, 8]
    assert r.tf.tolist() == [0, 1, 0, 1, 0, 0]
    assert r.length == 8
    assert r.critical_jobs.tolist() == [0, 2, 4, 5]
    assert set(r.as_dict()) == {"ES", "EF", "LS", "LF", "TF"}


def test_deadline_shifts_latest_times(chain):
    base = ps.compute_cpm(chain)
    late = ps.compute_cpm(chain, deadline=11)
    assert np.allclose(late.tf, base.tf + 3)
    assert np.allclose(late.es, base.es)


def test_release_and_fixed_start(chain):
    r = ps.compute_cpm(chain, release=5.0)
    assert r.es[1] == 5 and r.length == 13
    fixed = np.full(6, np.nan)
    fixed[2] = 4.0  # job 2 already started at 4
    r = ps.compute_cpm(chain, fixed_start=fixed)
    assert r.es[2] == 4 and r.es[4] == 6 and r.length == 12


def test_mode_basis(toy_mm):
    lo = ps.compute_cpm(toy_mm, "min")
    hi = ps.compute_cpm(toy_mm, "max")
    mean = ps.compute_cpm(toy_mm, "mean")
    assert lo.length <= mean.length <= hi.length
    modes = [toy_mm.modes_of(j).start for j in range(toy_mm.n_jobs)]
    first = ps.compute_cpm(toy_mm, modes)
    assert first.length >= lo.length
    with pytest.raises(ValueError):
        ps.compute_cpm(toy_mm, [0] * toy_mm.n_jobs)  # modes of the wrong jobs


def _check_cpm_properties(inst: ps.Instance, r: ps.CPMResult) -> None:
    assert np.all(r.tf >= -1e-9)
    crit = r.critical_jobs
    # critical jobs contain a chain from the source to the sink
    assert crit[0] == 0 and crit[-1] == inst.n_jobs - 1
    reach = {0}
    for j in crit:
        if j in reach:
            for s in inst.successors(int(j)):
                if r.critical[s] and abs(r.es[s] - r.ef[j]) < 1e-9:
                    reach.add(int(s))
    assert inst.n_jobs - 1 in reach


@pytest.mark.parametrize("name", ["toy_sm", "toy_mm"])
def test_static_properties_and_dynamic_at_reset(name):
    inst = ps.toy_instance(name)
    r = inst.cpm()
    _check_cpm_properties(inst, r)
    sim = ps.Simulator(inst)
    d = sim.cpm()
    for a, b in zip(r.as_dict().values(), d.as_dict().values(), strict=True):
        assert np.allclose(a, b)


@pytest.mark.parametrize("scheme", ["parallel", "serial"])
def test_dynamic_cpm_during_an_episode(toy_mm, scheme):
    sim = ps.Simulator(ps.reduce_instance(toy_mm), scheme=scheme)
    rng = np.random.default_rng(0)
    while not sim.done:
        c = sim.cpm()
        assert np.all(c.tf >= -1e-9)
        st = sim.status
        started = st >= ps.JobStatus.RUNNING
        assert np.allclose(c.es[started], sim.start_times[started])
        if scheme == "parallel":
            unstarted = st <= ps.JobStatus.ELIGIBLE
            assert np.all(c.es[unstarted] >= sim.t)
        legal = sim.legal_actions()
        sim.step(int(rng.choice(legal)))
    c = sim.cpm()
    assert c.length == sim.makespan


@apply_marks(*needs("sm:j30"))
def test_critical_path_equals_mpm_time_rcpsp():
    for spec in ("sm:j30", "sm:j60", "sm:j90", "sm:j120"):
        if not has_set(spec):
            continue
        for inst in sample(spec, 60):
            assert inst.critical_path_length == inst.meta["mpm_time"], inst.name
            _check_cpm_properties(inst, inst.cpm())


@apply_marks(*needs("mm:j10"))
def test_critical_path_equals_mpm_time_mrcpsp_shortest_modes():
    mismatches = []
    checked = 0
    for name in D.MM_SETS:
        spec = f"mm:{name}"
        if not has_set(spec):
            continue
        for inst in sample(spec, 20):
            checked += 1
            if inst.critical_path_length != inst.meta["mpm_time"]:
                mismatches.append(inst.name)
            _check_cpm_properties(inst, inst.cpm("min"))
    assert checked > 0
    assert not mismatches, mismatches


@apply_marks(pytest.mark.slow, *needs("sm:j30"))
def test_critical_path_equals_mpm_time_every_file():
    for mode, names in (("sm", D.SM_SETS), ("mm", D.MM_SETS)):
        for name in names:
            spec = f"{mode}:{name}"
            if has_set(spec):
                for inst in ps.InstancePool(spec):
                    assert inst.critical_path_length == inst.meta["mpm_time"], inst.name


def test_random_episodes_keep_tf_non_negative(toy_sm):
    rng = np.random.default_rng(5)
    sim = ps.Simulator(toy_sm)
    for _ in range(10):
        sim.reset()
        random_episode(sim, rng)
        assert sim.cpm().length == sim.makespan
