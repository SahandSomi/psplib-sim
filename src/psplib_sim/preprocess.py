"""Instance reduction for MRCPSP (Sprecher, Hartmann & Drexl, 1997).

Three rules are applied repeatedly until nothing changes (each can enable the
others):

1. non-executable modes: renewable demand above capacity, or non-renewable use plus
   every other job's minimum use above the budget;
2. inefficient modes: another mode of the same job is no longer and needs no more of
   any resource (between identical modes the lowest index is kept);
3. redundant non-renewable resources: the sum of per-job maxima fits the budget.

Rule 2 is valid for makespan minimisation with deterministic durations only; pass
``dominance=False`` otherwise. The reduced instance keeps the original mode numbers
and links back via ``parent`` / ``parent_mode``, so schedules can be reported and
validated on the original problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instance import Instance

__all__ = ["ReductionReport", "reduce_instance"]


@dataclass(frozen=True)
class ReductionReport:
    non_executable: int
    inefficient: int
    redundant_resources: int
    infeasible: bool


def _reduce(inst: Instance, dominance: bool) -> tuple[np.ndarray, np.ndarray, ReductionReport]:
    n, m, l = inst.n_jobs, inst.n_modes, inst.n_nonrenewable
    jmp = inst.job_mode_ptr
    active = np.ones(m, bool)
    res_on = np.ones(l, bool)
    dur, rdem, ndem = inst.duration, inst.r_demand, inst.n_demand
    n_exec = n_ineff = 0
    infeasible = False
    changed = True
    while changed:
        changed = False
        # rule 1: non-executable modes
        bad = np.any(rdem > inst.r_cap, axis=1) & active
        if l:
            big = np.iinfo(np.int64).max // 4
            minn = np.full((n, l), big, np.int64)
            for j in range(n):
                sl = slice(jmp[j], jmp[j + 1])
                act = active[sl]
                if act.any():
                    minn[j] = ndem[sl][act].min(axis=0)
            total_min = minn.sum(axis=0)
            for mi in np.flatnonzero(active):
                j = inst.mode_job[mi]
                need = ndem[mi] + total_min - minn[j]
                if np.any((need > inst.n_cap) & res_on):
                    bad[mi] = True
        if bad.any():
            active &= ~bad
            n_exec += int(bad.sum())
            changed = True
        counts = np.add.reduceat(active.astype(np.int64), jmp[:-1])
        if np.any(counts == 0):
            infeasible = True
            break
        # rule 2: inefficient (dominated) modes
        if dominance:
            for j in range(n):
                idx = [mi for mi in range(jmp[j], jmp[j + 1]) if active[mi]]
                for b in idx:
                    for a in idx:
                        if a == b or not active[a]:
                            continue
                        if dur[a] > dur[b] or np.any(rdem[a] > rdem[b]):
                            continue
                        if np.any((ndem[a] > ndem[b]) & res_on):
                            continue
                        same = dur[a] == dur[b] and np.array_equal(rdem[a], rdem[b])
                        same = same and np.array_equal(ndem[a][res_on], ndem[b][res_on])
                        if same and a > b:
                            continue  # identical: keep the lower index
                        active[b] = False
                        n_ineff += 1
                        changed = True
                        break
        # rule 3: redundant non-renewable resources
        for r in np.flatnonzero(res_on):
            mx = 0
            for j in range(n):
                sl = slice(jmp[j], jmp[j + 1])
                mx += int(ndem[sl, r][active[sl]].max())
            if mx <= inst.n_cap[r]:
                res_on[r] = False
                changed = True
    report = ReductionReport(n_exec, n_ineff, int((~res_on).sum()), infeasible)
    return active, res_on, report


def reduce_instance(instance: Instance, dominance: bool = True) -> Instance:
    """Reduced copy of ``instance`` (the instance itself if nothing can be removed
    or if a job would lose every mode; such instances are infeasible and are left
    for the simulator to report). The result is cached per instance."""
    key = "_reduced_dom" if dominance else "_reduced_nodom"
    cached = instance.__dict__.get(key)
    if cached is not None:
        return cached
    active, res_on, report = _reduce(instance, dominance)
    if report.infeasible or (active.all() and res_on.all()):
        instance.__dict__[key] = instance
        instance.__dict__.setdefault("reduction", report)
        return instance
    keep = np.flatnonzero(active)
    counts = np.add.reduceat(active.astype(np.int64), instance.job_mode_ptr[:-1])
    ptr = np.zeros(instance.n_jobs + 1, np.int32)
    ptr[1:] = np.cumsum(counts)
    nres = np.flatnonzero(res_on)
    k = instance.n_renewable
    names = list(instance.resource_names[:k]) + [instance.resource_names[k + r] for r in nres]
    meta = dict(instance.meta)
    meta["reduction"] = report
    reduced = Instance(
        name=instance.name,
        job_mode_ptr=ptr,
        mode_number=instance.mode_number[keep],
        duration=instance.duration[keep],
        r_demand=instance.r_demand[keep],
        n_demand=instance.n_demand[keep][:, nres],
        r_cap=instance.r_cap,
        n_cap=instance.n_cap[nres],
        succ_ptr=instance.succ_ptr,
        succ_idx=instance.succ_idx,
        resource_names=names,
        meta=meta,
        parent=instance,
        parent_mode=keep.astype(np.int32),
        parent_nres=nres.astype(np.int32),
    )
    reduced.__dict__["reduction"] = report
    instance.__dict__[key] = reduced
    return reduced
