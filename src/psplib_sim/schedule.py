"""Schedules, an engine-independent validator, and an optional Gantt plot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .instance import Instance

__all__ = ["Schedule", "ValidationResult", "validate_schedule"]


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of :func:`validate_schedule`; truthy when the schedule is valid."""

    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __bool__(self) -> bool:
        return self.ok

    def raise_if_invalid(self) -> None:
        if self.errors:
            raise ValueError("invalid schedule:\n  " + "\n  ".join(self.errors[:20]))


@dataclass(frozen=True)
class Schedule:
    """Start time, finish time and mode of every job.

    ``mode`` holds global mode indices of ``instance`` (which may be a preprocessed
    instance); :attr:`mode_number` gives the 1-based mode numbers of the source file,
    and :meth:`to_original` maps the schedule onto the unreduced instance.
    ``duration`` is the actual duration used (differs from the nominal one only
    with a stochastic duration sampler).
    """

    instance: Instance
    start: np.ndarray
    finish: np.ndarray
    mode: np.ndarray
    duration: np.ndarray

    @property
    def makespan(self) -> int:
        return int(self.finish.max()) if len(self.finish) else 0

    @property
    def mode_number(self) -> np.ndarray:
        return self.instance.mode_number[self.mode]

    @property
    def stochastic(self) -> bool:
        return bool(np.any(self.duration != self.instance.duration[self.mode]))

    def to_original(self) -> Schedule:
        """The same schedule expressed on ``instance.original`` (unreduced modes)."""
        inst = self.instance
        mode = self.mode.astype(np.int64)
        while inst.parent is not None:
            assert inst.parent_mode is not None
            mode = inst.parent_mode[mode].astype(np.int64)
            inst = inst.parent
        return Schedule(inst, self.start, self.finish, mode.astype(np.int32), self.duration)

    def validate(self, instance: Instance | None = None) -> ValidationResult:
        return validate_schedule(self, instance)

    def rows(self) -> list[dict[str, Any]]:
        """One dict per job: job (1-based), mode (1-based), start, finish."""
        num = self.mode_number
        return [
            {
                "job": j + 1,
                "mode": int(num[j]),
                "start": int(self.start[j]),
                "finish": int(self.finish[j]),
            }
            for j in range(len(self.start))
        ]

    def plot_gantt(self, ax: Any = None, title: str | None = None) -> Any:
        """Draw a Gantt chart with matplotlib (``pip install psplib-sim[plot]``)."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(10, max(3, 0.25 * len(self.start))))
        inst = self.instance
        real = [j for j in range(len(self.start)) if not inst.is_dummy[j]]
        for row, j in enumerate(real):
            d = self.finish[j] - self.start[j]
            ax.barh(row, d, left=self.start[j], height=0.6, color="#4C78A8")
            if inst.n_modes_per_job[j] > 1:
                ax.text(
                    self.start[j] + d / 2,
                    row,
                    f"m{self.mode_number[j]}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                )
        ax.set_yticks(range(len(real)), [str(j + 1) for j in real])
        ax.invert_yaxis()
        ax.set_xlabel("time")
        ax.set_ylabel("job")
        ax.set_title(title or f"{inst.name}: makespan {self.makespan}")
        return ax


def validate_schedule(schedule: Schedule, instance: Instance | None = None) -> ValidationResult:
    """Check a schedule against an instance without using the simulation engine.

    By default it is checked against ``schedule.instance.original`` (the unreduced
    problem). Checks: one valid mode per job, non-negative starts, finish = start +
    duration (nominal duration unless the schedule is stochastic), precedence,
    renewable capacity in every time unit, and non-renewable totals.
    """
    sched = schedule.to_original()
    inst = instance if instance is not None else sched.instance
    errors: list[str] = []
    n = inst.n_jobs
    start = np.asarray(sched.start, np.int64)
    finish = np.asarray(sched.finish, np.int64)
    mode = np.asarray(sched.mode, np.int64)
    dur = np.asarray(sched.duration, np.int64)
    if not (len(start) == len(finish) == len(mode) == n):
        return ValidationResult([f"schedule has {len(start)} jobs, instance has {n}"])
    if np.any(mode < 0) or np.any(mode >= inst.n_modes):
        return ValidationResult(["mode index out of range"])
    bad = np.flatnonzero(inst.mode_job[mode] != np.arange(n))
    errors += [f"job {j + 1}: mode does not belong to the job" for j in bad]
    errors += [f"job {j + 1}: negative start {start[j]}" for j in np.flatnonzero(start < 0)]
    errors += [
        f"job {j + 1}: finish {finish[j]} != start {start[j]} + duration {dur[j]}"
        for j in np.flatnonzero(finish != start + dur)
    ]
    if not sched.stochastic:
        nominal = inst.duration[mode]
        errors += [
            f"job {j + 1}: duration {dur[j]} != mode duration {nominal[j]}"
            for j in np.flatnonzero(dur != nominal)
        ]
    for j in range(n):
        for s in inst.successors(j):
            if finish[j] > start[s]:
                errors.append(f"precedence {j + 1}->{s + 1}: finish {finish[j]} > start {start[s]}")
    horizon = int(finish.max()) if n else 0
    if inst.n_renewable and horizon > 0:
        usage = np.zeros((horizon + 1, inst.n_renewable), np.int64)
        dem = inst.r_demand[mode].astype(np.int64)
        for j in range(n):
            if finish[j] > start[j]:
                usage[start[j]] += dem[j]
                usage[finish[j]] -= dem[j]
        usage = np.cumsum(usage, axis=0)[:horizon]
        over = np.argwhere(usage > inst.r_cap)
        for t, r in over[:20]:
            errors.append(
                f"renewable {inst.resource_names[r]} over capacity at t={t}: "
                f"{usage[t, r]} > {inst.r_cap[r]}"
            )
    if inst.n_nonrenewable:
        used = inst.n_demand[mode].astype(np.int64).sum(axis=0)
        for r in np.flatnonzero(used > inst.n_cap):
            name = inst.resource_names[inst.n_renewable + r]
            errors.append(f"non-renewable {name}: {used[r]} > {inst.n_cap[r]}")
    return ValidationResult(errors)
