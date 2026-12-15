"""Discrete-event simulation engine for (multi-mode) RCPSP.

Two schemes share one interface:

* ``"parallel"`` (default): a clock ``t``. An action starts one mode of an eligible
  job *now*, or is ``WAIT``, which skips to the next time a job finishes. WAIT is
  allowed whenever a job is running, even if other jobs could start, so every
  active schedule (and thus an optimal one) can be built.
* ``"serial"``: serial schedule generation. An action picks an eligible job (all
  predecessors scheduled) and mode, which is placed at its earliest precedence- and
  resource-feasible time. No clock, no WAIT.

Actions are integers: ``0 .. n_modes-1`` start that global mode, ``n_modes`` is
WAIT (:attr:`Simulator.WAIT`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from ._kernels import layout as L
from ._kernels import step as K
from ._kernels.features import dynamic_cpm
from .cpm import CPMResult, job_durations
from .durations import finalize_durations
from .schedule import Schedule

if TYPE_CHECKING:
    from .instance import Instance

__all__ = ["IllegalActionError", "JobStatus", "Simulator"]


class JobStatus(IntEnum):
    WAITING = L.WAITING  #: some predecessor is not finished (serial: not scheduled)
    ELIGIBLE = L.ELIGIBLE  #: all predecessors done; can be started when resources allow
    RUNNING = L.RUNNING  #: started, not finished (parallel scheme only)
    FINISHED = L.FINISHED  #: finished (serial: scheduled)


class IllegalActionError(ValueError):
    """The action is not legal in the current state."""


_NR_MODES = {"none": L.NR_NONE, "bound": L.NR_BOUND, "exact": L.NR_EXACT}


def _kernel_buffer(inst: Instance) -> np.ndarray:
    ib = inst.__dict__.get("_kernel_ib")
    if ib is None:
        ib = L.build_instance_buffer(inst)
        inst.__dict__["_kernel_ib"] = ib
    return ib


def resolve_nr_mode(inst: Instance, nr_check: str) -> int:
    if inst.n_nonrenewable == 0:
        return L.NR_NONE
    if nr_check == "auto":
        if inst.n_nonrenewable < 2:
            return L.NR_BOUND
        size = 1
        for c in inst.n_cap[:-1]:
            size *= int(c) + 1
        return L.NR_EXACT if size <= L.NR_TABLE_MAX else L.NR_BOUND
    if nr_check not in _NR_MODES:
        raise ValueError(f"nr_check must be 'auto', 'exact', 'bound' or 'none', got {nr_check!r}")
    mode = _NR_MODES[nr_check]
    if mode == L.NR_EXACT and inst.n_nonrenewable < 2:
        return L.NR_BOUND  # the bound is exact with one resource
    return mode


class Simulator:
    """Simulation state for one instance.

    Parameters
    ----------
    instance : Instance
    scheme : "parallel" | "serial"
    nr_check : "auto" | "exact" | "bound" | "none"
        How modes are masked so that non-renewable budgets can still be met:
        ``exact`` never leads to a dead end; ``bound`` is a fast necessary check;
        ``auto`` picks ``exact`` when its table is small enough.
    duration_sampler : callable, optional
        ``sampler(instance, rng) -> durations[n_modes]`` drawn at every reset
        (parallel scheme only). Default: nominal durations.
    auto_skip : bool
        Skip ahead automatically when nothing can start (default True).
    auto_forced : bool
        Apply an action automatically when it is the only legal one.
    seed : int, optional
        Seed for the duration sampler.
    """

    def __init__(
        self,
        instance: Instance,
        scheme: str = "parallel",
        nr_check: str = "auto",
        duration_sampler: Callable[[Instance, np.random.Generator], np.ndarray] | None = None,
        auto_skip: bool = True,
        auto_forced: bool = False,
        seed: int | None = None,
    ) -> None:
        if scheme not in ("parallel", "serial"):
            raise ValueError("scheme must be 'parallel' or 'serial'")
        if scheme == "serial" and duration_sampler is not None:
            raise ValueError(
                "the serial scheme needs known durations; use 'parallel' with a sampler"
            )
        self.instance = instance
        self.scheme = scheme
        self.duration_sampler = duration_sampler
        self._ib = _kernel_buffer(instance)
        code = L.SCHEME_SERIAL if scheme == "serial" else L.SCHEME_PARALLEL
        sb = L.new_state_buffer(instance, code)
        sb[L.S_NRMODE] = resolve_nr_mode(instance, nr_check)
        sb[L.S_AUTO_SKIP] = int(auto_skip)
        sb[L.S_AUTO_FORCED] = int(auto_forced)
        self._sb = sb
        self._sb0: np.ndarray | None = None
        self._rng = np.random.default_rng(seed)
        self.nr_feasible = True
        self.reset()

    # ------------------------------------------------------------------ episode
    @property
    def WAIT(self) -> int:
        """Action id of WAIT (= number of modes)."""
        return self.instance.n_modes

    def reset(self, seed: int | None = None) -> None:
        """Back to time 0 (draws new durations when a sampler is set)."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.duration_sampler is None and self._sb0 is not None:
            K.copy_into(self._sb, self._sb0)
            return
        off = int(self._sb[L.S_O_ADUR])
        m = self.instance.n_modes
        if self.duration_sampler is None:
            self._sb[off : off + m] = self.instance.duration
        else:
            d = finalize_durations(self.instance, self.duration_sampler(self.instance, self._rng))
            self._sb[off : off + m] = d
        self.nr_feasible = bool(K.reset_state(self._ib, self._sb))
        if self.duration_sampler is None:
            self._sb0 = self._sb.copy()

    def step(self, action: int) -> int:
        """Apply ``action``; returns the time advanced. Raises on illegal actions."""
        dt = K.step(self._ib, self._sb, int(action))
        if dt < 0:
            raise IllegalActionError(self._illegal_reason(int(action)))
        return int(dt)

    def try_step(self, action: int) -> int:
        """Like :meth:`step` but returns -1 instead of raising."""
        return int(K.step(self._ib, self._sb, int(action)))

    def start(self, job: int, mode_number: int | None = None) -> int:
        """Start ``job`` (0-based) in mode ``mode_number`` (1-based; optional if one mode)."""
        modes = self.instance.modes_of(job)
        if mode_number is None:
            if len(modes) != 1:
                raise ValueError(f"job {job} has {len(modes)} modes; give mode_number")
            return self.step(modes.start)
        return self.step(self.instance.mode_index(job, mode_number))

    def wait(self) -> int:
        """Skip to the next completion time."""
        return self.step(self.WAIT)

    def _illegal_reason(self, action: int) -> str:
        if self.done:
            return "the episode is over"
        if not 0 <= action <= self.WAIT:
            return f"action {action} out of range 0..{self.WAIT}"
        if action == self.WAIT:
            return "WAIT is only legal while a job is running (parallel scheme)"
        j = int(self.instance.mode_job[action])
        st = JobStatus(int(self.status[j]))
        if st != JobStatus.ELIGIBLE:
            return f"job {j} is {st.name.lower()}, not eligible"
        return f"mode {action} of job {j} does not fit the free resources or budget now"

    # ------------------------------------------------------------------ state views
    def _view(self, slot: int, size: int) -> np.ndarray:
        off = int(self._sb[slot])
        v = self._sb[off : off + size]
        v = v.view()
        v.setflags(write=False)
        return v

    @property
    def t(self) -> int:
        """Current time (parallel scheme; 0 in the serial scheme)."""
        return int(self._sb[L.S_T])

    @property
    def done(self) -> bool:
        return bool(self._sb[L.S_DONE])

    @property
    def dead_end(self) -> bool:
        """True if the episode ended without a complete schedule."""
        return bool(self._sb[L.S_DEAD])

    @property
    def makespan(self) -> int:
        """Largest finish time so far (the makespan once done)."""
        return int(self._sb[L.S_MAKESPAN])

    @property
    def progress_time(self) -> int:
        """Clock (parallel) or current makespan (serial); ``dt`` is measured on this."""
        return int(K.progress_value(self._sb))

    @property
    def n_finished(self) -> int:
        return int(self._sb[L.S_NFIN])

    @property
    def n_started(self) -> int:
        return int(self._sb[L.S_NSCHED])

    @property
    def n_decisions(self) -> int:
        """Actions chosen by the agent (automatic moves excluded)."""
        return int(self._sb[L.S_STEPS])

    @property
    def status(self) -> np.ndarray:
        """int32[n_jobs] of :class:`JobStatus` values (read-only view)."""
        return self._view(L.S_O_STATUS, self.instance.n_jobs)

    @property
    def job_mode(self) -> np.ndarray:
        """Global mode index of each started job, -1 otherwise (read-only view)."""
        return self._view(L.S_O_MODE, self.instance.n_jobs)

    @property
    def start_times(self) -> np.ndarray:
        return self._view(L.S_O_START, self.instance.n_jobs)

    @property
    def finish_times(self) -> np.ndarray:
        """Finish time of finished jobs (running jobs: scheduled finish, hidden from
        observations when durations are stochastic), -1 for unstarted jobs."""
        return self._view(L.S_O_FINISH, self.instance.n_jobs)

    @property
    def free_capacity(self) -> np.ndarray:
        """Free renewable capacity now (parallel scheme)."""
        return self._view(L.S_O_FREER, self.instance.n_renewable)

    @property
    def budget_left(self) -> np.ndarray:
        """Remaining non-renewable budget."""
        return self._view(L.S_O_NRLEFT, self.instance.n_nonrenewable)

    @property
    def actual_durations(self) -> np.ndarray:
        """Durations used this episode (equal to nominal unless a sampler is set)."""
        return self._view(L.S_O_ADUR, self.instance.n_modes)

    @property
    def action_mask(self) -> np.ndarray:
        """bool[n_modes + 1]: legal actions (last entry is WAIT)."""
        return self._view(L.S_O_MASK, self.instance.n_modes + 1).astype(bool)

    def legal_actions(self) -> np.ndarray:
        return K.legal_actions(self._sb, self.instance.n_modes)

    @property
    def wait_allowed(self) -> bool:
        return bool(self._sb[L.S_WAIT_OK])

    @property
    def n_legal_starts(self) -> int:
        return int(self._sb[L.S_NLEGAL])

    def eligible_jobs(self) -> np.ndarray:
        off = int(self._sb[L.S_O_EDENSE])
        return np.sort(self._sb[off : off + int(self._sb[L.S_ELIG_N])])

    def running_jobs(self) -> np.ndarray:
        off = int(self._sb[L.S_O_RDENSE])
        return np.sort(self._sb[off : off + int(self._sb[L.S_RUN_N])])

    @property
    def nr_mode(self) -> str:
        """Non-renewable check in use: "none", "bound" or "exact"."""
        return {L.NR_NONE: "none", L.NR_BOUND: "bound", L.NR_EXACT: "exact"}[
            int(self._sb[L.S_NRMODE])
        ]

    @property
    def nr_exact_skipped(self) -> bool:
        """True if the exact non-renewable check fell back to the bound at some point."""
        return bool(self._sb[L.S_NR_EXACT_FAIL])

    # ------------------------------------------------------------------ clone / snapshot
    def clone(self) -> Simulator:
        """Independent copy (instance data shared; state copied with one memcpy)."""
        new = object.__new__(Simulator)
        new.__dict__.update(self.__dict__)
        new._sb = self._sb.copy()
        new._rng = np.random.default_rng()
        new._rng.bit_generator.state = self._rng.bit_generator.state
        return new

    def snapshot(self) -> np.ndarray:
        """Copy of the full state (a 1-D int32 array) for :meth:`restore`."""
        return self._sb.copy()

    def restore(self, snapshot: np.ndarray) -> None:
        if snapshot.shape != self._sb.shape:
            raise ValueError("snapshot belongs to a different simulator")
        K.copy_into(self._sb, snapshot)

    # ------------------------------------------------------------------ analysis
    def cpm(
        self, mode_basis: str | Sequence[int] = "min", deadline: float | None = None
    ) -> CPMResult:
        """CPM (ES/EF/LS/LF/TF per job) from the current state.

        Started jobs keep their actual start (and, once finished, their actual
        duration); unstarted jobs use ``mode_basis`` durations and cannot start before
        the current time. At reset this equals the static CPM of the instance.
        """
        basis = job_durations(self.instance, mode_basis)
        es, ef, ls, lf, length = dynamic_cpm(
            self._ib, self._sb, basis, -1.0 if deadline is None else float(deadline)
        )
        return CPMResult(es=es, ef=ef, ls=ls, lf=lf, length=float(length))

    def schedule(self, partial: bool = False) -> Schedule:
        """The schedule built so far. Without ``partial`` the episode must be complete."""
        if not partial and (not self.done or self.dead_end):
            raise RuntimeError("the episode is not complete; pass partial=True")
        mode = np.array(self.job_mode)
        start = np.array(self.start_times)
        finish = np.array(self.finish_times)
        dur = np.where(mode >= 0, self.actual_durations[np.maximum(mode, 0)], -1)
        if partial:
            running = self.status == JobStatus.RUNNING
            finish = np.where(running, -1, finish)
        return Schedule(self.instance, start, finish, mode, dur.astype(np.int32))

    def rollout(
        self,
        rule: str | np.ndarray = "lft",
        mode_rule: str = "shortest",
        passes: int = 1,
        alpha: float = 1.0,
        seed: int | None = None,
        apply: bool = False,
    ) -> int:
        """Finish the episode with a priority rule (on a copy unless ``apply``).

        Returns the best makespan over ``passes`` (first pass deterministic, the rest
        biased random sampling with exponent ``alpha``), or -1 if every pass hit a
        dead end. With ``apply=True`` this simulator ends in the best final state.
        """
        from .heuristics import run_rollouts

        ms, _, best = run_rollouts(self, rule, mode_rule, passes, alpha, seed)
        if apply and ms >= 0:
            K.copy_into(self._sb, best)
        return ms

    def __repr__(self) -> str:
        return (
            f"Simulator({self.instance.name!r}, scheme={self.scheme!r}, t={self.t}, "
            f"finished={self.n_finished}/{self.instance.n_jobs}, done={self.done})"
        )
