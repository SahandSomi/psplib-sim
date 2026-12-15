"""Problem data: one model for RCPSP (single mode) and MRCPSP (multi-mode).

Jobs are indexed ``0 .. n_jobs-1`` (file job number minus one). Modes of all jobs are
flattened into one global index ``0 .. n_modes-1``: the modes of job ``j`` are
``job_mode_ptr[j] .. job_mode_ptr[j+1]-1``. ``mode_number[m]`` is the 1-based mode
number of global mode ``m`` in the source file, which is what schedules report.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from ._kernels.cpm import topological_order, total_successors

if TYPE_CHECKING:
    from .cpm import CPMResult


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def _csr_transpose(n: int, ptr: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros(n + 1, np.int64)
    np.add.at(counts, idx.astype(np.int64) + 1, 1)
    tptr = np.cumsum(counts).astype(np.int32)
    tidx = np.empty(len(idx), np.int32)
    fill = tptr[:-1].astype(np.int64).copy()
    for j in range(n):
        for k in range(ptr[j], ptr[j + 1]):
            s = idx[k]
            tidx[fill[s]] = j
            fill[s] += 1
    return tptr, tidx


class InstanceError(ValueError):
    """Raised for malformed instance data."""


class Instance:
    """A (multi-mode) resource-constrained project scheduling instance.

    Single-mode RCPSP is the special case with one mode per job and no
    non-renewable resources. Create one with :func:`psplib_sim.load_instance`
    (PSPLIB files) or :meth:`Instance.from_data` (your own data).

    All arrays are read-only numpy arrays.

    Attributes
    ----------
    name : str
    n_jobs, n_modes, n_renewable, n_nonrenewable : int
    job_mode_ptr : int32[n_jobs+1]   offsets of each job's modes
    mode_job : int32[n_modes]        job of each global mode
    mode_number : int32[n_modes]     1-based mode number in the source data
    duration : int32[n_modes]
    r_demand : int32[n_modes, K]     renewable demand per period
    n_demand : int32[n_modes, L]     non-renewable consumption (whole project)
    r_cap : int32[K], n_cap : int32[L]
    succ_ptr, succ_idx, pred_ptr, pred_idx : int32  CSR successor/predecessor lists
    horizon : int                    upper bound on the makespan (sum of max durations)
    resource_names : tuple[str, ...] renewable names, then non-renewable names
    meta : dict                      file metadata (due date, MPM time, set, ...)
    parent : Instance | None         instance this one was reduced from (preprocessing)
    parent_mode : int32[n_modes] | None   global mode index in ``parent``
    """

    def __init__(
        self,
        *,
        name: str,
        job_mode_ptr: np.ndarray,
        mode_number: np.ndarray,
        duration: np.ndarray,
        r_demand: np.ndarray,
        n_demand: np.ndarray,
        r_cap: np.ndarray,
        n_cap: np.ndarray,
        succ_ptr: np.ndarray,
        succ_idx: np.ndarray,
        horizon: int | None = None,
        resource_names: Sequence[str] | None = None,
        meta: dict[str, Any] | None = None,
        parent: Instance | None = None,
        parent_mode: np.ndarray | None = None,
        parent_nres: np.ndarray | None = None,
    ) -> None:
        jmp = np.asarray(job_mode_ptr, np.int32)
        n = len(jmp) - 1
        if n < 1:
            raise InstanceError("an instance needs at least one job")
        if jmp[0] != 0 or np.any(np.diff(jmp) < 1):
            raise InstanceError("every job needs at least one mode")
        m_total = int(jmp[-1])
        dur = np.asarray(duration, np.int32).reshape(-1)
        rcap = np.asarray(r_cap, np.int32).reshape(-1)
        ncap = np.asarray(n_cap, np.int32).reshape(-1)
        k, l = len(rcap), len(ncap)
        rdem = np.asarray(r_demand, np.int32).reshape(m_total, k)
        ndem = np.asarray(n_demand, np.int32).reshape(m_total, l)
        if len(dur) != m_total or len(mode_number) != m_total:
            raise InstanceError("duration/mode_number length must equal the number of modes")
        if np.any(dur < 0) or np.any(rdem < 0) or np.any(ndem < 0):
            raise InstanceError("durations and demands must be non-negative")
        if np.any(rcap < 0) or np.any(ncap < 0):
            raise InstanceError("capacities must be non-negative")
        sptr = np.asarray(succ_ptr, np.int32)
        sidx = np.asarray(succ_idx, np.int32)
        if len(sptr) != n + 1 or sptr[0] != 0 or sptr[-1] != len(sidx):
            raise InstanceError("bad successor CSR arrays")
        if len(sidx) and (sidx.min() < 0 or sidx.max() >= n):
            raise InstanceError("successor index out of range")
        for j in range(n):
            if np.any(sidx[sptr[j] : sptr[j + 1]] == j):
                raise InstanceError(f"job {j} lists itself as a successor")
        mode_job = np.repeat(np.arange(n, dtype=np.int32), np.diff(jmp)).astype(np.int32)

        self.name = str(name)
        self.n_jobs = n
        self.n_modes = m_total
        self.n_renewable = k
        self.n_nonrenewable = l
        self.job_mode_ptr = _ro(jmp)
        self.mode_job = _ro(mode_job)
        self.mode_number = _ro(np.asarray(mode_number, np.int32))
        self.duration = _ro(dur)
        self.r_demand = _ro(rdem)
        self.n_demand = _ro(ndem)
        self.r_cap = _ro(rcap)
        self.n_cap = _ro(ncap)
        self.succ_ptr = _ro(sptr)
        self.succ_idx = _ro(sidx)
        pptr, pidx = _csr_transpose(n, sptr, sidx)
        self.pred_ptr = _ro(pptr)
        self.pred_idx = _ro(pidx)
        topo, ok = topological_order(n, self.succ_ptr, self.succ_idx)
        if not ok:
            raise InstanceError("the precedence graph has a cycle")
        self.topo = _ro(topo)
        maxd = np.maximum.reduceat(dur, jmp[:-1]) if m_total else np.zeros(n, np.int32)
        self.horizon = int(horizon) if horizon is not None else int(maxd.sum())
        if resource_names is None:
            resource_names = [f"R{i + 1}" for i in range(k)] + [f"N{i + 1}" for i in range(l)]
        if len(resource_names) != k + l:
            raise InstanceError("resource_names must have one entry per resource")
        self.resource_names = tuple(resource_names)
        self.meta: dict[str, Any] = dict(meta or {})
        self.parent = parent
        self.parent_mode = None if parent_mode is None else _ro(np.asarray(parent_mode, np.int32))
        self.parent_nres = None if parent_nres is None else _ro(np.asarray(parent_nres, np.int32))

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_data(
        cls,
        modes: Sequence[Sequence[tuple[int, Sequence[int], Sequence[int]]]],
        successors: Sequence[Sequence[int]],
        r_cap: Sequence[int],
        n_cap: Sequence[int] = (),
        *,
        name: str = "instance",
        **kwargs: Any,
    ) -> Instance:
        """Build an instance from plain Python data (0-based job indices).

        ``modes[j]`` is a list of ``(duration, renewable_demands, nonrenewable_demands)``
        tuples for job ``j``; ``successors[j]`` lists the jobs that may start only after
        ``j`` has finished.

        >>> inst = Instance.from_data(
        ...     modes=[[(0, [0], [])], [(3, [2], [])], [(2, [1], [])], [(0, [0], [])]],
        ...     successors=[[1, 2], [3], [3], []],
        ...     r_cap=[2],
        ... )
        """
        if len(successors) != len(modes):
            raise InstanceError("modes and successors must have one entry per job")
        k, l = len(r_cap), len(n_cap)
        ptr = [0]
        dur, rdem, ndem, num = [], [], [], []
        for job_modes in modes:
            for i, (d, r, q) in enumerate(job_modes):
                if len(r) != k or len(q) != l:
                    raise InstanceError("demand vectors must match the number of resources")
                dur.append(d)
                rdem.append(list(r))
                ndem.append(list(q))
                num.append(i + 1)
            ptr.append(len(dur))
        sptr = [0]
        sidx: list[int] = []
        for succ in successors:
            sidx.extend(sorted(set(int(s) for s in succ)))
            sptr.append(len(sidx))
        m = len(dur)
        return cls(
            name=name,
            job_mode_ptr=np.array(ptr),
            mode_number=np.array(num),
            duration=np.array(dur),
            r_demand=np.array(rdem, dtype=np.int32).reshape(m, k),
            n_demand=np.array(ndem, dtype=np.int32).reshape(m, l),
            r_cap=np.array(r_cap),
            n_cap=np.array(n_cap),
            succ_ptr=np.array(sptr),
            succ_idx=np.array(sidx, dtype=np.int32),
            **kwargs,
        )

    # ------------------------------------------------------------------ basic views
    @property
    def n_resources(self) -> int:
        return self.n_renewable + self.n_nonrenewable

    @property
    def problem(self) -> str:
        """``"sm"`` (single mode, no non-renewables) or ``"mm"``."""
        single = self.n_modes == self.n_jobs and self.n_nonrenewable == 0
        return "sm" if single else "mm"

    @property
    def original(self) -> Instance:
        """The unreduced instance (itself unless produced by preprocessing)."""
        inst = self
        while inst.parent is not None:
            inst = inst.parent
        return inst

    def modes_of(self, job: int) -> range:
        """Global mode indices of ``job``."""
        return range(int(self.job_mode_ptr[job]), int(self.job_mode_ptr[job + 1]))

    def mode_index(self, job: int, mode_number: int) -> int:
        """Global mode index of ``job``'s mode with 1-based ``mode_number``."""
        for m in self.modes_of(job):
            if self.mode_number[m] == mode_number:
                return m
        raise KeyError(f"job {job} has no mode {mode_number}")

    def successors(self, job: int) -> np.ndarray:
        return self.succ_idx[self.succ_ptr[job] : self.succ_ptr[job + 1]]

    def predecessors(self, job: int) -> np.ndarray:
        return self.pred_idx[self.pred_ptr[job] : self.pred_ptr[job + 1]]

    # ------------------------------------------------------------------ derived data
    @cached_property
    def n_modes_per_job(self) -> np.ndarray:
        return _ro(np.diff(self.job_mode_ptr).astype(np.int32))

    @cached_property
    def max_modes_per_job(self) -> int:
        return int(self.n_modes_per_job.max())

    @cached_property
    def min_duration(self) -> np.ndarray:
        return _ro(np.minimum.reduceat(self.duration, self.job_mode_ptr[:-1]).astype(np.int32))

    @cached_property
    def max_duration(self) -> np.ndarray:
        return _ro(np.maximum.reduceat(self.duration, self.job_mode_ptr[:-1]).astype(np.int32))

    @cached_property
    def is_dummy(self) -> np.ndarray:
        """Jobs with a single mode of zero duration and zero demand (source/sink)."""
        one = self.n_modes_per_job == 1
        m0 = self.job_mode_ptr[:-1]
        zero = (self.duration[m0] == 0) & ~np.any(self.r_demand[m0] > 0, axis=1)
        zero &= ~np.any(self.n_demand[m0] > 0, axis=1)
        return _ro(one & zero)

    @cached_property
    def min_n_demand(self) -> np.ndarray:
        """int32[n_jobs, L]: per job, the smallest consumption of each non-renewable
        over its executable modes (over all modes if none is executable)."""
        if self.n_nonrenewable == 0:
            return _ro(np.zeros((self.n_jobs, 0), np.int32))
        starts = self.job_mode_ptr[:-1]
        big = np.iinfo(np.int32).max
        q = np.where(self.mode_executable[:, None], self.n_demand, big)
        mins = np.minimum.reduceat(q, starts, axis=0)
        fallback = np.minimum.reduceat(self.n_demand, starts, axis=0)
        return _ro(np.where(mins == big, fallback, mins).astype(np.int32))

    @cached_property
    def mode_executable(self) -> np.ndarray:
        """bool[n_modes]: renewable demand fits capacity and consumption fits budget."""
        ok = np.all(self.r_demand <= self.r_cap, axis=1)
        ok &= np.all(self.n_demand <= self.n_cap, axis=1)
        return _ro(ok)

    @cached_property
    def n_successors(self) -> np.ndarray:
        return _ro(np.diff(self.succ_ptr).astype(np.int32))

    @cached_property
    def n_predecessors(self) -> np.ndarray:
        return _ro(np.diff(self.pred_ptr).astype(np.int32))

    @cached_property
    def total_successors(self) -> np.ndarray:
        """Number of direct and indirect successors of each job (MTS rule)."""
        return _ro(total_successors(self.topo, self.succ_ptr, self.succ_idx))

    @cached_property
    def grpw(self) -> np.ndarray:
        """Rank positional weight: own min duration plus that of direct successors."""
        d = self.min_duration.astype(np.int64)
        w = d.copy()
        for j in range(self.n_jobs):
            w[j] += d[self.successors(j)].sum()
        return _ro(w)

    @cached_property
    def horizon_bound(self) -> int:
        """Sum of each job's longest mode: no serial-SGS schedule is longer."""
        return int(self.max_duration.astype(np.int64).sum())

    def cpm(
        self, mode_basis: str | Sequence[int] = "min", deadline: float | None = None
    ) -> CPMResult:
        """Static CPM (time 0, nothing scheduled). See :func:`psplib_sim.compute_cpm`."""
        from .cpm import compute_cpm

        return compute_cpm(self, mode_basis=mode_basis, deadline=deadline)

    @cached_property
    def critical_path_length(self) -> int:
        """CPM project length with every job in its shortest mode."""
        return round(self.cpm("min").length)

    @cached_property
    def energy_bound(self) -> int:
        """max over renewables of ceil(sum_j min_m d*r / capacity)."""
        best = 0
        for k in range(self.n_renewable):
            cap = int(self.r_cap[k])
            work = (self.duration.astype(np.int64) * self.r_demand[:, k]).astype(np.int64)
            per_job = np.minimum.reduceat(work, self.job_mode_ptr[:-1])
            total = int(per_job.sum())
            if total == 0:
                continue
            if cap <= 0:
                return np.iinfo(np.int32).max
            best = max(best, -(-total // cap))
        return best

    @cached_property
    def lb(self) -> int:
        """Lower bound on the makespan: max(critical path, energy bound), at least 1."""
        return max(1, self.critical_path_length, self.energy_bound)

    # ------------------------------------------------------------------ misc
    def summary(self) -> str:
        caps = [*self.r_cap.tolist(), *self.n_cap.tolist()]
        lines = [
            f"Instance {self.name!r} ({self.problem}): {self.n_jobs} jobs, {self.n_modes} modes, "
            f"{self.n_renewable} renewable + {self.n_nonrenewable} non-renewable resources",
            f"  capacities: {dict(zip(self.resource_names, caps, strict=True))}",
            f"  horizon {self.horizon}, critical path {self.critical_path_length}, LB {self.lb}",
        ]
        for key in ("set", "parameter", "instance_number", "best_known", "optimal"):
            if key in self.meta:
                lines.append(f"  {key}: {self.meta[key]}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Instance(name={self.name!r}, jobs={self.n_jobs}, modes={self.n_modes}, "
            f"R={self.n_renewable}, N={self.n_nonrenewable})"
        )
