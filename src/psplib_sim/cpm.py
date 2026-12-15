"""Critical path method (CPM): ES, EF, LS, LF and total float (TF) for every task.

Classic CPM uses precedence only and ignores resources. For multi-mode jobs a
duration must be picked per job (``mode_basis``). The static version starts at time
0 with nothing scheduled; :meth:`psplib_sim.Simulator.cpm` gives the dynamic version
from the current simulation state (started jobs fixed, the rest not before ``t``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._kernels.cpm import cpm_pass

if TYPE_CHECKING:
    from .instance import Instance

__all__ = ["CPMResult", "compute_cpm", "job_durations"]


@dataclass(frozen=True)
class CPMResult:
    """Earliest/latest start/finish times and total float per job (float64 arrays)."""

    es: np.ndarray
    ef: np.ndarray
    ls: np.ndarray
    lf: np.ndarray
    length: float
    """Project length: the largest earliest finish."""

    @property
    def tf(self) -> np.ndarray:
        """Total float ``LS - ES``."""
        return self.ls - self.es

    @property
    def critical(self) -> np.ndarray:
        """bool mask of jobs with zero total float."""
        return np.abs(self.tf) < 1e-9

    @property
    def critical_jobs(self) -> np.ndarray:
        """Indices of critical jobs, ordered by earliest start."""
        idx = np.flatnonzero(self.critical)
        return idx[np.lexsort((idx, self.es[idx]))]

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"ES": self.es, "EF": self.ef, "LS": self.ls, "LF": self.lf, "TF": self.tf}


def job_durations(instance: Instance, mode_basis: str | Sequence[int] = "min") -> np.ndarray:
    """Duration of each job under ``mode_basis``.

    ``"min"`` (shortest mode), ``"max"``, ``"mean"``, or a sequence giving one global
    mode index per job.
    """
    if isinstance(mode_basis, str):
        if mode_basis == "min":
            return instance.min_duration.astype(np.float64)
        if mode_basis == "max":
            return instance.max_duration.astype(np.float64)
        if mode_basis == "mean":
            sums = np.add.reduceat(instance.duration.astype(np.float64), instance.job_mode_ptr[:-1])
            return sums / instance.n_modes_per_job
        raise ValueError(f"unknown mode_basis {mode_basis!r}; use 'min', 'max', 'mean' or modes")
    modes = np.asarray(mode_basis, dtype=np.int64)
    if modes.shape != (instance.n_jobs,):
        raise ValueError("an explicit mode_basis needs one global mode index per job")
    if np.any(instance.mode_job[modes] != np.arange(instance.n_jobs)):
        raise ValueError("explicit modes must belong to their jobs")
    return instance.duration[modes].astype(np.float64)


def compute_cpm(
    instance: Instance,
    mode_basis: str | Sequence[int] = "min",
    deadline: float | None = None,
    *,
    durations: np.ndarray | None = None,
    release: np.ndarray | float | None = None,
    fixed_start: np.ndarray | None = None,
) -> CPMResult:
    """Run CPM on ``instance``.

    Parameters
    ----------
    mode_basis : "min" | "max" | "mean" | sequence of global mode indices
        Which duration to use per job (ignored where ``durations`` is given).
    deadline : float, optional
        Project deadline for the backward pass. Default: the CPM project length, so
        critical jobs have TF = 0 and every TF is >= 0.
    durations : float64[n_jobs], optional
        Explicit duration per job (overrides ``mode_basis``).
    release : float or float64[n_jobs], optional
        Earliest allowed start per job (e.g. the current time). Default 0.
    fixed_start : float64[n_jobs], optional
        Start times of jobs that are already started; NaN for the others.
    """
    n = instance.n_jobs
    dur = (
        job_durations(instance, mode_basis)
        if durations is None
        else np.asarray(durations, dtype=np.float64)
    )
    if release is None:
        rel = np.zeros(n, np.float64)
    else:
        rel = np.broadcast_to(np.asarray(release, dtype=np.float64), (n,)).copy()
    if fixed_start is None:
        fixed = np.zeros(n, np.bool_)
        fes = np.zeros(n, np.float64)
    else:
        fes = np.asarray(fixed_start, dtype=np.float64)
        fixed = ~np.isnan(fes)
        fes = np.where(fixed, fes, 0.0)
    es, ef, ls, lf, length = cpm_pass(
        instance.topo,
        instance.succ_ptr,
        instance.succ_idx,
        instance.pred_ptr,
        instance.pred_idx,
        np.ascontiguousarray(dur),
        rel,
        fixed,
        fes,
        -1.0 if deadline is None else float(deadline),
    )
    return CPMResult(es=es, ef=ef, ls=ls, lf=lf, length=float(length))
