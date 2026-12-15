"""Size-independent graph observations, padding and batching.

An observation is a heterogeneous graph whose size follows the instance:

* job nodes ``job_x[n_jobs, F_job]``
* mode nodes ``mode_x[n_modes, F_mode]`` (the actions: start this mode now)
* resource nodes ``resource_x[K + L, F_res]`` (renewable first, then non-renewable)
* ``global_x[F_global]`` and ``action_mask[n_modes + 1]`` (last entry: WAIT)

The static structure (edges, demand weights, mode -> job map) is a
:class:`StaticGraph`, built once per instance and shared by every observation.
All features are ratios (normalised by capacities or the lower bound ``LB``), so
they mean the same for 30 or 120 jobs and for any number of resources.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ._kernels.features import N_GLOBAL, N_JOB_BASE, N_JOB_CPM, N_MODE, N_RES, fill_features

if TYPE_CHECKING:
    from .engine import Simulator
    from .instance import Instance

__all__ = [
    "GLOBAL_FEATURES",
    "JOB_CPM_FEATURES",
    "JOB_FEATURES",
    "MODE_FEATURES",
    "RESOURCE_FEATURES",
    "Batch",
    "Observation",
    "ObservationBuilder",
    "PaddedObservation",
    "StaticGraph",
    "collate",
]

JOB_FEATURES = (
    "status_waiting",
    "status_eligible",
    "status_running",
    "status_finished",
    "progress",  # elapsed / nominal duration (running), 1 if finished
    "remaining_over_lb",  # nominal time left (running) or basis duration (unstarted) / LB
    "successors_ratio",  # direct successors / max in instance
    "predecessors_ratio",
    "total_successors_ratio",  # transitive successors / (n_jobs - 1)
    "modes_ratio",  # modes of this job / max modes per job
    "is_dummy",
    "startable_now",  # eligible with at least one legal mode
)
JOB_CPM_FEATURES = ("es_minus_t", "ef_minus_t", "ls_minus_t", "lf_minus_t", "total_float")
"""Dynamic CPM values relative to the clock, divided by LB (``cpm=True`` only)."""
MODE_FEATURES = (
    "duration_over_lb",
    "duration_over_job_max",
    "legal_now",
    "nonrenewable_ok",  # budget can still be met if this mode is chosen
    "chosen",  # the job was started in this mode
    "mean_renewable_ratio",  # mean over renewables of demand / capacity
    "max_renewable_ratio",
    "mean_nonrenewable_ratio",
    "max_nonrenewable_ratio",
    "fits_now",  # renewable demand <= free capacity now
)
RESOURCE_FEATURES = (
    "is_renewable",
    "is_nonrenewable",
    "available_ratio",  # renewable: free/capacity now; non-renewable: budget left/capacity
    "pending_ratio",  # renewable: min work of unstarted jobs/(cap*LB); N: min need/cap
    "load_or_slack",  # renewable: work still running/(cap*LB); N: (left - need)/cap
)
GLOBAL_FEATURES = (
    "time_over_lb",
    "fraction_finished",
    "fraction_started",
    "fraction_eligible",
    "wait_allowed",
    "is_serial",
    "fraction_modes_legal",
)

assert len(JOB_FEATURES) == N_JOB_BASE and len(JOB_CPM_FEATURES) == N_JOB_CPM
assert len(MODE_FEATURES) == N_MODE and len(RESOURCE_FEATURES) == N_RES
assert len(GLOBAL_FEATURES) == N_GLOBAL


@dataclass(frozen=True)
class StaticGraph:
    """Structure of one instance (int64 indices, float32 weights)."""

    n_jobs: int
    n_modes: int
    n_renewable: int
    n_nonrenewable: int
    lb: int
    prec_edges: np.ndarray  #: [2, E] job -> successor job
    mode_job: np.ndarray  #: [M] job of each mode node
    mode_number: np.ndarray  #: [M] 1-based mode number in the source file
    mode_res_edges: np.ndarray  #: [2, Q] (mode, resource) for every non-zero demand
    mode_res_weight: np.ndarray  #: [Q] demand / capacity
    resource_type: np.ndarray  #: [K+L] 0 renewable, 1 non-renewable
    name: str = ""

    @property
    def n_resources(self) -> int:
        return self.n_renewable + self.n_nonrenewable

    @classmethod
    def from_instance(cls, inst: Instance) -> StaticGraph:
        cached = inst.__dict__.get("_static_graph")
        if cached is not None:
            return cached
        src = np.repeat(np.arange(inst.n_jobs), np.diff(inst.succ_ptr))
        prec = np.stack([src, inst.succ_idx.astype(np.int64)]).astype(np.int64)
        dem = np.concatenate([inst.r_demand, inst.n_demand], axis=1).astype(np.float64)
        cap = np.concatenate([inst.r_cap, inst.n_cap]).astype(np.float64)
        mi, ri = np.nonzero(dem)
        w = dem[mi, ri] / np.maximum(cap[ri], 1.0)
        rtype = np.concatenate(
            [np.zeros(inst.n_renewable, np.int8), np.ones(inst.n_nonrenewable, np.int8)]
        )
        g = cls(
            n_jobs=inst.n_jobs,
            n_modes=inst.n_modes,
            n_renewable=inst.n_renewable,
            n_nonrenewable=inst.n_nonrenewable,
            lb=inst.lb,
            prec_edges=_ro(prec),
            mode_job=_ro(inst.mode_job.astype(np.int64)),
            mode_number=_ro(inst.mode_number.astype(np.int64)),
            mode_res_edges=_ro(np.stack([mi, ri]).astype(np.int64)),
            mode_res_weight=_ro(w.astype(np.float32)),
            resource_type=_ro(rtype),
            name=inst.name,
        )
        inst.__dict__["_static_graph"] = g
        return g


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


@dataclass
class Observation:
    """One state. Feature arrays are ``None`` when the env uses ``obs_level="mask"``."""

    action_mask: np.ndarray
    graph: StaticGraph
    job_x: np.ndarray | None = None
    mode_x: np.ndarray | None = None
    resource_x: np.ndarray | None = None
    global_x: np.ndarray | None = None

    @property
    def n_actions(self) -> int:
        return self.graph.n_modes + 1

    @property
    def wait_action(self) -> int:
        return self.graph.n_modes

    @property
    def legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.action_mask)

    def to_padded(
        self, max_jobs: int, max_modes_per_job: int, max_resources: int
    ) -> PaddedObservation:
        """Fixed-size arrays (zero padded) plus masks, for MLP-style models.

        Padded action ``j * max_modes_per_job + i`` is the i-th mode of job j; the last
        padded action (``max_jobs * max_modes_per_job``) is WAIT. Use
        :meth:`PaddedObservation.to_env_action` to map back.
        """
        g = self.graph
        if self.job_x is None or self.mode_x is None or self.resource_x is None:
            raise ValueError("to_padded needs a full observation (obs_level='graph')")
        if g.n_jobs > max_jobs or g.n_resources > max_resources:
            raise ValueError("instance is larger than the padding")
        counts = np.bincount(g.mode_job, minlength=g.n_jobs)
        if counts.max() > max_modes_per_job:
            raise ValueError("a job has more modes than max_modes_per_job")
        ptr = np.concatenate([[0], np.cumsum(counts)])
        local = np.arange(g.n_modes) - ptr[g.mode_job]
        slot = g.mode_job * max_modes_per_job + local
        fj, fm, fr = self.job_x.shape[1], self.mode_x.shape[1], self.resource_x.shape[1]
        job_x = np.zeros((max_jobs, fj), np.float32)
        job_x[: g.n_jobs] = self.job_x
        job_mask = np.zeros(max_jobs, bool)
        job_mask[: g.n_jobs] = True
        mode_x = np.zeros((max_jobs * max_modes_per_job, fm), np.float32)
        mode_x[slot] = self.mode_x
        mode_mask = np.zeros(max_jobs * max_modes_per_job, bool)
        mode_mask[slot] = True
        res_x = np.zeros((max_resources, fr), np.float32)
        res_x[: g.n_resources] = self.resource_x
        res_mask = np.zeros(max_resources, bool)
        res_mask[: g.n_resources] = True
        adj = np.zeros((max_jobs, max_jobs), bool)
        adj[g.prec_edges[0], g.prec_edges[1]] = True
        demand = np.zeros((max_jobs * max_modes_per_job, max_resources), np.float32)
        demand[slot[g.mode_res_edges[0]], g.mode_res_edges[1]] = g.mode_res_weight
        amask = np.zeros(max_jobs * max_modes_per_job + 1, bool)
        amask[slot] = self.action_mask[:-1]
        amask[-1] = self.action_mask[-1]
        env_action = np.full(max_jobs * max_modes_per_job + 1, -1, np.int64)
        env_action[slot] = np.arange(g.n_modes)
        env_action[-1] = g.n_modes
        shape3 = (max_jobs, max_modes_per_job)
        return PaddedObservation(
            job_x=job_x,
            job_mask=job_mask,
            mode_x=mode_x.reshape(*shape3, fm),
            mode_mask=mode_mask.reshape(shape3),
            resource_x=res_x,
            resource_mask=res_mask,
            global_x=np.asarray(self.global_x, np.float32).copy(),
            adjacency=adj,
            demand=demand.reshape(*shape3, max_resources),
            action_mask=amask,
            env_action=env_action,
        )


@dataclass
class PaddedObservation:
    """Fixed-size view of an :class:`Observation` (see ``Observation.to_padded``)."""

    job_x: np.ndarray  #: [max_jobs, F_job]
    job_mask: np.ndarray  #: [max_jobs]
    mode_x: np.ndarray  #: [max_jobs, max_modes, F_mode]
    mode_mask: np.ndarray  #: [max_jobs, max_modes]
    resource_x: np.ndarray  #: [max_res, F_res]
    resource_mask: np.ndarray  #: [max_res]
    global_x: np.ndarray  #: [F_global]
    adjacency: np.ndarray  #: [max_jobs, max_jobs] precedence
    demand: np.ndarray  #: [max_jobs, max_modes, max_res] demand / capacity
    action_mask: np.ndarray  #: [max_jobs * max_modes + 1]
    env_action: np.ndarray  #: padded action -> env action (-1 for padding)

    def to_env_action(self, padded_action: int) -> int:
        a = int(self.env_action[padded_action])
        if a < 0:
            raise ValueError(f"padded action {padded_action} is padding")
        return a


@dataclass
class Batch:
    """Several observations of possibly different sizes concatenated (PyG style).

    Node arrays are stacked; ``*_batch`` give the graph of every node; edge indices
    are offset into the stacked arrays. Actions of graph ``g`` are
    ``action_ptr[g] .. action_ptr[g+1]-1`` in ``action_mask`` (the last one is WAIT).
    """

    job_x: np.ndarray
    mode_x: np.ndarray
    resource_x: np.ndarray
    global_x: np.ndarray
    job_batch: np.ndarray
    mode_batch: np.ndarray
    resource_batch: np.ndarray
    prec_edges: np.ndarray
    mode_job: np.ndarray
    mode_res_edges: np.ndarray
    mode_res_weight: np.ndarray
    action_mask: np.ndarray
    action_ptr: np.ndarray
    num_graphs: int
    extra: dict = field(default_factory=dict)

    def split_action(self, flat_action: int) -> tuple[int, int]:
        """Flat index into ``action_mask`` -> (graph index, env action of that graph)."""
        g = int(np.searchsorted(self.action_ptr, flat_action, side="right") - 1)
        return g, int(flat_action - self.action_ptr[g])


def collate(observations: list[Observation]) -> Batch:
    """Concatenate observations of different sizes into one :class:`Batch`."""
    if not observations:
        raise ValueError("collate needs at least one observation")
    for o in observations:
        if o.job_x is None:
            raise ValueError("collate needs full observations (obs_level='graph')")
    gs = [o.graph for o in observations]
    nj = np.array([g.n_jobs for g in gs])
    nm = np.array([g.n_modes for g in gs])
    nr = np.array([g.n_resources for g in gs])
    joff = np.concatenate([[0], np.cumsum(nj)[:-1]])
    moff = np.concatenate([[0], np.cumsum(nm)[:-1]])
    roff = np.concatenate([[0], np.cumsum(nr)[:-1]])
    aptr = np.concatenate([[0], np.cumsum(nm + 1)])
    b = len(gs)
    return Batch(
        job_x=np.concatenate([o.job_x for o in observations]),
        mode_x=np.concatenate([o.mode_x for o in observations]),
        resource_x=np.concatenate([o.resource_x for o in observations]),
        global_x=np.stack([o.global_x for o in observations]),
        job_batch=np.repeat(np.arange(b), nj),
        mode_batch=np.repeat(np.arange(b), nm),
        resource_batch=np.repeat(np.arange(b), nr),
        prec_edges=np.concatenate([g.prec_edges + joff[i] for i, g in enumerate(gs)], axis=1),
        mode_job=np.concatenate([g.mode_job + joff[i] for i, g in enumerate(gs)]),
        mode_res_edges=np.concatenate(
            [g.mode_res_edges + np.array([[moff[i]], [roff[i]]]) for i, g in enumerate(gs)],
            axis=1,
        ),
        mode_res_weight=np.concatenate([g.mode_res_weight for g in gs]),
        action_mask=np.concatenate([o.action_mask for o in observations]),
        action_ptr=aptr,
        num_graphs=b,
    )


class ObservationBuilder:
    """Builds observations for one instance with preallocated buffers."""

    def __init__(self, instance: Instance, cpm: bool = True, cpm_basis: str = "min") -> None:
        from .cpm import job_durations

        self.instance = instance
        self.graph = StaticGraph.from_instance(instance)
        self.cpm = bool(cpm)
        self.basis = np.ascontiguousarray(job_durations(instance, cpm_basis))
        self.lb = float(instance.lb)
        self.job_static, self.mode_static = _static_features(instance)
        n, m, r = instance.n_jobs, instance.n_modes, instance.n_resources
        fj = N_JOB_BASE + (N_JOB_CPM if cpm else 0)
        self._job = np.zeros((n, fj), np.float32)
        self._mode = np.zeros((m, N_MODE), np.float32)
        self._res = np.zeros((r, N_RES), np.float32)
        self._glob = np.zeros(N_GLOBAL, np.float32)
        self._cpm_raw = np.zeros((n + 1, 4), np.float64)

    def last_cpm(self):
        """Dynamic CPM computed by the last :meth:`build` (``cpm=True`` only)."""
        from .cpm import CPMResult

        n = self.instance.n_jobs
        c = self._cpm_raw
        return CPMResult(
            es=c[:n, 0].copy(),
            ef=c[:n, 1].copy(),
            ls=c[:n, 2].copy(),
            lf=c[:n, 3].copy(),
            length=float(c[n, 0]),
        )

    def build(self, sim: Simulator, copy: bool = True, level: str = "graph") -> Observation:
        mask = sim.action_mask
        if level == "mask":
            return Observation(action_mask=mask, graph=self.graph)
        fill_features(
            sim._ib,
            sim._sb,
            self.job_static,
            self.mode_static,
            self.basis,
            self.lb,
            self.cpm,
            self._job,
            self._mode,
            self._res,
            self._glob,
            self._cpm_raw,
        )
        if copy:
            return Observation(
                mask,
                self.graph,
                self._job.copy(),
                self._mode.copy(),
                self._res.copy(),
                self._glob.copy(),
            )
        return Observation(mask, self.graph, self._job, self._mode, self._res, self._glob)


def _static_features(inst: Instance) -> tuple[np.ndarray, np.ndarray]:
    cached = inst.__dict__.get("_static_features")
    if cached is not None:
        return cached
    n = inst.n_jobs
    js = np.zeros((n, 5), np.float64)
    js[:, 0] = inst.n_successors / max(1, int(inst.n_successors.max()))
    js[:, 1] = inst.n_predecessors / max(1, int(inst.n_predecessors.max()))
    js[:, 2] = inst.total_successors / max(1, n - 1)
    js[:, 3] = inst.n_modes_per_job / max(1, inst.max_modes_per_job)
    js[:, 4] = inst.is_dummy
    ms = np.zeros((inst.n_modes, 5), np.float64)
    jmax = inst.max_duration[inst.mode_job].astype(np.float64)
    ms[:, 0] = np.where(jmax > 0, inst.duration / np.maximum(jmax, 1), 0.0)
    if inst.n_renewable:
        rr = inst.r_demand / np.maximum(inst.r_cap, 1)
        ms[:, 1], ms[:, 2] = rr.mean(axis=1), rr.max(axis=1)
    if inst.n_nonrenewable:
        nn = inst.n_demand / np.maximum(inst.n_cap, 1)
        ms[:, 3], ms[:, 4] = nn.mean(axis=1), nn.max(axis=1)
    out = (np.ascontiguousarray(js), np.ascontiguousarray(ms))
    inst.__dict__["_static_features"] = out
    return out
