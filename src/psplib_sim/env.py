"""Gym-like environment whose observations and actions follow the instance size.

There is no gymnasium dependency, but the API has the familiar shape::

    env = SchedulingEnv("sm:j30")
    obs, info = env.reset(seed=0)
    while True:
        action = policy(obs)                       # index into obs.action_mask
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

Actions: ``0 .. n_modes-1`` start that mode (of its job) now; ``env.WAIT``
(= ``n_modes``) skips to the next time a job finishes. ``(job, mode_number)`` tuples
and ``"wait"`` are accepted too. Because ``n_modes`` differs between instances,
policies should score mode nodes (e.g. with a GNN) rather than use a fixed-size head;
``Observation.to_padded`` exists for fixed-size models.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .engine import Simulator
from .instance import Instance
from .observation import Batch, Observation, ObservationBuilder, StaticGraph, collate
from .pool import InstancePool, Source
from .preprocess import reduce_instance
from .rewards import Transition, placeholder_reward

__all__ = ["InfeasibleInstanceError", "SchedulingEnv", "VecSchedulingEnv"]


class InfeasibleInstanceError(RuntimeError):
    """The instance has no feasible schedule (renewable or non-renewable)."""


class SchedulingEnv:
    """RL environment for RCPSP / MRCPSP instances of any size.

    Parameters
    ----------
    instances : InstancePool, set spec, path, glob, Instance, or a list of these
        Where episodes come from. Can be omitted if every ``reset`` passes an instance.
    scheme : "parallel" | "serial"
        Clock-driven dispatching with WAIT (default) or serial schedule generation.
    preprocess : bool
        Remove non-executable / dominated modes and redundant resources first.
    nr_check : "auto" | "exact" | "bound" | "none"
        Non-renewable masking (see :class:`psplib_sim.Simulator`).
    reward_fn : callable
        ``reward_fn(transition) -> float``; default :func:`placeholder_reward` (0.0).
    cpm : bool
        Add dynamic ES/EF/LS/LF/TF to the job features and ``info["cpm"]``.
    cpm_basis : "min" | "max" | "mean"
        Durations used for unstarted multi-mode jobs in CPM.
    cpm_info : bool
        Also return the raw CPM values (:class:`CPMResult`) in ``info["cpm"]`` every
        step (when ``cpm`` is on). They come from the same kernel call as the
        features, so the extra cost is one copy.
    duration_sampler : callable, optional
        Stochastic durations (parallel scheme only); see :mod:`psplib_sim.durations`.
    auto_skip, auto_forced : bool
        Skip ahead when nothing can start (default on) / apply forced moves.
    max_steps : int, optional
        Truncate after this many agent decisions.
    obs_level : "graph" | "mask"
        ``"mask"`` returns only the action mask (fast rollouts).
    copy_obs : bool
        Return fresh arrays each step (default). ``False`` reuses buffers (faster,
        but stored observations change on the next step).
    sampling : "random" | "shuffle" | "ordered"
        How ``reset`` picks instances from the pool.
    skip_infeasible : bool
        When sampling from the pool, skip instances with no feasible schedule
        (otherwise, and for explicit instances, :class:`InfeasibleInstanceError`).
    seed : int, optional
    """

    def __init__(
        self,
        instances: InstancePool | Source | Sequence[Source] | None = None,
        *,
        scheme: str = "parallel",
        preprocess: bool = True,
        nr_check: str = "auto",
        reward_fn: Callable[[Transition], float] = placeholder_reward,
        cpm: bool = True,
        cpm_basis: str = "min",
        cpm_info: bool = True,
        duration_sampler: Callable[[Instance, np.random.Generator], np.ndarray] | None = None,
        auto_skip: bool = True,
        auto_forced: bool = False,
        max_steps: int | None = None,
        obs_level: str = "graph",
        copy_obs: bool = True,
        sampling: str = "random",
        skip_infeasible: bool = True,
        seed: int | None = None,
        root: str | os.PathLike | None = None,
        cache_size: int = 512,
    ) -> None:
        if obs_level not in ("graph", "mask"):
            raise ValueError("obs_level must be 'graph' or 'mask'")
        if sampling not in ("random", "shuffle", "ordered"):
            raise ValueError("sampling must be 'random', 'shuffle' or 'ordered'")
        if scheme not in ("parallel", "serial"):
            raise ValueError("scheme must be 'parallel' or 'serial'")
        if scheme == "serial" and duration_sampler is not None:
            raise ValueError("stochastic durations need scheme='parallel'")
        if instances is None or isinstance(instances, InstancePool):
            self.pool = instances
        else:
            self.pool = InstancePool(instances, root=root, seed=seed)
        self.scheme = scheme
        self.preprocess = preprocess
        self.nr_check = nr_check
        self.reward_fn = reward_fn
        self.use_cpm = cpm
        self._want_cpm_info = cpm and cpm_info
        self.cpm_basis = cpm_basis
        self.duration_sampler = duration_sampler
        self.auto_skip = auto_skip
        self.auto_forced = auto_forced
        self.max_steps = max_steps
        self.obs_level = obs_level
        self.copy_obs = copy_obs
        self.sampling = sampling
        self.skip_infeasible = skip_infeasible
        self._rng = np.random.default_rng(seed)
        self._cache: OrderedDict[int, tuple[Instance, Simulator, ObservationBuilder]] = (
            OrderedDict()
        )
        self._cache_size = cache_size
        self.sim: Simulator | None = None
        self._builder: ObservationBuilder | None = None
        self.original_instance: Instance | None = None
        self._ordered_cursor = 0

    # ------------------------------------------------------------------ helpers
    @property
    def instance(self) -> Instance:
        """The (possibly reduced) instance of the current episode."""
        return self._require_sim().instance

    @property
    def WAIT(self) -> int:
        return self._require_sim().WAIT

    @property
    def graph(self) -> StaticGraph:
        assert self._builder is not None, "call reset() first"
        return self._builder.graph

    @property
    def action_mask(self) -> np.ndarray:
        return self._require_sim().action_mask

    def legal_actions(self) -> np.ndarray:
        return self._require_sim().legal_actions()

    def cpm(self, mode_basis: str | None = None):
        """Dynamic CPM of the current state (see :meth:`Simulator.cpm`)."""
        return self._require_sim().cpm(mode_basis or self.cpm_basis)

    def _require_sim(self) -> Simulator:
        if self.sim is None:
            raise RuntimeError("call reset() first")
        return self.sim

    def _prepare(self, inst: Instance) -> tuple[Instance, Simulator, ObservationBuilder]:
        key = id(inst)
        hit = self._cache.get(key)
        if hit is not None and hit[0].original is inst.original:
            self._cache.move_to_end(key)
            return hit
        work = (
            reduce_instance(inst, dominance=self.duration_sampler is None)
            if self.preprocess
            else inst
        )
        sim = Simulator(
            work,
            scheme=self.scheme,
            nr_check=self.nr_check,
            duration_sampler=self.duration_sampler,
            auto_skip=self.auto_skip,
            auto_forced=self.auto_forced,
        )
        builder = ObservationBuilder(work, cpm=self.use_cpm, cpm_basis=self.cpm_basis)
        entry = (work, sim, builder)
        self._cache[key] = entry
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return entry

    def _pick(self) -> Instance:
        if self.pool is None:
            raise ValueError("no instance pool: pass instances=... or reset(instance=...)")
        if self.sampling == "random":
            return self.pool.sample(self._rng)
        if self.sampling == "shuffle":
            return self.pool.next(shuffle=True)
        inst = self.pool[self._ordered_cursor % len(self.pool)]
        self._ordered_cursor += 1
        return inst

    def _observe(self) -> Observation:
        assert self._builder is not None and self.sim is not None
        return self._builder.build(self.sim, copy=self.copy_obs, level=self.obs_level)

    # ------------------------------------------------------------------ API
    def reset(
        self,
        seed: int | None = None,
        instance: Instance | str | os.PathLike | int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        """Start an episode. ``instance`` may be an Instance, a file path, or an index
        into the pool; by default one is drawn from the pool."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "instance" in options and instance is None:
            instance = options["instance"]
        explicit = instance is not None
        tries = 0
        while True:
            if isinstance(instance, Instance):
                inst = instance
            elif isinstance(instance, (int, np.integer)):
                if self.pool is None:
                    raise ValueError("an integer instance needs a pool")
                inst = self.pool[int(instance)]
            elif instance is not None:
                inst = InstancePool(instance)[0]
            else:
                inst = self._pick()
            work, sim, builder = self._prepare(inst)
            sim.reset(seed=int(self._rng.integers(2**63)))
            feasible = sim.nr_feasible and not sim.dead_end
            if feasible:
                break
            if explicit or not self.skip_infeasible:
                raise InfeasibleInstanceError(f"instance {inst.name!r} has no feasible schedule")
            tries += 1
            if tries > 1000:
                raise InfeasibleInstanceError("could not find a feasible instance in the pool")
        self.original_instance = inst
        self.sim = sim
        self._builder = builder
        if hasattr(self.reward_fn, "reset"):
            self.reward_fn.reset(sim)  # type: ignore[attr-defined]
        info: dict[str, Any] = {
            "instance": inst.name,
            "graph": builder.graph,
            "lb": work.lb,
            "n_jobs": work.n_jobs,
            "n_modes": work.n_modes,
            "bounds": inst.meta.get("bounds"),
            "nr_check": sim.nr_mode,
            "t": sim.progress_time,
        }
        obs = self._observe()
        if self.use_cpm:
            info["cpm"] = self._cpm_info(sim)
        return obs, info

    def step(
        self, action: int | tuple[int, int] | str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        sim = self._require_sim()
        if sim.done:
            raise RuntimeError("the episode is over; call reset()")
        a = action if type(action) is int else self._to_action(action)
        before = sim.progress_time
        dt = sim.step(a)
        after = before + dt
        terminated = sim.done
        truncated = (
            not terminated and self.max_steps is not None and sim.n_decisions >= self.max_steps
        )
        info: dict[str, Any] = {"dt": dt, "t": after, "n_decisions": sim.n_decisions}
        obs = self._observe()
        if self._want_cpm_info and not terminated:
            info["cpm"] = self._cpm_info(sim)
        if terminated:
            info.update(self._final_info(sim))
        if self.reward_fn is not placeholder_reward:
            tr = Transition(
                action=a,
                t_before=before,
                t_after=after,
                dt=dt,
                terminated=terminated,
                dead_end=sim.dead_end,
                lb=sim.instance.lb,
                sim=sim,
                info=info,
            )
            reward = float(self.reward_fn(tr))
        else:
            reward = 0.0
        return obs, reward, terminated, truncated, info

    def _cpm_info(self, sim: Simulator):
        if self.obs_level == "graph" and self._builder is not None:
            return self._builder.last_cpm()
        return sim.cpm(self.cpm_basis)

    def _to_action(self, action: int | tuple[int, int] | str) -> int:
        sim = self._require_sim()
        if isinstance(action, str):
            if action.lower() in ("wait", "skip"):
                return sim.WAIT
            raise ValueError(f"unknown action {action!r}")
        if isinstance(action, tuple):
            job, mode_number = action
            return sim.instance.mode_index(int(job), int(mode_number))
        return int(action)

    def _final_info(self, sim: Simulator) -> dict[str, Any]:
        out: dict[str, Any] = {"dead_end": sim.dead_end, "lb": sim.instance.lb}
        if sim.dead_end:
            out["makespan"] = None
            return out
        ms = sim.makespan
        out["makespan"] = ms
        out["schedule"] = sim.schedule().to_original()
        out["gap_lb"] = (ms - sim.instance.lb) / sim.instance.lb
        orig = self.original_instance
        bk = orig.meta.get("best_known") if orig is not None else None
        if bk:
            out["best_known"] = bk
            out["optimal"] = orig.meta.get("optimal") if orig is not None else None
            out["gap"] = (ms - bk) / bk
        return out

    def clone(self) -> SchedulingEnv:
        """Copy of the environment in its current state (for tree search)."""
        new = object.__new__(SchedulingEnv)
        new.__dict__.update(self.__dict__)
        new._cache = OrderedDict()
        new._rng = np.random.default_rng()
        new._rng.bit_generator.state = self._rng.bit_generator.state
        if self.sim is not None:
            new.sim = self.sim.clone()
        return new

    def render(self) -> str:
        """Short text description of the current state."""
        sim = self._require_sim()
        inst = sim.instance
        lines = [
            f"{inst.name} [{self.scheme}] t={sim.t} makespan={sim.makespan} "
            f"finished {sim.n_finished}/{inst.n_jobs} done={sim.done}",
        ]
        if inst.n_renewable:
            free, cap = sim.free_capacity.tolist(), inst.r_cap.tolist()
            lines.append(f"  free renewable: {free} of {cap}")
        if inst.n_nonrenewable:
            left, cap = sim.budget_left.tolist(), inst.n_cap.tolist()
            lines.append(f"  budget left:    {left} of {cap}")
        lines.append(f"  running:  {[int(j) + 1 for j in sim.running_jobs()]}")
        lines.append(f"  eligible: {[int(j) + 1 for j in sim.eligible_jobs()]}")
        legal = sim.legal_actions()
        starts = [
            f"{int(inst.mode_job[a]) + 1}/m{int(inst.mode_number[a])}"
            for a in legal
            if a < sim.WAIT
        ]
        lines.append(f"  legal starts (job/mode): {starts}{'  + WAIT' if sim.wait_allowed else ''}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"SchedulingEnv(pool={self.pool!r}, scheme={self.scheme!r})"


class VecSchedulingEnv:
    """``n_envs`` environments stepped together, with automatic reset.

    ``step`` returns lists of observations (sizes differ) and numpy arrays of
    rewards / flags. When an episode ends, its final observation and info are in
    ``info["final_observation"]`` / ``info["final_info"]`` and the returned
    observation is the first of the next episode. Use :meth:`collate` to batch.
    """

    def __init__(
        self,
        instances: InstancePool | Source | Sequence[Source],
        n_envs: int = 8,
        seed: int | None = None,
        **env_kwargs: Any,
    ) -> None:
        pool = (
            instances if isinstance(instances, InstancePool) else InstancePool(instances, seed=seed)
        )
        self.envs = [
            SchedulingEnv(pool, seed=None if seed is None else seed + i, **env_kwargs)
            for i in range(n_envs)
        ]

    @property
    def n_envs(self) -> int:
        return len(self.envs)

    def reset(self, seed: int | None = None) -> tuple[list[Observation], list[dict[str, Any]]]:
        out = [e.reset(seed=None if seed is None else seed + i) for i, e in enumerate(self.envs)]
        return [o for o, _ in out], [i for _, i in out]

    def step(
        self, actions: Sequence[int]
    ) -> tuple[list[Observation], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if len(actions) != len(self.envs):
            raise ValueError("one action per environment")
        obs, infos = [], []
        rew = np.zeros(len(self.envs), np.float64)
        term = np.zeros(len(self.envs), bool)
        trunc = np.zeros(len(self.envs), bool)
        for i, (env, a) in enumerate(zip(self.envs, actions, strict=True)):
            o, r, te, tr, info = env.step(a)
            if te or tr:
                final = info
                o_next, reset_info = env.reset()
                info = {"final_observation": o, "final_info": final, "reset_info": reset_info}
                o = o_next
            obs.append(o)
            rew[i], term[i], trunc[i] = r, te, tr
            infos.append(info)
        return obs, rew, term, trunc, infos

    @staticmethod
    def collate(observations: list[Observation]) -> Batch:
        return collate(observations)
