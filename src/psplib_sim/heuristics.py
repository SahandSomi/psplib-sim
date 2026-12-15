"""Priority-rule heuristics (parallel and serial SGS) and multi-pass sampling.

These are classic RCPSP/MRCPSP baselines and also a check on the engine: they run
the exact same kernels as the RL environment.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._kernels.rollout import MODE_LEAST_NR, MODE_RANDOM, MODE_SHORTEST, multi_rollout

if TYPE_CHECKING:
    from .engine import Simulator
    from .instance import Instance
    from .schedule import Schedule

__all__ = ["MODE_RULES", "RULES", "HeuristicResult", "priority_values", "run_rollouts", "solve"]

RULES = ("lft", "lst", "mts", "grpw", "spt", "lpt", "est", "random")
MODE_RULES = {"shortest": MODE_SHORTEST, "least_nr": MODE_LEAST_NR, "random": MODE_RANDOM}


def priority_values(
    instance: Instance, rule: str, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Priority of every job under ``rule`` (higher = scheduled first).

    lft/lst/est: latest finish / latest start / earliest start (CPM, shortest modes),
    smaller first; mts: most total successors; grpw: greatest rank positional weight;
    spt/lpt: shortest/longest (shortest-mode) duration; random.
    """
    r = rule.lower()
    if r in ("lft", "lst", "est"):
        cpm = instance.cpm("min")
        val = {"lft": cpm.lf, "lst": cpm.ls, "est": cpm.es}[r]
        return -val.astype(np.float64)
    if r == "mts":
        return instance.total_successors.astype(np.float64)
    if r == "grpw":
        return instance.grpw.astype(np.float64)
    if r == "spt":
        return -instance.min_duration.astype(np.float64)
    if r == "lpt":
        return instance.min_duration.astype(np.float64)
    if r == "random":
        rng = rng or np.random.default_rng()
        return rng.random(instance.n_jobs)
    raise ValueError(f"unknown priority rule {rule!r}; choose from {RULES}")


def _prio(instance: Instance, rule: str | np.ndarray, seed: int | None) -> np.ndarray:
    if isinstance(rule, str):
        return priority_values(instance, rule, np.random.default_rng(seed))
    p = np.asarray(rule, dtype=np.float64)
    if p.shape != (instance.n_jobs,):
        raise ValueError("an explicit priority vector needs one value per job")
    return np.ascontiguousarray(p)


def run_rollouts(
    sim: Simulator,
    rule: str | np.ndarray = "lft",
    mode_rule: str = "shortest",
    passes: int = 1,
    alpha: float = 1.0,
    seed: int | None = None,
) -> tuple[int, int, np.ndarray]:
    """Best of ``passes`` rollouts from ``sim``'s current state (sim unchanged).

    Returns (best makespan or -1, feasible passes, best final state buffer).
    """
    if mode_rule not in MODE_RULES:
        raise ValueError(f"mode_rule must be one of {tuple(MODE_RULES)}")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    prio = _prio(sim.instance, rule, seed)
    s = -1 if seed is None else int(seed) % (2**31 - 1)
    if s < 0:
        s = int(np.random.default_rng().integers(0, 2**31 - 1))
    ms, feasible, best = multi_rollout(
        sim._ib, sim._sb, prio, MODE_RULES[mode_rule], float(alpha), s, int(passes), True
    )
    return int(ms), int(feasible), best


@dataclass(frozen=True)
class HeuristicResult:
    makespan: int
    """Best makespan, or -1 if no pass found a feasible schedule."""
    schedule: Schedule | None
    passes: int
    feasible_passes: int
    seconds: float


def solve(
    instance: Instance,
    rule: str | np.ndarray = "lft",
    mode_rule: str = "shortest",
    scheme: str = "serial",
    passes: int = 1,
    alpha: float = 1.0,
    seed: int | None = 0,
    preprocess: bool = True,
    nr_check: str = "auto",
) -> HeuristicResult:
    """Schedule ``instance`` with a priority rule.

    ``scheme="serial"`` gives active schedules (serial SGS), ``"parallel"`` gives
    non-delay schedules. ``passes > 1`` adds regret-based biased random sampling
    (exponent ``alpha``) after a first deterministic pass; the best is kept.
    The schedule refers to the original (unreduced) instance.
    """
    from .engine import Simulator
    from .preprocess import reduce_instance

    t0 = time.perf_counter()
    inst = reduce_instance(instance) if preprocess else instance
    sim = Simulator(inst, scheme=scheme, nr_check=nr_check)
    if not sim.nr_feasible or sim.dead_end:
        return HeuristicResult(-1, None, passes, 0, time.perf_counter() - t0)
    ms, feasible, best = run_rollouts(sim, rule, mode_rule, passes, alpha, seed)
    sched = None
    if ms >= 0:
        sim.restore(best)
        sched = sim.schedule().to_original()
    return HeuristicResult(ms, sched, passes, feasible, time.perf_counter() - t0)
