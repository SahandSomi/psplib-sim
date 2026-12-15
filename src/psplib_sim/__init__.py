"""psplib-sim: fast simulation engine and RL environment for PSPLIB RCPSP / MRCPSP.

Quick start::

    import psplib_sim as ps

    ps.download("sm:j30")                       # once; PSPLIB data is not bundled
    env = ps.SchedulingEnv("sm:j30")
    obs, info = env.reset(seed=0)
    while True:
        action = obs.legal_actions[0]           # your policy here
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    print(info["makespan"], info.get("best_known"))
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .cpm import CPMResult, compute_cpm
from .datasets import Bounds, data_dir, download, load_bounds
from .durations import LognormalFactor, TriangularFactor, UniformFactor
from .engine import IllegalActionError, JobStatus, Simulator
from .env import InfeasibleInstanceError, SchedulingEnv, VecSchedulingEnv
from .heuristics import HeuristicResult, priority_values, solve
from .instance import Instance, InstanceError
from .observation import Batch, Observation, PaddedObservation, StaticGraph, collate
from .parser import (
    PSPLIBFormatError,
    load_instance,
    parse_psplib,
    parse_psplib_text,
    parse_solutions,
)
from .pool import InstancePool
from .preprocess import reduce_instance
from .rewards import Transition, placeholder_reward
from .schedule import Schedule, ValidationResult, validate_schedule

try:
    __version__ = version("psplib-sim")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0+unknown"

_TOY_DIR = Path(__file__).parent / "toy"


def toy_instance(name: str = "toy_sm") -> Instance:
    """Small bundled instances: ``"toy_sm"``, ``"toy_mm"``, ``"toy_mm_infeasible"``."""
    for ext in (".sm", ".mm"):
        p = _TOY_DIR / f"{name}{ext}"
        if p.exists():
            return load_instance(p)
    raise ValueError(f"unknown toy instance {name!r}")


def warmup() -> None:
    """Compile (or load from cache) all numba kernels by running a tiny episode."""
    for name in ("toy_sm", "toy_mm"):
        inst = toy_instance(name)
        for scheme in ("parallel", "serial"):
            env = SchedulingEnv([inst], scheme=scheme)
            obs, _ = env.reset(seed=0)
            done = False
            while not done:
                obs, _, done, _, _ = env.step(int(obs.legal_actions[0]))
            solve(inst, scheme=scheme, passes=2)


__all__ = [
    "Batch",
    "Bounds",
    "CPMResult",
    "HeuristicResult",
    "IllegalActionError",
    "InfeasibleInstanceError",
    "Instance",
    "InstanceError",
    "InstancePool",
    "JobStatus",
    "LognormalFactor",
    "Observation",
    "PSPLIBFormatError",
    "PaddedObservation",
    "Schedule",
    "SchedulingEnv",
    "Simulator",
    "StaticGraph",
    "Transition",
    "TriangularFactor",
    "UniformFactor",
    "ValidationResult",
    "VecSchedulingEnv",
    "__version__",
    "collate",
    "compute_cpm",
    "data_dir",
    "download",
    "load_bounds",
    "load_instance",
    "parse_psplib",
    "parse_psplib_text",
    "parse_solutions",
    "placeholder_reward",
    "priority_values",
    "reduce_instance",
    "solve",
    "toy_instance",
    "validate_schedule",
    "warmup",
]
