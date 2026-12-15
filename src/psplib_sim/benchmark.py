"""Benchmark heuristics on PSPLIB sets and profile the engine's speed.

Usage (also via ``psplib-sim benchmark``)::

    python -m psplib_sim.benchmark --set sm:j30 --rule lft --scheme serial --passes 1000
    python -m psplib_sim.benchmark --profile
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .heuristics import MODE_RULES, RULES, run_rollouts, solve
from .pool import InstancePool
from .preprocess import reduce_instance

__all__ = ["SetResult", "evaluate", "main", "profile"]


@dataclass
class SetResult:
    set: str
    instances: int
    feasible: int
    infeasible: int
    mean_gap_best: float | None
    """Average % above the best known value (optimum where proven)."""
    max_gap_best: float | None
    optimal_hits: int
    """Instances where the best known value was matched."""
    mean_gap_lb: float
    """Average % above the instance lower bound (critical path / energy bound)."""
    schedules: int
    seconds: float


def evaluate(
    spec: str,
    rule: str = "lft",
    mode_rule: str = "shortest",
    scheme: str = "serial",
    passes: int = 1,
    alpha: float = 1.0,
    limit: int | None = None,
    seed: int = 0,
    root: str | None = None,
    rows: list[dict] | None = None,
) -> SetResult:
    pool = InstancePool(spec, root=root)
    n = len(pool) if limit is None else min(limit, len(pool))
    gaps_best, gaps_lb = [], []
    feasible = infeasible = hits = 0
    t0 = time.perf_counter()
    for i in range(n):
        inst = pool[i]
        res = solve(
            inst,
            rule=rule,
            mode_rule=mode_rule,
            scheme=scheme,
            passes=passes,
            alpha=alpha,
            seed=seed + i,
        )
        best = inst.meta.get("best_known")
        if res.makespan < 0:
            infeasible += 1
        else:
            feasible += 1
            lb = reduce_instance(inst).lb
            gaps_lb.append(100.0 * (res.makespan - lb) / lb)
            if best:
                g = 100.0 * (res.makespan - best) / best
                gaps_best.append(g)
                hits += int(res.makespan <= best)
        if rows is not None:
            rows.append(
                {
                    "set": spec,
                    "instance": inst.name,
                    "makespan": res.makespan,
                    "best_known": best,
                    "seconds": res.seconds,
                }
            )
    return SetResult(
        set=spec,
        instances=n,
        feasible=feasible,
        infeasible=infeasible,
        mean_gap_best=float(np.mean(gaps_best)) if gaps_best else None,
        max_gap_best=float(np.max(gaps_best)) if gaps_best else None,
        optimal_hits=hits,
        mean_gap_lb=float(np.mean(gaps_lb)) if gaps_lb else float("nan"),
        schedules=feasible * passes,
        seconds=time.perf_counter() - t0,
    )


def profile(
    specs: Sequence[str] = ("sm:j30", "sm:j60", "sm:j120", "mm:j10", "mm:j20", "mm:n3"),
    episodes: int = 200,
    root: str | None = None,
) -> list[dict]:
    """Time the engine, the env and the rollout kernels (after warm-up)."""
    from . import warmup
    from .engine import Simulator
    from .env import SchedulingEnv

    t0 = time.perf_counter()
    warmup()
    compile_s = time.perf_counter() - t0
    print(f"warm-up (compile or load cached kernels): {compile_s:.1f} s")
    out = []
    for spec in specs:
        pool = InstancePool(spec, root=root)
        inst = next(i for i in pool if Simulator(reduce_instance(i)).nr_feasible)
        red = reduce_instance(inst)
        sim = Simulator(red)
        steps = 0
        t = time.perf_counter()
        for _ in range(episodes):
            sim.reset()
            while not sim.done:
                sim.step(int(sim.legal_actions()[0]))
                steps += 1
        engine_us = 1e6 * (time.perf_counter() - t) / steps
        env_us = {}
        for label, kw in (
            ("env_mask", {"obs_level": "mask", "cpm": False}),
            ("env_graph", {"cpm": False}),
            ("env_graph_cpm", {"cpm": True}),
        ):
            env = SchedulingEnv([inst], seed=0, **kw)
            m = 0
            t = time.perf_counter()
            for _ in range(episodes):
                obs, _ = env.reset()
                while True:
                    obs, _, term, _, _ = env.step(int(obs.legal_actions[0]))
                    m += 1
                    if term:
                        break
            env_us[label] = 1e6 * (time.perf_counter() - t) / m
        roll = {}
        for scheme in ("parallel", "serial"):
            s = Simulator(red, scheme=scheme)
            reps = 20 * episodes
            t = time.perf_counter()
            run_rollouts(s, "lft", passes=reps, seed=0)
            roll[scheme] = 1e6 * (time.perf_counter() - t) / reps
        row = {
            "set": spec,
            "instance": inst.name,
            "jobs": inst.n_jobs,
            "decisions_per_episode": steps / episodes,
            "engine_step_us": engine_us,
            **env_us,
            "rollout_parallel_us": roll["parallel"],
            "rollout_serial_us": roll["serial"],
        }
        out.append(row)
        print(
            f"{spec:8s} {inst.n_jobs:4d} jobs | engine.step {engine_us:6.1f} us | env step: "
            f"mask {env_us['env_mask']:6.1f}, graph {env_us['env_graph']:6.1f}, "
            f"graph+cpm {env_us['env_graph_cpm']:6.1f} us | full rollout: parallel "
            f"{roll['parallel']:7.1f}, serial {roll['serial']:7.1f} us"
        )
    return out


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="psplib-sim benchmark", description=__doc__.split("\n")[0])
    add_arguments(p)
    return run(p.parse_args(argv))


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--set",
        action="append",
        dest="sets",
        metavar="SPEC",
        help="set to run, e.g. sm:j30 or c15 (repeatable)",
    )
    p.add_argument("--rule", default="lft", choices=RULES)
    p.add_argument("--mode-rule", default="shortest", choices=tuple(MODE_RULES))
    p.add_argument("--scheme", default="serial", choices=("serial", "parallel"))
    p.add_argument("--passes", type=int, default=1, help="schedules per instance")
    p.add_argument("--alpha", type=float, default=1.0, help="bias of random sampling")
    p.add_argument("--limit", type=int, default=None, help="only the first N instances")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", default=None, help="data folder (default: $PSPLIB_SIM_DATA)")
    p.add_argument("--csv", default=None, help="write per-instance results to this file")
    p.add_argument("--profile", action="store_true", help="measure engine speed instead")


def run(args: argparse.Namespace) -> int:
    if args.profile:
        profile(
            args.sets or ("sm:j30", "sm:j60", "sm:j120", "mm:j10", "mm:j20", "mm:n3"),
            root=args.root,
        )
        return 0
    if not args.sets:
        print("give at least one --set (e.g. --set sm:j30) or --profile")
        return 2
    rows: list[dict] | None = [] if args.csv else None
    print(
        f"rule={args.rule} mode_rule={args.mode_rule} scheme={args.scheme} "
        f"passes={args.passes} alpha={args.alpha}"
    )
    print(
        f"{'set':10s} {'n':>5s} {'feas':>5s} {'gap_best%':>10s} {'max%':>7s} {'=best':>6s} "
        f"{'gap_lb%':>8s} {'schedules':>10s} {'sec':>7s}"
    )
    for spec in args.sets:
        r = evaluate(
            spec,
            args.rule,
            args.mode_rule,
            args.scheme,
            args.passes,
            args.alpha,
            args.limit,
            args.seed,
            args.root,
            rows,
        )
        print(
            f"{r.set:10s} {r.instances:5d} {r.feasible:5d} {_fmt(r.mean_gap_best):>10s} "
            f"{_fmt(r.max_gap_best):>7s} {r.optimal_hits:6d} {r.mean_gap_lb:8.2f} "
            f"{r.schedules:10d} {r.seconds:7.1f}"
        )
    if rows is not None and args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
