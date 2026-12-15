"""Command line: ``psplib-sim download | benchmark | info``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

__all__ = ["main"]


def _cmd_download(args: argparse.Namespace) -> int:
    from .datasets import download

    if args.all or not args.sets:
        sets: str | list[str] = args.mode or "all"
    else:
        sets = [
            s if (":" in s or "." in s or args.mode is None) else f"{args.mode}:{s}"
            for s in args.sets
        ]
    folders = download(
        sets,
        solutions=not args.no_solutions,
        root=args.root,
        force=args.force,
        timeout=args.timeout,
    )
    print(f"{len(folders)} set(s) ready")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    import numpy as np

    from . import __version__
    from ._jit import HAVE_NUMBA, jit_enabled
    from .datasets import MM_SETS, SM_SETS, data_dir

    if args.target:
        return _info_target(args.target, args.root)
    print(f"psplib-sim {__version__}")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}", end="")
    if HAVE_NUMBA:
        import numba

        print(f", numba {numba.__version__} (jit {'on' if jit_enabled() else 'off'})")
    else:
        print(", numba not installed (plain Python, slow)")
    root = data_dir(args.root)
    print(f"data folder: {root}{'' if root.is_dir() else ' (not created yet)'}")
    found = []
    for mode, names in (("sm", SM_SETS), ("mm", MM_SETS)):
        for name in names:
            folder = root / mode / name
            if folder.is_dir():
                n = sum(1 for p in folder.iterdir() if p.suffix.lower() == "." + mode)
                found.append(f"{mode}:{name} ({n})")
    if found:
        print("downloaded sets: " + ", ".join(found))
    else:
        print("no sets downloaded; run `psplib-sim download --all` or `--set sm:j30`")
    return 0


def _info_target(target: str, root: str | None) -> int:
    from pathlib import Path

    from .pool import InstancePool

    if Path(target).is_file():
        pool = InstancePool([target])
        print(pool[0].summary())
        return 0
    pool = InstancePool(target, root=root)
    insts = [pool[i] for i in range(len(pool))]
    jobs = sorted({i.n_jobs for i in insts})
    print(
        f"{target}: {len(insts)} instances, jobs {jobs[0]}-{jobs[-1]}, "
        f"modes per job up to {max(i.max_modes_per_job for i in insts)}, "
        f"resources R={insts[0].n_renewable} N={insts[0].n_nonrenewable}"
    )
    known = sum(1 for i in insts if i.meta.get("best_known"))
    opt = sum(1 for i in insts if i.meta.get("optimal"))
    print(f"  best known value for {known}, proven optimal for {opt}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import run

    return run(args)


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    from .benchmark import add_arguments

    p = argparse.ArgumentParser(
        prog="psplib-sim", description="PSPLIB RCPSP/MRCPSP simulation engine for RL"
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download PSPLIB sets and solution files")
    d.add_argument(
        "--set",
        action="append",
        dest="sets",
        metavar="SPEC",
        help="e.g. sm:j30, mm:j30, c15 (repeatable)",
    )
    d.add_argument(
        "--mode",
        choices=("sm", "mm"),
        default=None,
        help="with --set: the set's format; alone: every set of that format",
    )
    d.add_argument("--all", action="store_true", help="every RCPSP and MRCPSP set")
    d.add_argument("--no-solutions", action="store_true", help="skip opt/hrs/lb files")
    d.add_argument("--force", action="store_true", help="download again")
    d.add_argument("--timeout", type=float, default=120.0)
    d.add_argument("--root", default=None, help="data folder (default: $PSPLIB_SIM_DATA)")
    d.set_defaults(func=_cmd_download)

    b = sub.add_parser("benchmark", help="run heuristics on a set, or --profile the engine")
    add_arguments(b)
    b.set_defaults(func=_cmd_benchmark)

    i = sub.add_parser("info", help="versions and downloaded data, or describe a set/file")
    i.add_argument("target", nargs="?", default=None, help="set spec or instance file")
    i.add_argument("--root", default=None)
    i.set_defaults(func=_cmd_info)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
