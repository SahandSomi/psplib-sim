"""Download PSPLIB instance sets and benchmark solutions, and find them on disk.

Data lives in ``$PSPLIB_SIM_DATA`` if that is set, otherwise in a per-user folder
(``%LOCALAPPDATA%\\psplib_sim`` on Windows, ``$XDG_CACHE_HOME/psplib_sim`` or
``~/.cache/psplib_sim`` elsewhere). Layout::

    <data>/raw/<mode>/<set>.zip          downloaded archives
    <data>/<mode>/<set>/*.<mode>         extracted instances
    <data>/solutions/<set><kind>.<mode>  opt / hrs / lb benchmark files
    <data>/manifest.json                 size + SHA-256 of every downloaded file

PSPLIB is described in R. Kolisch, A. Sprecher (1997), "PSPLIB - A project
scheduling problem library", EJOR 96(1):205-216. Please cite it.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .parser import PSPLIBFormatError, parse_solutions

__all__ = [
    "MM_SETS",
    "SM_SETS",
    "SOLUTIONS",
    "Bounds",
    "data_dir",
    "download",
    "instance_files",
    "load_bounds",
    "parse_set_spec",
    "set_dir",
]

BASE_URL = "https://www.om-db.wi.tum.de/psplib/"
SM_SETS: tuple[str, ...] = ("j30", "j60", "j90", "j120")
MM_SETS: tuple[str, ...] = (
    "c15",
    "c21",
    "j10",
    "j12",
    "j14",
    "j16",
    "j18",
    "j20",
    "j30",
    "m1",
    "m2",
    "m4",
    "m5",
    "n0",
    "n1",
    "n3",
    "r1",
    "r3",
    "r4",
    "r5",
)

# Solution files the PSPLIB site links (opt = proven optimal, hrs = best known
# heuristic upper bound, lb = lower bound).
SOLUTIONS: dict[tuple[str, str], tuple[str, ...]] = {
    ("sm", "j30"): ("opt", "hrs"),
    ("sm", "j60"): ("hrs", "lb"),
    ("sm", "j90"): ("hrs", "lb"),
    ("sm", "j120"): ("hrs", "lb"),
    ("mm", "j30"): ("hrs", "lb"),
    **{("mm", s): ("opt", "hrs") for s in MM_SETS if s != "j30"},
}

#: Values at or above this are PSPLIB placeholders ("no feasible solution").
SENTINEL = 16384


def data_dir(path: str | os.PathLike | None = None) -> Path:
    """Folder that holds downloaded PSPLIB data (see module docstring)."""
    if path is not None:
        return Path(path)
    env = os.environ.get("PSPLIB_SIM_DATA")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "psplib_sim"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "psplib_sim"


def parse_set_spec(spec: str) -> tuple[str, str]:
    """Turn ``"sm:j30"``, ``"j30.mm"``, ``"j60"`` or ``"c15"`` into ``(mode, set)``.

    ``"j30"`` alone is ambiguous (it exists as RCPSP and MRCPSP) and raises.
    """
    s = spec.strip().lower()
    for sep in (":", "/"):
        if sep in s:
            a, b = s.split(sep, 1)
            if a in ("sm", "mm"):
                return a, _check_set(a, b)
            if b in ("sm", "mm"):
                return b, _check_set(b, a)
    for mode in ("sm", "mm"):
        if s.endswith("." + mode):
            return mode, _check_set(mode, s[: -len(mode) - 1])
    in_sm, in_mm = s in SM_SETS, s in MM_SETS
    if in_sm and in_mm:
        raise ValueError(f"set {spec!r} exists as RCPSP and MRCPSP; write 'sm:{s}' or 'mm:{s}'")
    if in_sm:
        return "sm", s
    if in_mm:
        return "mm", s
    raise ValueError(f"unknown PSPLIB set {spec!r}; known: sm {SM_SETS}, mm {MM_SETS}")


def _check_set(mode: str, name: str) -> str:
    known = SM_SETS if mode == "sm" else MM_SETS
    if name not in known:
        raise ValueError(f"unknown {mode} set {name!r}; known: {known}")
    return name


def set_dir(spec: str, root: str | os.PathLike | None = None) -> Path:
    mode, name = parse_set_spec(spec)
    return data_dir(root) / mode / name


def instance_files(spec: str, root: str | os.PathLike | None = None) -> list[Path]:
    """Instance files of a downloaded set, sorted by (parameter, instance)."""
    mode, name = parse_set_spec(spec)
    folder = data_dir(root) / mode / name
    if not folder.is_dir():
        raise FileNotFoundError(
            f"set {mode}:{name} is not downloaded in {data_dir(root)}; "
            f"run `psplib-sim download --set {mode}:{name}`"
        )
    files = [p for p in folder.iterdir() if p.suffix.lower() == "." + mode]
    return sorted(files, key=lambda p: _sort_key(name, p.stem))


def _split_name(set_name: str, stem: str) -> tuple[int, int] | None:
    """``("j30", "j3012_7") -> (12, 7)``."""
    if not stem.lower().startswith(set_name) or "_" not in stem:
        return None
    a, b = stem[len(set_name) :].split("_", 1)
    if a.isdigit() and b.isdigit():
        return int(a), int(b)
    return None


def _sort_key(set_name: str, stem: str) -> tuple[int, int, str]:
    pi = _split_name(set_name, stem)
    return (pi[0], pi[1], stem) if pi else (10**9, 10**9, stem)


# --------------------------------------------------------------------------- bounds
@dataclass(frozen=True)
class Bounds:
    """Benchmark values for one instance (``None`` where PSPLIB has none)."""

    optimum: int | None = None
    upper: int | None = None
    lower: int | None = None
    infeasible: bool = False

    @property
    def best_known(self) -> int | None:
        return self.optimum if self.optimum is not None else self.upper


def load_bounds(spec: str, root: str | os.PathLike | None = None) -> dict[str, Bounds]:
    """Benchmark bounds for every instance of a set, keyed by instance name.

    Rows whose value is the PSPLIB placeholder (>= 16384) are marked
    ``infeasible=True``; PSPLIB leaves those instances out of the archives.
    """
    mode, name = parse_set_spec(spec)
    folder = data_dir(root) / "solutions"
    vals: dict[str, dict[str, int]] = {}
    for kind in SOLUTIONS.get((mode, name), ()):
        f = folder / f"{name}{kind}.{mode}"
        if not f.exists():
            continue
        try:
            rows = parse_solutions(f)
        except PSPLIBFormatError:  # some PSPLIB files (e.g. j30lb.mm) hold only a header
            continue
        for row in rows:
            key = f"{name}{row.parameter}_{row.instance}"
            vals.setdefault(key, {})[kind] = row.value
    out: dict[str, Bounds] = {}
    for key, v in vals.items():
        if any(x >= SENTINEL for x in v.values()):
            out[key] = Bounds(infeasible=True)
            continue
        opt = v.get("opt")
        ups = [x for x in (opt, v.get("hrs")) if x is not None]
        lows = [x for x in (opt, v.get("lb")) if x is not None]
        out[key] = Bounds(
            optimum=opt,
            upper=min(ups) if ups else None,
            lower=max(lows) if lows else None,
        )
    return out


# --------------------------------------------------------------------------- download
def _fetch(url: str, timeout: float, retries: int) -> bytes:
    from . import __version__

    req = urllib.request.Request(url, headers={"User-Agent": f"psplib-sim/{__version__}"})
    delay = 2.0
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _record(root: Path, rel: str, data: bytes, url: str) -> None:
    mf = root / "manifest.json"
    manifest = json.loads(mf.read_text("utf-8")) if mf.exists() else {}
    manifest[rel] = {
        "url": url,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "downloaded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    tmp.replace(mf)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _extract(data: bytes, target: Path, ext: str) -> int:
    """Extract only ``*.ext`` members, flattened to their base name (no path traversal)."""
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            base = Path(info.filename.replace("\\", "/")).name
            if not base or base.startswith(".") or not base.lower().endswith("." + ext):
                continue
            (target / base).write_bytes(zf.read(info))
            n += 1
    return n


def download(
    sets: str | list[str] = "all",
    *,
    solutions: bool = True,
    root: str | os.PathLike | None = None,
    force: bool = False,
    timeout: float = 120.0,
    retries: int = 3,
    verbose: bool = True,
) -> list[Path]:
    """Download PSPLIB sets (and their solution files) into :func:`data_dir`.

    ``sets`` is ``"all"``, ``"sm"``, ``"mm"``, a set spec (``"sm:j30"``, ``"c15"``)
    or a list of specs. Files already present are skipped unless ``force``.
    Returns the folders of the extracted sets.
    """
    root_p = data_dir(root)
    if isinstance(sets, str):
        if sets == "all":
            specs = [("sm", s) for s in SM_SETS] + [("mm", s) for s in MM_SETS]
        elif sets in ("sm", "mm"):
            specs = [(sets, s) for s in (SM_SETS if sets == "sm" else MM_SETS)]
        else:
            specs = [parse_set_spec(sets)]
    else:
        specs = [parse_set_spec(s) for s in sets]

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    folders = []
    for mode, name in specs:
        rel = f"raw/{mode}/{name}.zip"
        archive = root_p / rel
        target = root_p / mode / name
        url = f"{BASE_URL}download_dataset.php?set={name}&mode={mode}&format=zip"
        if force or not archive.exists():
            log(f"downloading {mode}:{name} ...")
            data = _fetch(url, timeout, retries)
            if not data.startswith(b"PK"):
                raise RuntimeError(
                    f"{url} did not return a zip archive (got {data[:60]!r}); "
                    "the PSPLIB site may have changed"
                )
            _write_atomic(archive, data)
            _record(root_p, rel, data, url)
        if force or not target.is_dir() or not any(target.iterdir()):
            n = _extract(archive.read_bytes(), target, mode)
            log(f"  {mode}:{name}: {n} instances -> {target}")
        folders.append(target)
        if solutions:
            for kind in SOLUTIONS.get((mode, name), ()):
                srel = f"solutions/{name}{kind}.{mode}"
                spath = root_p / srel
                if spath.exists() and not force:
                    continue
                surl = f"{BASE_URL}download_solution.php?set={name}&mode={mode}&type={kind}"
                log(f"  solutions {name}{kind}.{mode}")
                data = _fetch(surl, timeout, retries)
                _write_atomic(spath, data)
                _record(root_p, srel, data, surl)
    return folders
