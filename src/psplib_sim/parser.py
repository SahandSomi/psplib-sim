"""Readers for PSPLIB ``.sm`` / ``.mm`` instance files and benchmark solution files.

Both instance formats share one layout; single-mode files are just multi-mode files
with one mode per job. Inside the ``PRECEDENCE RELATIONS`` and ``REQUESTS/DURATIONS``
sections the integer tokens are read in order, so it does not matter how rows are
wrapped or that extra mode rows leave out the job number.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .instance import Instance, InstanceError

__all__ = [
    "PSPLIBFormatError",
    "SolutionRow",
    "load_instance",
    "parse_psplib",
    "parse_psplib_text",
    "parse_solutions",
]


class PSPLIBFormatError(InstanceError):
    """The text is not a valid PSPLIB instance or solution file."""


_SECTION_KEYS = {
    "PRECEDENCE RELATIONS": "prec",
    "REQUESTS/DURATIONS": "req",
    "RESOURCEAVAILABILITIES": "avail",
    "RESOURCE AVAILABILITIES": "avail",
    "PROJECT INFORMATION": "proj",
}
_INT = re.compile(r"^-?\d+$")


def _field(text: str, pattern: str) -> int | None:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def parse_psplib_text(text: str, name: str = "instance", meta: dict | None = None) -> Instance:
    """Parse the contents of a PSPLIB ``.sm`` or ``.mm`` file."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    n_jobs = _field(text, r"jobs\s*\(incl\.\s*supersource/sink\s*\)\s*:\s*(\d+)")
    n_r = _field(text, r"-\s*renewable\s*:\s*(\d+)")
    n_n = _field(text, r"-\s*nonrenewable\s*:\s*(\d+)")
    n_d = _field(text, r"-\s*doubly constrained\s*:\s*(\d+)")
    horizon = _field(text, r"horizon\s*:\s*(\d+)")
    if n_jobs is None or n_r is None:
        raise PSPLIBFormatError(f"{name}: missing 'jobs' or 'renewable' header line")
    n_n = n_n or 0
    n_d = n_d or 0
    n_res = n_r + n_n + n_d

    # Collect integer tokens per section.
    tokens: dict[str, list[int]] = {k: [] for k in ("prec", "req", "avail", "proj")}
    current: str | None = None
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("*"):
            current = None
            continue
        head = line.rstrip(":").strip().upper()
        matched = None
        for key, sec in _SECTION_KEYS.items():
            if head.startswith(key):
                matched = sec
                break
        if matched is not None:
            current = matched
            continue
        if current is None:
            continue
        parts = line.split()
        if all(_INT.match(p) for p in parts):
            tokens[current].extend(int(p) for p in parts)

    # Precedence: job, #modes, #successors, successors...
    prec = tokens["prec"]
    n_modes = np.zeros(n_jobs, np.int64)
    succ: list[list[int]] = [[] for _ in range(n_jobs)]
    pos = 0
    for j in range(n_jobs):
        if pos + 3 > len(prec):
            raise PSPLIBFormatError(f"{name}: precedence section ends early at job {j + 1}")
        job, nm, ns = prec[pos], prec[pos + 1], prec[pos + 2]
        pos += 3
        if job != j + 1:
            raise PSPLIBFormatError(f"{name}: expected job {j + 1} in precedence, got {job}")
        if nm < 1:
            raise PSPLIBFormatError(f"{name}: job {job} has no modes")
        n_modes[j] = nm
        s = prec[pos : pos + ns]
        if len(s) != ns:
            raise PSPLIBFormatError(f"{name}: job {job} lists fewer than {ns} successors")
        pos += ns
        for x in s:
            if not 1 <= x <= n_jobs:
                raise PSPLIBFormatError(f"{name}: job {job} has unknown successor {x}")
        succ[j] = sorted(set(x - 1 for x in s))

    # Requests: job, then per mode: mode, duration, demands (n_res values)
    req = tokens["req"]
    total = int(n_modes.sum())
    dur = np.zeros(total, np.int32)
    dem = np.zeros((total, n_res), np.int32)
    num = np.zeros(total, np.int32)
    pos = 0
    m = 0
    for j in range(n_jobs):
        if pos >= len(req) or req[pos] != j + 1:
            got = req[pos] if pos < len(req) else "end of section"
            raise PSPLIBFormatError(f"{name}: expected job {j + 1} in requests, got {got}")
        pos += 1
        for i in range(int(n_modes[j])):
            if pos + 2 + n_res > len(req):
                raise PSPLIBFormatError(f"{name}: requests section ends early at job {j + 1}")
            mode = req[pos]
            if mode != i + 1:
                raise PSPLIBFormatError(f"{name}: job {j + 1}: expected mode {i + 1}, got {mode}")
            num[m] = mode
            dur[m] = req[pos + 1]
            dem[m] = req[pos + 2 : pos + 2 + n_res]
            pos += 2 + n_res
            m += 1
    if pos != len(req):
        raise PSPLIBFormatError(f"{name}: unexpected extra numbers in requests section")

    avail = tokens["avail"]
    if len(avail) < n_res:
        raise PSPLIBFormatError(f"{name}: expected {n_res} resource availabilities")
    cap = np.array(avail[:n_res], np.int32)

    # Doubly constrained resources count as one renewable and one non-renewable each.
    r_cols = list(range(n_r)) + list(range(n_r + n_n, n_res))
    n_cols = list(range(n_r, n_r + n_n)) + list(range(n_r + n_n, n_res))
    names = [f"R{i + 1}" for i in range(n_r)] + [f"D{i + 1}(R)" for i in range(n_d)]
    names += [f"N{i + 1}" for i in range(n_n)] + [f"D{i + 1}(N)" for i in range(n_d)]

    info = dict(meta or {})
    proj = tokens["proj"]
    if len(proj) >= 6:
        info.update(rel_date=proj[2], due_date=proj[3], tard_cost=proj[4], mpm_time=proj[5])
    info["file_horizon"] = horizon

    sptr = np.zeros(n_jobs + 1, np.int32)
    sptr[1:] = np.cumsum([len(s) for s in succ])
    sidx = np.array([x for s in succ for x in s], np.int32)
    ptr = np.zeros(n_jobs + 1, np.int32)
    ptr[1:] = np.cumsum(n_modes)
    return Instance(
        name=name,
        job_mode_ptr=ptr,
        mode_number=num,
        duration=dur,
        r_demand=dem[:, r_cols],
        n_demand=dem[:, n_cols],
        r_cap=cap[r_cols],
        n_cap=cap[n_cols],
        succ_ptr=sptr,
        succ_idx=sidx,
        resource_names=names,
        meta=info,
    )


def parse_psplib(path: str | os.PathLike, name: str | None = None) -> Instance:
    """Read a PSPLIB ``.sm`` or ``.mm`` file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    meta = {"path": str(p), "format": p.suffix.lstrip(".").lower()}
    return parse_psplib_text(text, name=name or p.stem, meta=meta)


load_instance = parse_psplib


@dataclass(frozen=True)
class SolutionRow:
    """One row of a PSPLIB solution file (``opt``, ``hrs`` or ``lb``)."""

    parameter: int
    instance: int
    value: int
    extra: tuple[str, ...] = ()


def parse_solutions(path: str | os.PathLike) -> list[SolutionRow]:
    """Read a PSPLIB benchmark file (e.g. ``j30opt.sm``, ``j60hrs.sm``, ``j10opt.mm``).

    Rows are ``parameter instance value [more columns]``; header lines are skipped.
    Values are returned as they appear: PSPLIB uses large sentinels such as 16384 for
    instances without a feasible solution, which callers should treat with care.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = 0
    for i, line in enumerate(lines):
        if re.match(r"^\s*-{5,}\s*$", line):
            start = i + 1
    rows: list[SolutionRow] = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) >= 3 and all(_INT.match(p) for p in parts[:3]):
            rows.append(SolutionRow(int(parts[0]), int(parts[1]), int(parts[2]), tuple(parts[3:])))
    if not rows:
        raise PSPLIBFormatError(f"{path}: no solution rows found")
    return rows
