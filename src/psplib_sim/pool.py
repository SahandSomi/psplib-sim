"""A collection of instances to train or evaluate on."""

from __future__ import annotations

import glob as _glob
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import datasets as D
from .instance import Instance
from .parser import parse_psplib

__all__ = ["InstancePool"]

Source = str | os.PathLike | Instance


@dataclass
class _Entry:
    name: str
    path: Path | None
    instance: Instance | None
    set_name: str | None
    mode: str | None
    parameter: int | None
    number: int | None
    bounds: D.Bounds | None

    @property
    def group(self) -> str:
        if self.set_name is not None and self.parameter is not None:
            return f"{self.mode}:{self.set_name}:{self.parameter}"
        return self.name


class InstancePool:
    """Instances from PSPLIB sets, folders, files or :class:`Instance` objects.

    Sources can be mixed::

        InstancePool("sm:j30")                    # a downloaded set
        InstancePool(["sm:j30", "mm:j10", "c15"]) # several sets, RCPSP and MRCPSP
        InstancePool("path/to/folder")            # every .sm/.mm file inside
        InstancePool("path/to/j30*.sm")           # glob
        InstancePool([inst_a, inst_b])            # Instance objects

    Files are parsed lazily and cached. For PSPLIB sets the benchmark values are
    attached as ``instance.meta["bounds"]`` (see :class:`psplib_sim.datasets.Bounds`).
    """

    def __init__(
        self,
        sources: Source | Sequence[Source],
        *,
        root: str | os.PathLike | None = None,
        cache: bool = True,
        seed: int | None = None,
    ) -> None:
        self.root = root
        self.cache = cache
        self._rng = np.random.default_rng(seed)
        self._entries: list[_Entry] = []
        self._order: np.ndarray | None = None
        self._cursor = 0
        if isinstance(sources, (str, os.PathLike, Instance)):
            sources = [sources]
        for src in sources:
            self._add(src)
        if not self._entries:
            raise ValueError("the instance pool is empty")

    @classmethod
    def _from_entries(cls, entries: list[_Entry], like: InstancePool) -> InstancePool:
        new = object.__new__(cls)
        new.root, new.cache = like.root, like.cache
        new._rng = np.random.default_rng(like._rng.integers(2**63))
        new._entries, new._order, new._cursor = entries, None, 0
        return new

    def _add(self, src: Source) -> None:
        if isinstance(src, Instance):
            b = src.meta.get("bounds")
            self._entries.append(_Entry(src.name, None, src, None, None, None, None, b))
            return
        s = str(src)
        p = Path(s)
        if p.is_file():
            self._add_files([p], None, None)
        elif p.is_dir():
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".sm", ".mm"))
            self._add_files(files, None, None)
        elif any(ch in s for ch in "*?["):
            self._add_files([Path(f) for f in sorted(_glob.glob(s))], None, None)
        else:
            mode, name = D.parse_set_spec(s)
            files = D.instance_files(f"{mode}:{name}", self.root)
            self._add_files(files, mode, name)

    def _add_files(self, files: Iterable[Path], mode: str | None, set_name: str | None) -> None:
        bounds_cache: dict[tuple[str, str], dict[str, D.Bounds]] = {}
        for f in files:
            m, sname = mode, set_name
            if sname is None:
                m, sname = _guess_set(f)
            param = number = None
            bounds = None
            if sname is not None and m is not None:
                pi = D._split_name(sname, f.stem)
                if pi:
                    param, number = pi
                key = (m, sname)
                if key not in bounds_cache:
                    try:
                        bounds_cache[key] = D.load_bounds(f"{m}:{sname}", self.root)
                    except (FileNotFoundError, ValueError):
                        bounds_cache[key] = {}
                bounds = bounds_cache[key].get(f.stem)
            self._entries.append(_Entry(f.stem, f, None, sname, m, param, number, bounds))

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, i: int) -> Instance:
        e = self._entries[i]
        if e.instance is not None:
            return e.instance
        assert e.path is not None
        inst = parse_psplib(e.path)
        inst.meta.update(
            {
                k: v
                for k, v in (
                    ("set", e.set_name),
                    ("mode", e.mode),
                    ("parameter", e.parameter),
                    ("instance_number", e.number),
                    ("bounds", e.bounds),
                )
                if v is not None
            }
        )
        if e.bounds is not None:
            if e.bounds.optimum is not None:
                inst.meta["optimal"] = e.bounds.optimum
            if e.bounds.best_known is not None:
                inst.meta["best_known"] = e.bounds.best_known
        if self.cache:
            e.instance = inst
        return inst

    def __iter__(self) -> Iterator[Instance]:
        for i in range(len(self)):
            yield self[i]

    @property
    def names(self) -> list[str]:
        return [e.name for e in self._entries]

    def sample(self, rng: np.random.Generator | None = None) -> Instance:
        """A uniformly random instance."""
        r = rng or self._rng
        return self[int(r.integers(len(self)))]

    def next(self, shuffle: bool = True) -> Instance:
        """Instances in (shuffled) order, cycling; each epoch reshuffles."""
        if self._order is None or self._cursor >= len(self._order):
            self._order = self._rng.permutation(len(self)) if shuffle else np.arange(len(self))
            self._cursor = 0
        i = int(self._order[self._cursor])
        self._cursor += 1
        return self[i]

    def filter(self, keep: Callable[[_Entry], bool]) -> InstancePool:
        """Sub-pool of entries for which ``keep(entry)`` is true (entry has ``name``,
        ``set_name``, ``mode``, ``parameter``, ``number``, ``bounds``)."""
        return InstancePool._from_entries([e for e in self._entries if keep(e)], self)

    def split(
        self, fractions: Sequence[float] = (0.8, 0.1, 0.1), seed: int = 0, by: str = "parameter"
    ) -> tuple[InstancePool, ...]:
        """Split into disjoint pools.

        ``by="parameter"`` keeps every PSPLIB parameter group (same generator
        settings) inside one split, so test instances come from unseen groups;
        ``by="instance"`` splits instances individually.
        """
        if by not in ("parameter", "instance"):
            raise ValueError("by must be 'parameter' or 'instance'")
        fr = np.asarray(fractions, np.float64)
        if np.any(fr < 0) or fr.sum() <= 0:
            raise ValueError("fractions must be non-negative and not all zero")
        fr = fr / fr.sum()
        keys = [e.group if by == "parameter" else e.name for e in self._entries]
        uniq = sorted(set(keys))
        order = np.random.default_rng(seed).permutation(len(uniq))
        bounds = np.round(np.cumsum(fr) * len(uniq)).astype(int)
        part_of = {}
        start = 0
        for p, end in enumerate(bounds):
            for idx in order[start:end]:
                part_of[uniq[idx]] = p
            start = end
        parts: list[list[_Entry]] = [[] for _ in fr]
        for e, k in zip(self._entries, keys, strict=True):
            parts[part_of[k]].append(e)
        if not all(parts):
            raise ValueError(
                f"split into {len(fr)} parts left one empty ({len(uniq)} groups); "
                "use fewer parts, other fractions or by='instance'"
            )
        return tuple(InstancePool._from_entries(p, self) for p in parts)

    def __repr__(self) -> str:
        sets = sorted({f"{e.mode}:{e.set_name}" for e in self._entries if e.set_name})
        return f"InstancePool({len(self)} instances{', sets ' + ', '.join(sets) if sets else ''})"


def _guess_set(path: Path) -> tuple[str | None, str | None]:
    """Recognise ``<data>/<mode>/<set>/<file>`` layouts and PSPLIB-style names."""
    mode = path.suffix.lower().lstrip(".")
    if mode not in ("sm", "mm"):
        return None, None
    parent = path.parent.name.lower()
    known = D.SM_SETS if mode == "sm" else D.MM_SETS
    if parent in known and D._split_name(parent, path.stem):
        return mode, parent
    for s in sorted(known, key=len, reverse=True):
        if D._split_name(s, path.stem.lower()):
            return mode, s
    return mode, None
