"""Shared helpers. Tests never use the network.

Tests marked ``data`` need downloaded PSPLIB sets. They look in ``$PSPLIB_SIM_DATA``,
else in ``<repo>/data`` (the folder ``psplib-sim download`` fills during
development), else in the default per-user data folder; missing sets are skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

_REPO_DATA = Path(__file__).resolve().parents[1] / "data"
if "PSPLIB_SIM_DATA" not in os.environ and _REPO_DATA.is_dir():
    os.environ["PSPLIB_SIM_DATA"] = str(_REPO_DATA)

import psplib_sim as ps  # noqa: E402
from psplib_sim import datasets as D  # noqa: E402

SM_SAMPLE = ("sm:j30", "sm:j60", "sm:j120")
MM_SAMPLE = ("mm:j10", "mm:j20", "mm:j30", "mm:c15", "mm:m2", "mm:n3", "mm:r5")


def has_set(spec: str) -> bool:
    try:
        return len(D.instance_files(spec)) > 0
    except (FileNotFoundError, ValueError):
        return False


def needs(*specs: str):
    """Mark a test as needing downloaded sets (skipped when they are missing)."""
    missing = [s for s in specs if not has_set(s)]
    return [
        pytest.mark.data,
        pytest.mark.skipif(bool(missing), reason=f"PSPLIB sets not downloaded: {missing}"),
    ]


def apply_marks(*marks):
    def deco(f):
        for m in marks:
            f = m(f)
        return f

    return deco


def sample(spec: str, k: int) -> list[ps.Instance]:
    """``k`` instances spread evenly over a set (deterministic)."""
    pool = ps.InstancePool(spec)
    idx = np.unique(np.linspace(0, len(pool) - 1, k).round().astype(int))
    return [pool[int(i)] for i in idx]


def random_episode(
    sim: ps.Simulator, rng: np.random.Generator, p_wait: float = 0.3
) -> tuple[int, list[int]]:
    """Play random legal actions to the end. Returns (sum of dt, actions taken).

    Asserts the invariant that an unfinished episode always has a legal action.
    """
    total = 0
    actions = []
    while not sim.done:
        legal = sim.legal_actions()
        assert len(legal) > 0, "unfinished episode without a legal action"
        if sim.wait_allowed and (sim.n_legal_starts == 0 or rng.random() < p_wait):
            a = sim.WAIT
        else:
            starts = legal[legal != sim.WAIT]
            a = int(rng.choice(starts))
        total += sim.step(a)
        actions.append(int(a))
    return total, actions


@pytest.fixture
def toy_sm() -> ps.Instance:
    return ps.toy_instance("toy_sm")


@pytest.fixture
def toy_mm() -> ps.Instance:
    return ps.toy_instance("toy_mm")


@pytest.fixture
def chain() -> ps.Instance:
    """Hand-made network for CPM checks (0-based jobs, single mode, one resource).

    0 -> 1 (3) -> 3 (4) -> 5
    0 -> 2 (2) -> 3, 2 -> 4 (6) -> 5
    """
    return ps.Instance.from_data(
        modes=[
            [(0, [0], [])],
            [(3, [2], [])],
            [(2, [1], [])],
            [(4, [2], [])],
            [(6, [1], [])],
            [(0, [0], [])],
        ],
        successors=[[1, 2], [3], [3, 4], [5], [5], []],
        r_cap=[3],
        name="chain",
    )
