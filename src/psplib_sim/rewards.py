"""Reward hook. The default is a placeholder that always returns 0.0.

A reward function is any callable ``reward_fn(transition) -> float``. If it also
has a ``reset(sim)`` method, the environment calls it at every reset (for stateful
rewards). Everything a reward usually needs is in :class:`Transition`; for example
a makespan-based reward could be::

    def makespan_reward(tr):
        return -tr.dt / tr.lb          # episode return = -makespan / LB

    env = SchedulingEnv(pool, reward_fn=makespan_reward)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .engine import Simulator

__all__ = ["RewardFunction", "Transition", "placeholder_reward"]


@dataclass(frozen=True)
class Transition:
    """What happened in one environment step."""

    action: int
    """The agent's action (WAIT = n_modes)."""
    t_before: int
    """Clock (serial scheme: current makespan) before the step."""
    t_after: int
    dt: int
    """Time advanced, including automatic moves (sums to the makespan)."""
    terminated: bool
    dead_end: bool
    lb: int
    """Lower bound of the instance (useful for normalising)."""
    sim: Simulator
    """The simulator after the step (read its state; do not step it)."""
    info: dict[str, Any]


class RewardFunction(Protocol):
    def __call__(self, transition: Transition) -> float: ...


def placeholder_reward(transition: Transition) -> float:
    """Placeholder: always 0.0. Replace with your own reward function."""
    return 0.0
