"""Duration samplers for stochastic experiments.

A sampler is any callable ``sampler(instance, rng) -> int array[n_modes]`` giving the
actual duration of every mode for one episode. It is called once per ``reset``
(all durations drawn up front), which gives common random numbers across policies
and makes clones deterministic. The agent only ever sees nominal durations.
Zero nominal durations stay zero; positive ones stay at least 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from .instance import Instance

__all__ = [
    "DurationSampler",
    "LognormalFactor",
    "TriangularFactor",
    "UniformFactor",
    "finalize_durations",
]


class DurationSampler(Protocol):
    def __call__(self, instance: Instance, rng: np.random.Generator) -> np.ndarray: ...


def finalize_durations(instance: Instance, raw: np.ndarray) -> np.ndarray:
    """Round, keep zeros at zero and positive durations >= 1; returns int32."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (instance.n_modes,):
        raise ValueError(f"sampler must return {instance.n_modes} durations, got {raw.shape}")
    nominal = instance.duration
    out = np.rint(raw).astype(np.int64)
    out = np.where(nominal > 0, np.maximum(out, 1), 0)
    return out.astype(np.int32)


class UniformFactor:
    """Actual = nominal x U(low, high)."""

    def __init__(self, low: float = 0.75, high: float = 1.5) -> None:
        if not 0 <= low <= high:
            raise ValueError("need 0 <= low <= high")
        self.low, self.high = low, high

    def __call__(self, instance: Instance, rng: np.random.Generator) -> np.ndarray:
        f = rng.uniform(self.low, self.high, size=instance.n_modes)
        return finalize_durations(instance, instance.duration * f)

    def __repr__(self) -> str:
        return f"UniformFactor(low={self.low}, high={self.high})"


class TriangularFactor:
    """Actual = nominal x Triangular(low, mode, high) (right-skewed by default)."""

    def __init__(self, low: float = 0.8, mode: float = 1.0, high: float = 1.6) -> None:
        if not 0 <= low <= mode <= high or low == high:
            raise ValueError("need 0 <= low <= mode <= high and low < high")
        self.low, self.mode, self.high = low, mode, high

    def __call__(self, instance: Instance, rng: np.random.Generator) -> np.ndarray:
        f = rng.triangular(self.low, self.mode, self.high, size=instance.n_modes)
        return finalize_durations(instance, instance.duration * f)

    def __repr__(self) -> str:
        return f"TriangularFactor(low={self.low}, mode={self.mode}, high={self.high})"


class LognormalFactor:
    """Actual = nominal x LogNormal with mean 1 and the given sigma."""

    def __init__(self, sigma: float = 0.3) -> None:
        if sigma < 0:
            raise ValueError("sigma must be >= 0")
        self.sigma = sigma

    def __call__(self, instance: Instance, rng: np.random.Generator) -> np.ndarray:
        f = rng.lognormal(-0.5 * self.sigma**2, self.sigma, size=instance.n_modes)
        return finalize_durations(instance, instance.duration * f)

    def __repr__(self) -> str:
        return f"LognormalFactor(sigma={self.sigma})"
