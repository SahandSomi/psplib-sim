"""Sparse set over 0..n-1: O(1) add / remove / contains, dense iteration.

``dense[:size]`` holds the members; ``pos[x]`` is x's index in ``dense`` or -1.
"""

from __future__ import annotations

from .._jit import njit


@njit(inline="always")
def ss_add(dense, pos, size, x):
    """Add x (must be absent); returns the new size."""
    dense[size] = x
    pos[x] = size
    return size + 1


@njit(inline="always")
def ss_remove(dense, pos, size, x):
    """Remove x (must be present); returns the new size."""
    i = pos[x]
    last = dense[size - 1]
    dense[i] = last
    pos[last] = i
    pos[x] = -1
    return size - 1


@njit(inline="always")
def ss_contains(pos, x):
    return pos[x] >= 0
