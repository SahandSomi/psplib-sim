"""Array-backed binary min-heap of (time, job) pairs, ordered lexicographically."""

from __future__ import annotations

from .._jit import njit


@njit(inline="always")
def _less(ht, hj, a, b):
    return ht[a] < ht[b] or (ht[a] == ht[b] and hj[a] < hj[b])


@njit(inline="always")
def heap_push(ht, hj, size, t, j):
    """Insert (t, j); returns the new size. Capacity is len(ht)."""
    i = size
    ht[i] = t
    hj[i] = j
    while i > 0:
        p = (i - 1) >> 1
        if _less(ht, hj, i, p):
            ht[i], ht[p] = ht[p], ht[i]
            hj[i], hj[p] = hj[p], hj[i]
            i = p
        else:
            break
    return size + 1


@njit(inline="always")
def heap_pop(ht, hj, size):
    """Remove the minimum; returns (t, j, new_size). size must be > 0."""
    t = ht[0]
    j = hj[0]
    size -= 1
    if size > 0:
        ht[0] = ht[size]
        hj[0] = hj[size]
        i = 0
        while True:
            left = 2 * i + 1
            if left >= size:
                break
            c = left
            right = left + 1
            if right < size and _less(ht, hj, right, left):
                c = right
            if _less(ht, hj, c, i):
                ht[i], ht[c] = ht[c], ht[i]
                hj[i], hj[c] = hj[c], hj[i]
                i = c
            else:
                break
    return t, j, size
