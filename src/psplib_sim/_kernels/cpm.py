"""Critical path method: forward/backward passes over CSR precedence arrays."""

from __future__ import annotations

import numpy as np

from .._jit import njit


@njit
def cpm_pass(topo, succ_ptr, succ_idx, pred_ptr, pred_idx, dur, release, fixed, fixed_es, deadline):
    """Classic CPM (precedence only, resources ignored).

    Parameters
    ----------
    topo : int32[n]        topological order of the jobs
    dur : float64[n]       duration used for each job
    release : float64[n]   earliest allowed start of each job (e.g. current time)
    fixed : bool[n]        jobs whose start is already fixed
    fixed_es : float64[n]  the fixed start (used where ``fixed`` is True)
    deadline : float       project deadline for the backward pass; < 0 means the
                           project length found by the forward pass

    Returns
    -------
    es, ef, ls, lf : float64[n] each, and the project length (max ef).
    """
    n = topo.shape[0]
    es = np.empty(n, np.float64)
    ef = np.empty(n, np.float64)
    ls = np.empty(n, np.float64)
    lf = np.empty(n, np.float64)
    length = 0.0
    for idx in range(n):
        j = topo[idx]
        if fixed[j]:
            s = fixed_es[j]
        else:
            s = release[j]
            for p_i in range(pred_ptr[j], pred_ptr[j + 1]):
                p = pred_idx[p_i]
                if ef[p] > s:
                    s = ef[p]
        es[j] = s
        ef[j] = s + dur[j]
        if ef[j] > length:
            length = ef[j]
    d = length if deadline < 0 else deadline
    for idx in range(n - 1, -1, -1):
        j = topo[idx]
        f = d
        for s_i in range(succ_ptr[j], succ_ptr[j + 1]):
            s = succ_idx[s_i]
            if ls[s] < f:
                f = ls[s]
        lf[j] = f
        ls[j] = f - dur[j]
    return es, ef, ls, lf, length


@njit
def topological_order(n, succ_ptr, succ_idx):
    """Kahn's algorithm; returns (order, ok). ok is False if there is a cycle."""
    indeg = np.zeros(n, np.int32)
    for j in range(n):
        for s_i in range(succ_ptr[j], succ_ptr[j + 1]):
            indeg[succ_idx[s_i]] += 1
    order = np.empty(n, np.int32)
    queue = np.empty(n, np.int32)
    head = 0
    tail = 0
    for j in range(n):
        if indeg[j] == 0:
            queue[tail] = j
            tail += 1
    k = 0
    while head < tail:
        j = queue[head]
        head += 1
        order[k] = j
        k += 1
        for s_i in range(succ_ptr[j], succ_ptr[j + 1]):
            s = succ_idx[s_i]
            indeg[s] -= 1
            if indeg[s] == 0:
                queue[tail] = s
                tail += 1
    return order, k == n


@njit
def total_successors(topo, succ_ptr, succ_idx):
    """Number of (transitive) successors of each job, via bitsets in reverse topo order."""
    n = topo.shape[0]
    words = (n + 63) // 64
    bits = np.zeros((n, words), np.uint64)
    count = np.zeros(n, np.int32)
    one = np.uint64(1)
    for idx in range(n - 1, -1, -1):
        j = topo[idx]
        for s_i in range(succ_ptr[j], succ_ptr[j + 1]):
            s = succ_idx[s_i]
            bits[j, s // 64] |= one << np.uint64(s % 64)
            for w in range(words):
                bits[j, w] |= bits[s, w]
        c = 0
        for w in range(words):
            x = bits[j, w]
            while x:
                x &= x - one
                c += 1
        count[j] = c
    return count
