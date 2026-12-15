"""Low-level kernels against straightforward Python references."""

from __future__ import annotations

import heapq
import itertools

import numpy as np

from psplib_sim._kernels.cpm import topological_order
from psplib_sim._kernels.heap import heap_pop, heap_push
from psplib_sim._kernels.nrdp import nr_update
from psplib_sim._kernels.sparseset import ss_add, ss_contains, ss_remove


def test_heap_matches_heapq():
    rng = np.random.default_rng(0)
    for _ in range(50):
        cap = 64
        ht = np.zeros(cap, np.int32)
        hj = np.zeros(cap, np.int32)
        size = 0
        ref: list[tuple[int, int]] = []
        for _ in range(400):
            if size < cap and (size == 0 or rng.random() < 0.55):
                t, j = int(rng.integers(0, 20)), int(rng.integers(0, 1000))
                size = heap_push(ht, hj, size, t, j)
                heapq.heappush(ref, (t, j))
            else:
                t, j, size = heap_pop(ht, hj, size)
                assert (int(t), int(j)) == heapq.heappop(ref)
            assert size == len(ref)


def test_sparse_set_matches_set():
    rng = np.random.default_rng(1)
    n = 40
    dense = np.zeros(n, np.int32)
    pos = np.full(n, -1, np.int32)
    size = 0
    ref: set[int] = set()
    for _ in range(3000):
        x = int(rng.integers(n))
        if x in ref:
            size = ss_remove(dense, pos, size, x)
            ref.discard(x)
        else:
            size = ss_add(dense, pos, size, x)
            ref.add(x)
        assert size == len(ref)
        assert set(dense[:size].tolist()) == ref
        y = int(rng.integers(n))
        assert bool(ss_contains(pos, y)) == (y in ref)


def test_topological_order_and_cycle_detection():
    # 0 -> 2, 1 -> 2, 2 -> 3
    ptr = np.array([0, 1, 2, 3, 3], np.int32)
    idx = np.array([2, 2, 3], np.int32)
    order, ok = topological_order(4, ptr, idx)
    assert ok
    rank = {int(j): i for i, j in enumerate(order)}
    assert rank[0] < rank[2] and rank[1] < rank[2] and rank[2] < rank[3]
    ptr = np.array([0, 1, 2], np.int32)
    idx = np.array([1, 0], np.int32)
    _, ok = topological_order(2, ptr, idx)
    assert not ok


def _min_demand(jmp, ndem, mexec):
    """Per-job minimum over executable modes (all modes if none is executable)."""
    out = []
    for j in range(len(jmp) - 1):
        sl = slice(jmp[j], jmp[j + 1])
        ex = mexec[sl].astype(bool)
        out.append((ndem[sl][ex] if ex.any() else ndem[sl]).min(axis=0))
    return np.stack(out).astype(np.int32)


def _brute_force(jmp, ndem, mexec, status, left):
    n = len(jmp) - 1
    m = jmp[-1]
    l = ndem.shape[1]
    uns = [j for j in range(n) if status[j] <= 1]

    def modes(u):
        return [mi for mi in range(jmp[u], jmp[u + 1]) if mexec[mi]]

    def fits(chosen):
        tot = np.zeros(l, int)
        for c in chosen:
            tot += ndem[c]
        return bool(np.all(tot <= left))

    expect = np.zeros(m, np.int32)
    for j in uns:
        others = [modes(u) for u in uns if u != j]
        for mi in modes(j):
            expect[mi] = any(fits((mi, *combo)) for combo in itertools.product(*others))
    feasible = any(fits(c) for c in itertools.product(*[modes(u) for u in uns]))
    return expect, feasible


def test_nonrenewable_dp_matches_brute_force():
    rng = np.random.default_rng(0)
    ruled_out = 0
    for _ in range(1500):
        n = int(rng.integers(2, 7))
        l = int(rng.integers(1, 4))
        nm = rng.integers(1, 4, size=n)
        jmp = np.concatenate([[0], np.cumsum(nm)]).astype(np.int32)
        m = int(jmp[-1])
        ndem = rng.integers(0, 6, size=(m, l)).astype(np.int32)
        # some modes cannot run at all (e.g. renewable demand above capacity)
        mexec = (rng.random(m) > 0.15).astype(np.int32)
        minn = _min_demand(jmp, ndem, mexec)
        status = rng.choice([0, 1, 3], size=n, p=[0.4, 0.4, 0.2]).astype(np.int32)
        left = rng.integers(0, 14, size=l).astype(np.int32)
        nrok = np.zeros(m, np.int32)
        feasible, skipped = nr_update(
            n, l, jmp, ndem.ravel(), minn.ravel(), mexec, status, left, nrok, True, 1 << 18
        )
        assert not skipped
        expect, expect_feasible = _brute_force(jmp, ndem, mexec, status, left)
        assert bool(feasible) == expect_feasible
        if expect_feasible:
            assert np.array_equal(nrok, expect), (n, l, status, left, nrok, expect)
        else:
            assert not nrok.any()
        uns_modes = sum(int(nm[j]) for j in range(n) if status[j] <= 1)
        ruled_out += int(expect.sum() < uns_modes)
    assert ruled_out > 100  # the cases are not trivial


def test_nonrenewable_bound_is_necessary():
    """The bound check never rules out a mode that the exact DP allows."""
    rng = np.random.default_rng(3)
    for _ in range(500):
        n, l = 5, 2
        nm = rng.integers(1, 4, size=n)
        jmp = np.concatenate([[0], np.cumsum(nm)]).astype(np.int32)
        m = int(jmp[-1])
        ndem = rng.integers(0, 6, size=(m, l)).astype(np.int32)
        mexec = np.ones(m, np.int32)
        minn = _min_demand(jmp, ndem, mexec)
        status = np.zeros(n, np.int32)
        left = rng.integers(5, 20, size=l).astype(np.int32)
        exact = np.zeros(m, np.int32)
        bound = np.zeros(m, np.int32)
        args = (n, l, jmp, ndem.ravel(), minn.ravel(), mexec, status, left)
        f1, _ = nr_update(*args, exact, True, 1 << 18)
        f2, _ = nr_update(*args, bound, False, 1 << 18)
        if f1:
            assert f2
            assert np.all(bound >= exact)
