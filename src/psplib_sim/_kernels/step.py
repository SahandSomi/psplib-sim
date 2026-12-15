"""Core simulation kernels (parallel / clock-driven and serial SGS schemes).

Actions are global mode indices ``0 .. M-1`` (start that mode of its job) and ``M``
(WAIT: jump to the next completion time; parallel scheme only).

Entry points (``step``, ``apply_action``, ``reset_state``) unpack the flat buffers
once into named tuples of views (``I`` for the instance, ``S`` for the state).

Design notes (compile time and speed):

* All state changes go through one compiled function, :func:`apply_v`, which
  unpacks the views into local arrays once and does its work in a single body.
  Passing the named tuples on to helper functions would cost one reference-count
  increment/decrement per array field at every call (and inlined call), which
  bloats the generated code and slows every step.
* Jobs that finish are pushed on a stack; one loop then releases their successors
  and finishes dummy jobs on the spot (pushing them as well). So the release logic
  exists once, whatever made a job finish.
* ``reset_state`` initialises the buffer and calls ``apply_v`` with action ``-1``
  (settle and refresh only) rather than compiling its own copy of that logic.
* Scalars passed to ``apply_v`` are cast to int64 so that a single compiled
  version serves all callers.
"""

from __future__ import annotations

import numpy as np

from .._jit import njit
from .heap import heap_pop, heap_push
from .layout import (
    ELIGIBLE,
    FINISHED,
    IB_H,
    IB_M,
    NR_EXACT,
    NR_NONE,
    NR_TABLE_MAX,
    RUNNING,
    S_AUTO_FORCED,
    S_AUTO_SKIP,
    S_DEAD,
    S_DONE,
    S_ELIG_N,
    S_HEAP_N,
    S_INTERNAL,
    S_MAKESPAN,
    S_NFIN,
    S_NLEGAL,
    S_NR_EXACT_FAIL,
    S_NRMODE,
    S_NSCHED,
    S_O_MASK,
    S_RUN_N,
    S_SCHEME,
    S_STACK_N,
    S_STEPS,
    S_T,
    S_WAIT_OK,
    SCHEME_PARALLEL,
    WAITING,
    views,
)
from .nrdp import nr_update
from .sparseset import ss_add, ss_remove

#: ``apply_v`` action that changes nothing but settles the state and refreshes the mask.
SETTLE_ONLY = -1


@njit(inline="always")
def earliest_feasible_start(profile, k, rdem, base, es, d, h):
    """Earliest t >= es with ``profile[t:t+d] >= demand`` (jumps past conflicts).

    Returns -1 if no such t fits in the horizon ``h``."""
    t = es
    while True:
        end = t + d
        if end > h:
            return -1
        conflict = -1
        for tau in range(end - 1, t - 1, -1):  # scan backwards: jump past the latest conflict
            row = tau * k
            for r in range(k):
                if profile[row + r] < rdem[base + r]:
                    conflict = tau
                    break
            if conflict >= 0:
                break
        if conflict < 0:
            return t
        t = conflict + 1


@njit
def apply_v(sb, I, S, action, h):
    """Apply ``action`` (no legality check), settle the state and refresh the mask.

    ``action``: ``0..M-1`` start that mode, ``M`` WAIT, ``SETTLE_ONLY`` (-1) only
    release finished jobs and recompute the mask (used by ``reset_state``).
    """
    (n, m, k, l, jmp, mjob, dur, rdem, ndem, rcap, ncap, sptr, sidx, pptr, pidx, topo, dummy,
     minn, mexec) = I  # fmt: skip
    (status, mode, start, finish, npred, freer, nrleft, heapt, heapj, edense, epos, rdense, rpos,
     adur, mask, nrok, profile, stack) = S  # fmt: skip
    parallel = sb[S_SCHEME] == SCHEME_PARALLEL

    # ---------------------------------------------------------------- the action
    if action == m:
        # WAIT: jump to the next completion time and finish every job ending then
        t1 = heapt[0]
        sb[S_T] = t1
        while sb[S_HEAP_N] > 0 and heapt[0] == t1:
            _, j, hn = heap_pop(heapt, heapj, sb[S_HEAP_N])
            sb[S_HEAP_N] = hn
            status[j] = FINISHED
            mi = mode[j]
            for r in range(k):
                freer[r] += rdem[mi * k + r]
            sb[S_RUN_N] = ss_remove(rdense, rpos, sb[S_RUN_N], j)
            sb[S_NFIN] += 1
            stack[sb[S_STACK_N]] = j
            sb[S_STACK_N] += 1
        if t1 > sb[S_MAKESPAN]:
            sb[S_MAKESPAN] = t1
        sb[S_INTERNAL] += 1
    elif action >= 0:
        mi = action
        j = mjob[mi]
        d = adur[mi]
        base = mi * k
        if parallel:
            t = sb[S_T]
        else:
            # serial SGS: earliest precedence- and resource-feasible start
            t = 0
            for p_i in range(pptr[j], pptr[j + 1]):
                f = finish[pidx[p_i]]
                if f > t:
                    t = f
            if d > 0 and k > 0:
                t = earliest_feasible_start(profile, k, rdem, base, t, d, h)
                if t < 0:  # cannot happen within the horizon bound; fail safely
                    sb[S_DEAD] = 1
                    sb[S_DONE] = 1
                    return
                for tau in range(t, t + d):
                    row = tau * k
                    for r in range(k):
                        profile[row + r] -= rdem[base + r]
        sb[S_ELIG_N] = ss_remove(edense, epos, sb[S_ELIG_N], j)
        mode[j] = mi
        start[j] = t
        sb[S_NSCHED] += 1
        for r in range(l):
            nrleft[r] -= ndem[mi * l + r]
        if parallel and d > 0:
            status[j] = RUNNING
            for r in range(k):
                freer[r] -= rdem[base + r]
            finish[j] = t + d
            sb[S_HEAP_N] = heap_push(heapt, heapj, sb[S_HEAP_N], t + d, j)
            sb[S_RUN_N] = ss_add(rdense, rpos, sb[S_RUN_N], j)
        else:
            # serial placement, or a zero-duration job: finished right away
            status[j] = FINISHED
            finish[j] = t + d
            sb[S_NFIN] += 1
            if t + d > sb[S_MAKESPAN]:
                sb[S_MAKESPAN] = t + d
            stack[sb[S_STACK_N]] = j
            sb[S_STACK_N] += 1
        if l > 0 and sb[S_NRMODE] != NR_NONE:
            _, skipped = nr_update(
                n, l, jmp, ndem, minn, mexec, status, nrleft, nrok,
                sb[S_NRMODE] == NR_EXACT, NR_TABLE_MAX,
            )  # fmt: skip
            if skipped:
                sb[S_NR_EXACT_FAIL] = 1
        sb[S_INTERNAL] += 1

    # ---------------------------------------------------------------- settle
    # release the successors of finished jobs; dummies finish as soon as eligible
    while sb[S_STACK_N] > 0:
        sb[S_STACK_N] -= 1
        j = stack[sb[S_STACK_N]]
        for s_i in range(sptr[j], sptr[j + 1]):
            s = sidx[s_i]
            npred[s] -= 1
            if npred[s] != 0:
                continue
            if dummy[s]:
                if parallel:
                    ts = sb[S_T]
                else:
                    ts = 0
                    for p_i in range(pptr[s], pptr[s + 1]):
                        f = finish[pidx[p_i]]
                        if f > ts:
                            ts = f
                status[s] = FINISHED
                mode[s] = jmp[s]
                start[s] = ts
                finish[s] = ts
                sb[S_NSCHED] += 1
                sb[S_NFIN] += 1
                if ts > sb[S_MAKESPAN]:
                    sb[S_MAKESPAN] = ts
                stack[sb[S_STACK_N]] = s
                sb[S_STACK_N] += 1
            else:
                status[s] = ELIGIBLE
                sb[S_ELIG_N] = ss_add(edense, epos, sb[S_ELIG_N], s)

    # ---------------------------------------------------------------- legal actions
    use_nr = sb[S_NRMODE] != NR_NONE
    for i in range(m + 1):
        mask[i] = 0
    cnt = 0
    for e in range(sb[S_ELIG_N]):
        j = edense[e]
        for mi in range(jmp[j], jmp[j + 1]):
            if mexec[mi] == 0:
                continue
            if use_nr and nrok[mi] == 0:
                continue
            if parallel and dur[mi] > 0:
                ok = True
                base = mi * k
                for r in range(k):
                    if rdem[base + r] > freer[r]:
                        ok = False
                        break
                if not ok:
                    continue
            mask[mi] = 1
            cnt += 1
    wait_ok = 1 if (parallel and sb[S_RUN_N] > 0) else 0
    mask[m] = wait_ok
    sb[S_NLEGAL] = cnt
    sb[S_WAIT_OK] = wait_ok
    done_count = sb[S_NFIN] if parallel else sb[S_NSCHED]
    if done_count == n:
        sb[S_DONE] = 1
    elif cnt == 0 and wait_ok == 0:
        sb[S_DEAD] = 1
        sb[S_DONE] = 1


@njit
def apply_action(ib, sb, action):
    I, S = views(ib, sb)
    apply_v(sb, I, S, np.int64(action), ib[IB_H])


@njit(inline="always")
def _single_action(sb, m):
    off = sb[S_O_MASK]
    for a in range(m + 1):
        if sb[off + a]:
            return a
    return -1


@njit(inline="always")
def auto_v(sb, I, S, h):
    """Apply automatic WAITs (auto_skip) and forced moves (auto_forced)."""
    m = I.m
    while sb[S_DONE] == 0:
        if sb[S_AUTO_SKIP] and sb[S_NLEGAL] == 0 and sb[S_WAIT_OK]:
            apply_v(sb, I, S, np.int64(m), h)
            continue
        if sb[S_AUTO_FORCED] and sb[S_NLEGAL] + sb[S_WAIT_OK] == 1:
            apply_v(sb, I, S, np.int64(_single_action(sb, m)), h)
            continue
        break


@njit(inline="always")
def progress_value(sb):
    """Clock (parallel) or current makespan (serial): the quantity dt is measured on."""
    if sb[S_SCHEME] == SCHEME_PARALLEL:
        return sb[S_T]
    return sb[S_MAKESPAN]


@njit
def step(ib, sb, action):
    """Agent step. Returns the time advanced (>= 0), or -1 if the action is illegal."""
    m = ib[IB_M]
    if sb[S_DONE] or action < 0 or action > m:
        return -1
    if sb[sb[S_O_MASK] + action] == 0:
        return -1
    I, S = views(ib, sb)
    h = ib[IB_H]
    before = progress_value(sb)
    apply_v(sb, I, S, np.int64(action), h)
    sb[S_STEPS] += 1
    auto_v(sb, I, S, h)
    return progress_value(sb) - before


@njit
def reset_state(ib, sb):
    """Initialise ``sb`` at time 0. Header flags (scheme, nr mode, auto) and the
    actual durations must already be set. Returns False if the instance is
    infeasible with respect to non-renewable resources."""
    I, S = views(ib, sb)
    h = ib[IB_H]
    (n, m, k, l, jmp, mjob, dur, rdem, ndem, rcap, ncap, sptr, sidx, pptr, pidx, topo, dummy,
     minn, mexec) = I  # fmt: skip
    (status, mode, start, finish, npred, freer, nrleft, heapt, heapj, edense, epos, rdense, rpos,
     adur, mask, nrok, profile, stack) = S  # fmt: skip
    for slot in (
        S_T,
        S_DONE,
        S_DEAD,
        S_NFIN,
        S_NSCHED,
        S_ELIG_N,
        S_RUN_N,
        S_HEAP_N,
        S_NLEGAL,
        S_WAIT_OK,
        S_MAKESPAN,
        S_STEPS,
        S_INTERNAL,
        S_STACK_N,
        S_NR_EXACT_FAIL,
    ):
        sb[slot] = 0
    for j in range(n):
        status[j] = WAITING
        mode[j] = -1
        start[j] = -1
        finish[j] = -1
        npred[j] = pptr[j + 1] - pptr[j]
        epos[j] = -1
        rpos[j] = -1
    for r in range(k):
        freer[r] = rcap[r]
    for r in range(l):
        nrleft[r] = ncap[r]
    for mi in range(m):
        nrok[mi] = 1
    if profile.shape[0] > 0:
        for tau in range(h):
            for r in range(k):
                profile[tau * k + r] = rcap[r]
    feasible = True
    if l > 0 and sb[S_NRMODE] != NR_NONE:
        feasible, skipped = nr_update(
            n, l, jmp, ndem, minn, mexec, status, nrleft, nrok,
            sb[S_NRMODE] == NR_EXACT, NR_TABLE_MAX,
        )  # fmt: skip
        if skipped:
            sb[S_NR_EXACT_FAIL] = 1
    for j in range(n):
        if npred[j] == 0:
            if dummy[j]:  # a dummy without predecessors finishes at time 0
                status[j] = FINISHED
                mode[j] = jmp[j]
                start[j] = 0
                finish[j] = 0
                sb[S_NSCHED] += 1
                sb[S_NFIN] += 1
                stack[sb[S_STACK_N]] = j
                sb[S_STACK_N] += 1
            else:
                status[j] = ELIGIBLE
                sb[S_ELIG_N] = ss_add(edense, epos, sb[S_ELIG_N], j)
    apply_v(sb, I, S, np.int64(SETTLE_ONLY), h)
    auto_v(sb, I, S, h)
    return feasible


@njit
def copy_into(dst, src):
    for i in range(src.shape[0]):
        dst[i] = src[i]


def legal_actions(sb: np.ndarray, m: int) -> np.ndarray:
    off = int(sb[S_O_MASK])
    return np.flatnonzero(sb[off : off + m + 1])
