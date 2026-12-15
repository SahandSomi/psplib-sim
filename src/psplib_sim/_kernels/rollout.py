"""Whole-episode rollouts with priority rules, entirely inside numba.

Job choice: among eligible jobs with at least one legal mode, the highest priority
wins (``alpha < 0``) or a job is drawn with probability proportional to
``(prio - min_prio + 1) ** alpha`` (regret-based biased random sampling; ``alpha = 0``
is uniform). WAIT is taken only when no job can start, so in the parallel scheme a
rollout builds a non-delay schedule; in the serial scheme it builds an active one.

Mode rules: 0 = shortest duration, 1 = least non-renewable use (relative to
capacity), 2 = uniformly random.
"""

from __future__ import annotations

import numpy as np

from .._jit import njit
from .layout import (
    IB_H,
    S_DEAD,
    S_DONE,
    S_ELIG_N,
    S_MAKESPAN,
    S_NLEGAL,
    S_O_EDENSE,
    S_O_MASK,
    unpack_instance,
)
from .step import apply_v, copy_into, views

MODE_SHORTEST = 0
MODE_LEAST_NR = 1
MODE_RANDOM = 2


@njit(inline="always")
def _nr_ratio(mi, l, ndem, ncap):
    s = 0.0
    for r in range(l):
        if ncap[r] > 0:
            s += ndem[mi * l + r] / ncap[r]
    return s


@njit(inline="always")
def _pick_mode(j, jmp, dur, ndem, ncap, l, mask_off, sb, mode_rule):
    best = -1
    cnt = 0
    for mi in range(jmp[j], jmp[j + 1]):
        if sb[mask_off + mi] == 0:
            continue
        cnt += 1
        if best < 0:
            best = mi
            continue
        if mode_rule == MODE_RANDOM:
            # reservoir sampling: keep mi with probability 1/cnt
            if np.random.random() * cnt < 1.0:
                best = mi
        elif mode_rule == MODE_LEAST_NR:
            a = _nr_ratio(mi, l, ndem, ncap)
            b = _nr_ratio(best, l, ndem, ncap)
            if a < b - 1e-12 or (abs(a - b) <= 1e-12 and dur[mi] < dur[best]):
                best = mi
        else:
            if dur[mi] < dur[best]:
                best = mi
            elif dur[mi] == dur[best]:
                if _nr_ratio(mi, l, ndem, ncap) < _nr_ratio(best, l, ndem, ncap) - 1e-12:
                    best = mi
    return best


@njit
def choose_action(ib, sb, prio, mode_rule, alpha):
    """Priority-rule action for the current state (WAIT = M when nothing can start)."""
    I = unpack_instance(ib)
    return choose_v(sb, I.m, I.l, I.jmp, I.dur, I.ndem, I.ncap, prio, mode_rule, alpha)


@njit(inline="always")
def choose_v(sb, m, l, jmp, dur, ndem, ncap, prio, mode_rule, alpha):
    if sb[S_NLEGAL] == 0:
        return m
    mask_off = sb[S_O_MASK]
    e_off = sb[S_O_EDENSE]
    ne = sb[S_ELIG_N]
    # candidate jobs = eligible jobs with a legal mode
    best_j = -1
    minp = np.inf
    total = 0.0
    if alpha >= 0.0:
        for e in range(ne):
            j = sb[e_off + e]
            for mi in range(jmp[j], jmp[j + 1]):
                if sb[mask_off + mi]:
                    if prio[j] < minp:
                        minp = prio[j]
                    break
        for e in range(ne):
            j = sb[e_off + e]
            for mi in range(jmp[j], jmp[j + 1]):
                if sb[mask_off + mi]:
                    total += (prio[j] - minp + 1.0) ** alpha
                    break
        u = np.random.random() * total
        acc = 0.0
        for e in range(ne):
            j = sb[e_off + e]
            for mi in range(jmp[j], jmp[j + 1]):
                if sb[mask_off + mi]:
                    acc += (prio[j] - minp + 1.0) ** alpha
                    best_j = j
                    break
            if best_j >= 0 and acc >= u:
                break
    else:
        for e in range(ne):
            j = sb[e_off + e]
            has = False
            for mi in range(jmp[j], jmp[j + 1]):
                if sb[mask_off + mi]:
                    has = True
                    break
            if not has:
                continue
            if best_j < 0 or prio[j] > prio[best_j] or (prio[j] == prio[best_j] and j < best_j):
                best_j = j
    return _pick_mode(best_j, jmp, dur, ndem, ncap, l, mask_off, sb, mode_rule)


@njit
def rollout(ib, sb, prio, mode_rule, alpha):
    """Run to the end in place. Returns the makespan, or -1 on a dead end."""
    I, S = views(ib, sb)
    return rollout_v(sb, I, S, prio, mode_rule, alpha, ib[IB_H])


@njit(inline="always")
def rollout_v(sb, I, S, prio, mode_rule, alpha, h):
    m = I.m
    l = I.l
    jmp = I.jmp
    dur = I.dur
    ndem = I.ndem
    ncap = I.ncap
    while sb[S_DONE] == 0:
        a = choose_v(sb, m, l, jmp, dur, ndem, ncap, prio, mode_rule, alpha)
        apply_v(sb, I, S, np.int64(a), h)
    if sb[S_DEAD]:
        return -1
    return sb[S_MAKESPAN]


@njit
def multi_rollout(ib, sb0, prio, mode_rule, alpha, seed, passes, first_deterministic):
    """Best of ``passes`` rollouts from ``sb0`` (left unchanged).

    Returns (best makespan or -1, number of feasible rollouts, state buffer of the best).
    """
    if seed >= 0:
        np.random.seed(seed)
    best_ms = -1
    feasible = 0
    best = sb0.copy()
    work = sb0.copy()
    I, S = views(ib, work)
    h = ib[IB_H]
    for p in range(passes):
        copy_into(work, sb0)
        a = -1.0 if (first_deterministic and p == 0) else alpha
        ms = rollout_v(work, I, S, prio, mode_rule, a, h)
        if ms >= 0:
            feasible += 1
            if best_ms < 0 or ms < best_ms:
                best_ms = ms
                copy_into(best, work)
    return best_ms, feasible, best
