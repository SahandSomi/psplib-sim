"""Dynamic CPM and observation features, written into preallocated buffers."""

from __future__ import annotations

import numpy as np

from .._jit import njit
from .cpm import cpm_pass
from .layout import (
    FINISHED,
    NR_NONE,
    RUNNING,
    S_ELIG_N,
    S_MAKESPAN,
    S_NFIN,
    S_NLEGAL,
    S_NRMODE,
    S_NSCHED,
    S_SCHEME,
    S_T,
    S_WAIT_OK,
    SCHEME_PARALLEL,
    views,
)

# column layout (kept in sync with observation.py)
N_JOB_BASE = 12
N_JOB_CPM = 5
N_MODE = 10
N_RES = 5
N_GLOBAL = 7


@njit
def dynamic_cpm(ib, sb, basis_dur, deadline):
    """CPM from the current state: started jobs fixed, others not before the clock.

    ``basis_dur`` gives the duration of unstarted jobs. Running jobs use their
    nominal mode duration (at least the elapsed time); finished jobs their actual
    duration. Returns es, ef, ls, lf, length.
    """
    I, S = views(ib, sb)
    (
        n,
        m,
        k,
        l,
        jmp,
        mjob,
        dur,
        rdem,
        ndem,
        rcap,
        ncap,
        sptr,
        sidx,
        pptr,
        pidx,
        topo,
        dummy,
        minn,
        mexec,
    ) = I
    (
        status,
        mode,
        start,
        finish,
        npred,
        freer,
        nrleft,
        heapt,
        heapj,
        edense,
        epos,
        rdense,
        rpos,
        adur,
        mask,
        nrok,
        profile,
        stack,
    ) = S
    t = sb[S_T] if sb[S_SCHEME] == SCHEME_PARALLEL else 0
    d = np.empty(n, np.float64)
    release = np.empty(n, np.float64)
    fixed = np.zeros(n, np.bool_)
    fes = np.zeros(n, np.float64)
    for j in range(n):
        st = status[j]
        if st == FINISHED:
            fixed[j] = True
            fes[j] = start[j]
            d[j] = finish[j] - start[j]
            release[j] = 0.0
        elif st == RUNNING:
            fixed[j] = True
            fes[j] = start[j]
            nom = dur[mode[j]]
            el = t - start[j]
            d[j] = nom if nom >= el else el
            release[j] = 0.0
        else:
            d[j] = basis_dur[j]
            release[j] = t
    return cpm_pass(topo, sptr, sidx, pptr, pidx, d, release, fixed, fes, deadline)


@njit
def fill_features(
    ib, sb, job_static, mode_static, basis_dur, lb, use_cpm, job_x, mode_x, res_x, glob_x, cpm_raw
):
    """Fill observation buffers in place (see observation.py for column meanings).

    With ``use_cpm`` the raw dynamic CPM values go to ``cpm_raw[n, 4]`` (ES, EF, LS,
    LF) and the project length to ``cpm_raw[n, 0]`` (an extra row)."""
    I, S = views(ib, sb)
    (
        n,
        m,
        k,
        l,
        jmp,
        mjob,
        dur,
        rdem,
        ndem,
        rcap,
        ncap,
        sptr,
        sidx,
        pptr,
        pidx,
        topo,
        dummy,
        minn,
        mexec,
    ) = I
    (
        status,
        mode,
        start,
        finish,
        npred,
        freer,
        nrleft,
        heapt,
        heapj,
        edense,
        epos,
        rdense,
        rpos,
        adur,
        mask,
        nrok,
        profile,
        stack,
    ) = S
    parallel = sb[S_SCHEME] == SCHEME_PARALLEL
    t = sb[S_T] if parallel else 0
    inv_lb = 1.0 / lb
    use_nr = sb[S_NRMODE] != NR_NONE

    # ---- jobs
    for j in range(n):
        st = status[j]
        for c in range(4):
            job_x[j, c] = 0.0
        job_x[j, st] = 1.0
        prog = 0.0
        rem = 0.0
        if st == RUNNING:
            nom = dur[mode[j]]
            el = t - start[j]
            prog = 1.0 if nom <= 0 else min(1.0, el / nom)
            rem = max(nom - el, 0) * inv_lb
        elif st == FINISHED:
            prog = 1.0
        else:
            rem = basis_dur[j] * inv_lb
        job_x[j, 4] = prog
        job_x[j, 5] = rem
        for c in range(5):
            job_x[j, 6 + c] = job_static[j, c]
        any_legal = 0.0
        if st == 1:
            for mi in range(jmp[j], jmp[j + 1]):
                if mask[mi]:
                    any_legal = 1.0
                    break
        job_x[j, 11] = any_legal
    if use_cpm:
        es, ef, ls, lf, length = dynamic_cpm(ib, sb, basis_dur, -1.0)
        for j in range(n):
            job_x[j, 12] = (es[j] - t) * inv_lb
            job_x[j, 13] = (ef[j] - t) * inv_lb
            job_x[j, 14] = (ls[j] - t) * inv_lb
            job_x[j, 15] = (lf[j] - t) * inv_lb
            job_x[j, 16] = (ls[j] - es[j]) * inv_lb
            cpm_raw[j, 0] = es[j]
            cpm_raw[j, 1] = ef[j]
            cpm_raw[j, 2] = ls[j]
            cpm_raw[j, 3] = lf[j]
        cpm_raw[n, 0] = length

    # ---- modes
    for mi in range(m):
        j = mjob[mi]
        mode_x[mi, 0] = dur[mi] * inv_lb
        mode_x[mi, 1] = mode_static[mi, 0]
        mode_x[mi, 2] = 1.0 if mask[mi] else 0.0
        mode_x[mi, 3] = 1.0 if (not use_nr or nrok[mi]) else 0.0
        mode_x[mi, 4] = 1.0 if mode[j] == mi else 0.0
        for c in range(4):
            mode_x[mi, 5 + c] = mode_static[mi, 1 + c]
        fits = 1.0
        if parallel:
            for r in range(k):
                if rdem[mi * k + r] > freer[r]:
                    fits = 0.0
                    break
        mode_x[mi, 9] = fits

    # ---- resources: renewable then non-renewable
    ms = sb[S_MAKESPAN]
    for r in range(k):
        cap = rcap[r] if rcap[r] > 0 else 1
        res_x[r, 0] = 1.0
        res_x[r, 1] = 0.0
        if parallel:
            res_x[r, 2] = freer[r] / cap
        else:
            used = 0.0
            for tau in range(ms):
                used += rcap[r] - profile[tau * k + r]
            res_x[r, 2] = 1.0 - (used / (cap * ms) if ms > 0 else 0.0)
        pend = 0.0
        run = 0.0
        for j in range(n):
            st = status[j]
            if st <= 1:
                best = -1.0
                for mi in range(jmp[j], jmp[j + 1]):
                    w = dur[mi] * rdem[mi * k + r]
                    if best < 0 or w < best:
                        best = w
                pend += best
            elif st == RUNNING:
                mi = mode[j]
                remaining = dur[mi] - (t - start[j])
                if remaining > 0:
                    run += remaining * rdem[mi * k + r]
        res_x[r, 3] = pend / (cap * lb)
        res_x[r, 4] = run / (cap * lb)
    for r in range(l):
        row = k + r
        cap = ncap[r] if ncap[r] > 0 else 1
        need = 0.0
        for j in range(n):
            if status[j] <= 1:
                need += minn[j * l + r]
        res_x[row, 0] = 0.0
        res_x[row, 1] = 1.0
        res_x[row, 2] = nrleft[r] / cap
        res_x[row, 3] = need / cap
        res_x[row, 4] = (nrleft[r] - need) / cap

    # ---- globals
    glob_x[0] = (sb[S_T] if parallel else ms) * inv_lb
    glob_x[1] = sb[S_NFIN] / n
    glob_x[2] = sb[S_NSCHED] / n
    glob_x[3] = sb[S_ELIG_N] / n
    glob_x[4] = 1.0 if sb[S_WAIT_OK] else 0.0
    glob_x[5] = 0.0 if parallel else 1.0
    glob_x[6] = sb[S_NLEGAL] / (m if m > 0 else 1)
