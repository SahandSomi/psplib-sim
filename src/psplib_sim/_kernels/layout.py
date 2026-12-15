"""Flat int32 buffers for instance data (``ib``) and simulation state (``sb``).

Packing everything into two contiguous arrays keeps the cost of calling a numba
kernel from Python to a couple of argument conversions, and makes ``clone()`` a
single ``memcpy`` of ``sb``. Header slots hold sizes and the offsets of each field.
"""

from __future__ import annotations

from collections import namedtuple
from typing import TYPE_CHECKING

import numpy as np

from .._jit import njit

if TYPE_CHECKING:
    from ..instance import Instance

# ----------------------------------------------------------------- instance buffer
IB_N = 0
IB_M = 1
IB_K = 2
IB_L = 3
IB_H = 4  # horizon bound (sum of longest modes)
IB_O_JMP = 5
IB_O_MJOB = 6
IB_O_DUR = 7
IB_O_RDEM = 8  # M*K
IB_O_NDEM = 9  # M*L
IB_O_RCAP = 10
IB_O_NCAP = 11
IB_O_SPTR = 12
IB_O_SIDX = 13
IB_O_PPTR = 14
IB_O_PIDX = 15
IB_O_TOPO = 16
IB_O_DUMMY = 17
IB_O_MINN = 18  # n*L
IB_O_EXEC = 19  # M
IB_HEADER = 24

# ----------------------------------------------------------------- state buffer
S_T = 0
S_DONE = 1
S_DEAD = 2
S_NFIN = 3
S_NSCHED = 4
S_ELIG_N = 5
S_RUN_N = 6
S_HEAP_N = 7
S_SCHEME = 8  # 0 parallel (clock), 1 serial SGS
S_NRMODE = 9  # 0 none, 1 bound, 2 exact
S_AUTO_SKIP = 10
S_AUTO_FORCED = 11
S_NLEGAL = 12  # number of legal START actions
S_WAIT_OK = 13
S_MAKESPAN = 14  # max finish so far
S_STEPS = 15  # agent decisions
S_INTERNAL = 16  # all applied actions (incl. automatic)
S_STACK_N = 17
S_NR_EXACT_FAIL = 18  # exact DP table too large at some point -> bound used
S_O_STATUS = 20
S_O_MODE = 21
S_O_START = 22
S_O_FINISH = 23
S_O_NPRED = 24
S_O_FREER = 25
S_O_NRLEFT = 26
S_O_HEAPT = 27
S_O_HEAPJ = 28
S_O_EDENSE = 29
S_O_EPOS = 30
S_O_RDENSE = 31
S_O_RPOS = 32
S_O_ADUR = 33  # actual durations [M]
S_O_MASK = 34  # [M+1]
S_O_NROK = 35  # [M]
S_O_PROFILE = 36  # serial: free capacity [H*K]
S_O_STACK = 37  # [n]
S_HEADER = 40

WAITING = 0
ELIGIBLE = 1
RUNNING = 2
FINISHED = 3

SCHEME_PARALLEL = 0
SCHEME_SERIAL = 1

NR_NONE = 0
NR_BOUND = 1
NR_EXACT = 2

#: Largest DP table (cells) for the exact non-renewable check.
NR_TABLE_MAX = 1 << 20


def build_instance_buffer(inst: Instance) -> np.ndarray:
    n, m, k, l = inst.n_jobs, inst.n_modes, inst.n_renewable, inst.n_nonrenewable
    parts: list[tuple[int, np.ndarray]] = [
        (IB_O_JMP, inst.job_mode_ptr),
        (IB_O_MJOB, inst.mode_job),
        (IB_O_DUR, inst.duration),
        (IB_O_RDEM, inst.r_demand.reshape(-1)),
        (IB_O_NDEM, inst.n_demand.reshape(-1)),
        (IB_O_RCAP, inst.r_cap),
        (IB_O_NCAP, inst.n_cap),
        (IB_O_SPTR, inst.succ_ptr),
        (IB_O_SIDX, inst.succ_idx),
        (IB_O_PPTR, inst.pred_ptr),
        (IB_O_PIDX, inst.pred_idx),
        (IB_O_TOPO, inst.topo),
        (IB_O_DUMMY, inst.is_dummy.astype(np.int32)),
        (IB_O_MINN, inst.min_n_demand.reshape(-1)),
        (IB_O_EXEC, inst.mode_executable.astype(np.int32)),
    ]
    size = IB_HEADER + sum(len(a) for _, a in parts)
    ib = np.zeros(size, np.int32)
    ib[IB_N], ib[IB_M], ib[IB_K], ib[IB_L] = n, m, k, l
    ib[IB_H] = inst.horizon_bound + 1
    off = IB_HEADER
    for slot, arr in parts:
        ib[slot] = off
        ib[off : off + len(arr)] = arr
        off += len(arr)
    ib.setflags(write=False)
    return ib


def new_state_buffer(inst: Instance, scheme: int) -> np.ndarray:
    """Allocate a state buffer with header sizes/offsets filled in (contents unset)."""
    n, m, k, l = inst.n_jobs, inst.n_modes, inst.n_renewable, inst.n_nonrenewable
    h = inst.horizon_bound + 1
    sizes = [
        (S_O_STATUS, n),
        (S_O_MODE, n),
        (S_O_START, n),
        (S_O_FINISH, n),
        (S_O_NPRED, n),
        (S_O_FREER, k),
        (S_O_NRLEFT, l),
        (S_O_HEAPT, n),
        (S_O_HEAPJ, n),
        (S_O_EDENSE, n),
        (S_O_EPOS, n),
        (S_O_RDENSE, n),
        (S_O_RPOS, n),
        (S_O_ADUR, m),
        (S_O_MASK, m + 1),
        (S_O_NROK, m),
        (S_O_PROFILE, h * k if scheme == SCHEME_SERIAL else 0),
        (S_O_STACK, n),
    ]
    total = S_HEADER + sum(s for _, s in sizes)
    sb = np.zeros(total, np.int32)
    off = S_HEADER
    for slot, s in sizes:
        sb[slot] = off
        off += s
    sb[S_SCHEME] = scheme
    return sb


InstViews = namedtuple(
    "InstViews",
    "n m k l jmp mjob dur rdem ndem rcap ncap sptr sidx pptr pidx topo dummy minn mexec",
)
StateViews = namedtuple(
    "StateViews",
    "status mode start finish npred freer nrleft heapt heapj edense epos rdense rpos adur "
    "mask nrok profile stack",
)


@njit(inline="always")
def unpack_instance(ib):
    n = ib[IB_N]
    m = ib[IB_M]
    k = ib[IB_K]
    l = ib[IB_L]
    jmp = ib[ib[IB_O_JMP] : ib[IB_O_JMP] + n + 1]
    mjob = ib[ib[IB_O_MJOB] : ib[IB_O_MJOB] + m]
    dur = ib[ib[IB_O_DUR] : ib[IB_O_DUR] + m]
    rdem = ib[ib[IB_O_RDEM] : ib[IB_O_RDEM] + m * k]
    ndem = ib[ib[IB_O_NDEM] : ib[IB_O_NDEM] + m * l]
    rcap = ib[ib[IB_O_RCAP] : ib[IB_O_RCAP] + k]
    ncap = ib[ib[IB_O_NCAP] : ib[IB_O_NCAP] + l]
    sptr = ib[ib[IB_O_SPTR] : ib[IB_O_SPTR] + n + 1]
    sidx = ib[ib[IB_O_SIDX] : ib[IB_O_SIDX] + sptr[n]]
    pptr = ib[ib[IB_O_PPTR] : ib[IB_O_PPTR] + n + 1]
    pidx = ib[ib[IB_O_PIDX] : ib[IB_O_PIDX] + pptr[n]]
    topo = ib[ib[IB_O_TOPO] : ib[IB_O_TOPO] + n]
    dummy = ib[ib[IB_O_DUMMY] : ib[IB_O_DUMMY] + n]
    minn = ib[ib[IB_O_MINN] : ib[IB_O_MINN] + n * l]
    mexec = ib[ib[IB_O_EXEC] : ib[IB_O_EXEC] + m]
    return InstViews(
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
    )


@njit(inline="always")
def unpack_state(sb, n, m, k, l, h):
    status = sb[sb[S_O_STATUS] : sb[S_O_STATUS] + n]
    mode = sb[sb[S_O_MODE] : sb[S_O_MODE] + n]
    start = sb[sb[S_O_START] : sb[S_O_START] + n]
    finish = sb[sb[S_O_FINISH] : sb[S_O_FINISH] + n]
    npred = sb[sb[S_O_NPRED] : sb[S_O_NPRED] + n]
    freer = sb[sb[S_O_FREER] : sb[S_O_FREER] + k]
    nrleft = sb[sb[S_O_NRLEFT] : sb[S_O_NRLEFT] + l]
    heapt = sb[sb[S_O_HEAPT] : sb[S_O_HEAPT] + n]
    heapj = sb[sb[S_O_HEAPJ] : sb[S_O_HEAPJ] + n]
    edense = sb[sb[S_O_EDENSE] : sb[S_O_EDENSE] + n]
    epos = sb[sb[S_O_EPOS] : sb[S_O_EPOS] + n]
    rdense = sb[sb[S_O_RDENSE] : sb[S_O_RDENSE] + n]
    rpos = sb[sb[S_O_RPOS] : sb[S_O_RPOS] + n]
    adur = sb[sb[S_O_ADUR] : sb[S_O_ADUR] + m]
    mask = sb[sb[S_O_MASK] : sb[S_O_MASK] + m + 1]
    nrok = sb[sb[S_O_NROK] : sb[S_O_NROK] + m]
    psize = h * k if sb[S_SCHEME] == SCHEME_SERIAL else 0
    profile = sb[sb[S_O_PROFILE] : sb[S_O_PROFILE] + psize]
    stack = sb[sb[S_O_STACK] : sb[S_O_STACK] + n]
    return StateViews(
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
    )


@njit
def views(ib, sb):
    """Both named tuples of views. A separately compiled function, so that the
    slicing code is generated once and shared by every kernel that needs it."""
    I = unpack_instance(ib)
    S = unpack_state(sb, I.n, I.m, I.k, I.l, ib[IB_H])
    return I, S
