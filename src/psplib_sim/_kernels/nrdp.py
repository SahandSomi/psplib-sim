"""Non-renewable feasibility: can the unscheduled jobs still get modes within budget?

Mode choice under non-renewable budgets is an order-free multiple-choice knapsack.

* ``bound``: mode m of job j is allowed if ``q[m] + sum(min q of the other
  unscheduled jobs) <= budget`` for every resource. Exact with one resource.
* ``exact`` (two or more resources). A job that has a *jointly minimal* mode (one
  that is smallest on every non-renewable resource at once) can always use it, so
  its use is a constant; only the remaining "conflicted" jobs need a search. For
  those, a dynamic programme is built whose table is indexed by the consumption of
  the first L-1 resources (``<=`` semantics, so tables are monotone) and stores the
  minimum consumption of the last one. Prefix tables P[i] cover the first i
  conflicted jobs and suffix tables S[i] the rest; "everyone but job i" is the
  min-plus combination of P[i] and S[i+1], evaluated at one point per mode.
"""

from __future__ import annotations

import numpy as np

from .._jit import njit

INF = 1 << 29


@njit
def _add_job(old, new, size, nd, strides, caps, jmp, ndem, mexec, l, j):
    """new[c] = min over modes of j of old[c - q[:nd]] + q[nd] (c in '<=' semantics)."""
    for c in range(size):
        new[c] = INF
    for mi in range(jmp[j], jmp[j + 1]):
        if mexec[mi] == 0:
            continue
        base = mi * l
        q_last = ndem[base + nd]
        skip = False
        for d in range(nd):
            if ndem[base + d] > caps[d]:
                skip = True
                break
        if skip:
            continue
        if nd == 1:
            q0 = ndem[base]
            for c in range(q0, size):
                v = old[c - q0] + q_last
                if v < new[c]:
                    new[c] = v
        elif nd == 2:
            q0 = ndem[base]
            q1 = ndem[base + 1]
            w0 = caps[0] + 1
            off = q1 * w0 + q0
            for c1 in range(q1, caps[1] + 1):
                row = c1 * w0
                for c0 in range(q0, w0):
                    c = row + c0
                    v = old[c - off] + q_last
                    if v < new[c]:
                        new[c] = v
        else:
            off = 0
            for d in range(nd):
                off += ndem[base + d] * strides[d]
            for c in range(off, size):
                ok = True
                for d in range(nd):
                    if (c // strides[d]) % (caps[d] + 1) < ndem[base + d]:
                        ok = False
                        break
                if ok:
                    v = old[c - off] + q_last
                    if v < new[c]:
                        new[c] = v
    for c in range(size):
        if new[c] > INF:
            new[c] = INF


@njit
def _combine_ok(pre, suf, nd, strides, caps, xs, threshold):
    """True if min over a <= xs (componentwise) of pre[a] + suf[xs - a] <= threshold."""
    if nd == 1:
        x = xs[0]
        for a in range(x + 1):
            if pre[a] + suf[x - a] <= threshold:
                return True
        return False
    if nd == 2:
        w0 = caps[0] + 1
        x0 = xs[0]
        x1 = xs[1]
        for a1 in range(x1 + 1):
            ra = a1 * w0
            rb = (x1 - a1) * w0
            for a0 in range(x0 + 1):
                if pre[ra + a0] + suf[rb + x0 - a0] <= threshold:
                    return True
        return False
    x_idx = 0
    for d in range(nd):
        x_idx += xs[d] * strides[d]
    for a in range(x_idx + 1):
        inside = True
        for d in range(nd):
            if (a // strides[d]) % (caps[d] + 1) > xs[d]:
                inside = False
                break
        if inside and pre[a] + suf[x_idx - a] <= threshold:
            return True
    return False


@njit
def nr_update(n, l, jmp, ndem, minn, mexec, status, nrleft, nrok, use_exact, table_max):
    """Recompute ``nrok`` for the modes of unscheduled jobs (status 0 or 1).

    Only executable modes (``mexec``) count as options; ``minn`` must be the
    per-job minimum over those modes. Returns (overall_feasible, exact_skipped);
    ``exact_skipped`` is True when the exact DP was wanted but its table would
    exceed ``table_max`` cells, in which case the bound result is used.
    """
    summin = np.zeros(l, np.int64)
    summax = np.zeros(l, np.int64)
    overall = True
    for j in range(n):
        if status[j] <= 1:
            has_mode = False
            for mi in range(jmp[j], jmp[j + 1]):
                if mexec[mi] != 0:
                    has_mode = True
                    break
            if not has_mode:
                overall = False  # an unscheduled job can never run
            for r in range(l):
                summin[r] += minn[j * l + r]
                mx = 0
                for mi in range(jmp[j], jmp[j + 1]):
                    if mexec[mi] == 0:
                        continue
                    v = ndem[mi * l + r]
                    if v > mx:
                        mx = v
                summax[r] += mx
    binding = False
    for r in range(l):
        if summin[r] > nrleft[r]:
            overall = False
        if summax[r] > nrleft[r]:
            binding = True
    for j in range(n):
        unsched = status[j] <= 1
        for mi in range(jmp[j], jmp[j + 1]):
            ok = unsched and mexec[mi] != 0
            if ok:
                for r in range(l):
                    if ndem[mi * l + r] + summin[r] - minn[j * l + r] > nrleft[r]:
                        ok = False
                        break
            nrok[mi] = 1 if ok else 0
    if not overall:
        for mi in range(jmp[n]):
            nrok[mi] = 0
        return False, False
    if not use_exact or l < 2 or not binding:
        return True, False

    # conflicted jobs: unscheduled and without a jointly minimal mode
    conf = np.empty(n, np.int64)
    pos = np.full(n, -1, np.int64)
    k = 0
    fixed = np.zeros(l, np.int64)
    for j in range(n):
        if status[j] > 1:
            continue
        joint = False
        for mi in range(jmp[j], jmp[j + 1]):
            if mexec[mi] == 0:
                continue
            eq = True
            for r in range(l):
                if ndem[mi * l + r] != minn[j * l + r]:
                    eq = False
                    break
            if eq:
                joint = True
                break
        if joint:
            for r in range(l):
                fixed[r] += minn[j * l + r]
        else:
            conf[k] = j
            pos[j] = k
            k += 1
    if k == 0:
        return True, False  # the bound is exact when every job has a jointly minimal mode

    nd = l - 1
    caps = np.empty(l, np.int64)
    for r in range(l):
        caps[r] = nrleft[r] - fixed[r]  # >= 0 because the bound check passed
    strides = np.empty(nd, np.int64)
    size = np.int64(1)
    for d in range(nd):
        strides[d] = size
        size *= caps[d] + 1
        if size > table_max:
            return True, True
    if (k + 1) * size * 2 > 4 * table_max:
        return True, True

    pre = np.empty((k + 1, size), np.int32)
    suf = np.empty((k + 1, size), np.int32)
    pre[0, :] = 0
    suf[k, :] = 0
    for i in range(k):
        _add_job(pre[i], pre[i + 1], size, nd, strides, caps, jmp, ndem, mexec, l, conf[i])
    for i in range(k - 1, -1, -1):
        _add_job(suf[i + 1], suf[i], size, nd, strides, caps, jmp, ndem, mexec, l, conf[i])
    if pre[k, size - 1] > caps[nd]:
        for mi in range(jmp[n]):
            nrok[mi] = 0
        return False, False

    xs = np.empty(nd, np.int64)
    for j in range(n):
        if status[j] > 1:
            continue
        i = pos[j]
        for mi in range(jmp[j], jmp[j + 1]):
            if nrok[mi] == 0:
                continue  # the bound already rules it out
            base = mi * l
            ok = True
            if i < 0:
                # j is not conflicted: its own minimum is inside `fixed`
                x_idx = 0
                for d in range(nd):
                    xs[d] = caps[d] - (ndem[base + d] - minn[j * l + d])
                    if xs[d] < 0:
                        ok = False
                    x_idx += xs[d] * strides[d]
                threshold = caps[nd] - (ndem[base + nd] - minn[j * l + nd])
                if ok:
                    ok = pre[k, x_idx] <= threshold
            else:
                for d in range(nd):
                    xs[d] = caps[d] - ndem[base + d]
                    if xs[d] < 0:
                        ok = False
                threshold = caps[nd] - ndem[base + nd]
                if ok:
                    ok = _combine_ok(pre[i], suf[i + 1], nd, strides, caps, xs, threshold)
            if not ok:
                nrok[mi] = 0
    return True, False
