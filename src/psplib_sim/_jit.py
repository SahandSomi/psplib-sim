"""JIT helper: numba when available, plain Python otherwise.

All kernels are written in the subset of Python that numba compiles, so the same
code also runs (slowly) without numba. Set ``NUMBA_DISABLE_JIT=1`` to force the
pure-Python path, e.g. for debugging or to cross-check results.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

try:  # pragma: no cover - exercised implicitly
    import numba as _numba

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _numba = None
    HAVE_NUMBA = False


def njit(func: F | None = None, **kwargs: Any) -> Any:
    """``numba.njit(cache=True)`` if numba is installed, identity otherwise."""
    opts = {"cache": True, "nogil": True}
    opts.update(kwargs)

    def wrap(f: F) -> F:
        if HAVE_NUMBA:
            return _numba.njit(**opts)(f)
        return f

    if func is not None:
        return wrap(func)
    return wrap


def jit_enabled() -> bool:
    """True when kernels are compiled (numba present and not disabled)."""
    if not HAVE_NUMBA:
        return False
    from numba.core import config

    return not config.DISABLE_JIT
