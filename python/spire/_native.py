"""Access to the optional Rust extension ``spire._kernels``.

The package must import and work without the compiled extension (PORTING_PLAN.md §6.2): callers
ask :func:`kernels` and fall back to the pure-Python references in :mod:`spire._reference`.
"""
from __future__ import annotations

import warnings
from types import ModuleType

_kernels: ModuleType | None
try:
    from . import _kernels  # type: ignore[attr-defined,no-redef]
except ImportError:  # pragma: no cover - depends on the build
    _kernels = None

_warned = False


def kernels() -> ModuleType | None:
    """Return the native module, or ``None`` (warning once) if it is not built."""
    global _warned
    if _kernels is None and not _warned:
        warnings.warn("spire._kernels is not built; using slow pure-Python references", RuntimeWarning, stacklevel=2)
        _warned = True
    return _kernels


def have_kernels() -> bool:
    return _kernels is not None
