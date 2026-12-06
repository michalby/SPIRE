"""SPIRE: projections of slices of triply periodic minimal surfaces into TEM-like images.

Python port of the C++/Qt SPIRE (tohain/SPIRE). See PORTING_PLAN.md for the design.
"""
from __future__ import annotations

from enum import Enum

__version__ = "0.1.0"


class Engine(str, Enum):
    """Projection engines (PORTING_PLAN.md §4 and §5)."""

    EXACT = "exact"
    CONTINUOUS = "continuous"


from .api import measure_slice, project  # noqa: E402
from .params import Params  # noqa: E402

__all__ = ["Engine", "Params", "__version__", "measure_slice", "project"]
