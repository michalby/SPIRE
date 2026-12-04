"""Engine result type (PORTING_PLAN.md §2 "Engine interface")."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..params import Geometry, Params


@dataclass
class ProjectionResult:
    """Arrays use the C++ flat layout ``z + x*nz + y*nz*nx``; ``.shape3`` is ``(ny, nx, nz)``."""

    params: Params
    geometry: Geometry
    projection: np.ndarray  # float32 (ny, nx)
    grid: np.ndarray | None = None  # int16 flat
    channel: np.ndarray | None = None  # int16 flat
    dist2: np.ndarray | None = None  # float32 flat
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def shape3(self) -> tuple[int, int, int]:
        return self.geometry.shape

    def image(self, invert: bool = False, scaling: str = "LIN") -> np.ndarray:
        from ..core.image import get_image

        return get_image(self.projection, invert, scaling)
