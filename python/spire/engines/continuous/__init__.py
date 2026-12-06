"""The ``continuous`` engine (PORTING_PLAN.md §5)."""
from .engine import (
    Options,
    channels_from_s,
    compute_projection,
    edges_of,
    filled_intervals,
    refine,
    signed_distance,
    solid_phi,
    surface_of,
)
from .field import Surface, gradient

__all__ = ["Options", "Surface", "channels_from_s", "compute_projection", "edges_of", "filled_intervals", "gradient",
           "refine", "signed_distance", "solid_phi", "surface_of"]
