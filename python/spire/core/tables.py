"""Level-set value <-> channel volume proportion (src/surface_areas_tables.hpp, PORTING_PLAN.md §3.3)."""
from __future__ import annotations

import bisect
import warnings

from . import _volume_tables as vt

_FORWARD = {"Primitive": vt.P_SURFACE_VOL, "Diamond": vt.D_SURFACE_VOL, "Gyroid": vt.G_SURFACE_VOL,
            "I-WF": vt.I_SURFACE_VOL, "Lonsdaleite": vt.L_SURFACE_VOL}
_INVERSE = {"Primitive": vt.P_SURFACE_VOL_INV, "Diamond": vt.D_SURFACE_VOL_INV, "Gyroid": vt.G_SURFACE_VOL_INV,
            "I-WF": vt.I_SURFACE_VOL_INV, "Lonsdaleite": vt.L_SURFACE_VOL_INV}


def _pick(tables, surface: str):
    if surface in tables:
        return tables[surface]
    if surface[:11] == "Lonsdaleite":
        return tables["Lonsdaleite"]
    warnings.warn(f"surface_tables: Unkown surface type {surface!r}", RuntimeWarning, stacklevel=3)
    return vt.GENERAL_INV


def _lookup(table, val: float) -> float:
    keys = [k for k, _ in table]
    i = bisect.bisect_right(keys, val)  # std::map::upper_bound
    if i == 0:
        return table[0][1]
    if i == len(table):
        return table[-1][1]
    hi_p, hi_v = table[i]
    lo_p, lo_v = table[i - 1]
    fraction = (val - lo_p) / (hi_p - lo_p)
    return lo_v + fraction * (hi_v - lo_v)


def get_level(surface: str, vol_prop: float) -> float:
    """``SURFACE_AREAS_TABLES::get_level``: level-set value for a volume proportion of the inner channel."""
    return _lookup(_pick(_FORWARD, surface), vol_prop)


def get_prop(surface: str, level: float) -> float:
    """``SURFACE_AREAS_TABLES::get_prop``: volume proportion of the inner channel for a level-set value."""
    return _lookup(_pick(_INVERSE, surface), level)
