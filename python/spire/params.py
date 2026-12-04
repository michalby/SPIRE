"""Projection parameters with the C++ setter semantics (src/surface_projection.cpp 1720-2175).

:class:`Params` holds what ``surface_projection`` stores as parameters; :func:`derive` recomputes the
derived state exactly like ``update_geometry`` (PORTING_PLAN.md §2 "Data model").
"""
from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass, field

from .core import lattice, tables
from .core.lattice import SURFACE_CHOICES, c_int, c_round

PARAMETER_NAMES = ("struct_types", "uc_scale_ab", "uc_scale_c", "surface_level", "vol_prop", "slice_thickness",
                   "slice_height", "slice_width", "slice_position", "miller_h", "miller_k", "miller_l",
                   "membrane_width")
PARAMETER_NAMES_HR = ("Structure Type", "Unit Cell Scale Factor (xy)", "Unit Cell Scale Factor (z)", "Level Set",
                      "Volume Proportion", "Slice Thickness", "Slice Height", "Slice Width", "Slice Position",
                      "Orientation h", "Orientation k", "Orientation l", "Membrane(s) width")
PARAMETER_NAMES_SHORT = ("Surface", "UC scale xy", "UC scale z", "Level Set", "Vol. prop.", "Thickness", "Height",
                         "Width", "Position", "h", "k", "l", "mem. width")
IMG_SCALING_CHOICES = ("LIN", "LOG")


class InvalidParameter(ValueError):
    """``invalid_parameter_exception``: the C++ setters raise it after applying their fallback value."""


@dataclass
class Params:
    """Defaults are those of the C++ constructor (not the GUI's)."""

    type: int = 2
    uc_scale_ab: float = 1.0
    uc_scale_c: float = 1.0
    surface_level: float = field(default_factory=lambda: tables.get_level("Primitive", 0.5))
    L: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    slice_position: float = 0.0
    h: int = 0
    k: int = 0
    l: int = 1
    n_points_x: int = 76
    n_points_z: int = 76
    membranes: list[float] = field(default_factory=lambda: [0.0, 0.02])
    channel_filled: list[int] = field(default_factory=lambda: [0, 1, 0])

    def copy(self) -> Params:
        return copy.deepcopy(self)

    # ---------------------------------------------------------------- getters
    @property
    def surface_name(self) -> str:
        return SURFACE_CHOICES[self.type]

    @property
    def channel_vol_prop(self) -> float:
        return tables.get_prop(self.surface_name, self.surface_level)

    @property
    def slice_width(self) -> float:
        return self.L[0]

    @property
    def slice_height(self) -> float:
        return self.L[1]

    @property
    def slice_thickness(self) -> float:
        return self.L[2]

    # ---------------------------------------------------------------- setters (C++ semantics)
    def set_type(self, val: int) -> None:
        if 0 <= val < len(SURFACE_CHOICES):
            self.type = val  # out of range: silently ignored, as in C++

    def set_slice_thickness(self, val: float) -> None:
        if val <= 0:
            raise InvalidParameter("Slice thickness can't be negative or zero")
        self.L[2] = val

    def set_slice_width(self, val: float) -> None:
        if val <= 0:
            raise InvalidParameter("Slice width can't be negative or zero")
        self.L[0] = val

    def set_slice_height(self, val: float) -> None:
        if val <= 0:
            raise InvalidParameter("Slice height can't be negative or zero")
        self.L[1] = val

    def set_slice_position(self, val: float) -> None:
        self.slice_position = val

    def set_surface_level(self, val: float) -> None:
        self.surface_level = val

    def set_channel_vol_prop(self, vol: float) -> None:
        self.surface_level = tables.get_level(self.surface_name, vol)

    def set_uc_scale_ab(self, val: float) -> None:
        self.uc_scale_ab = val

    def set_uc_scale_c(self, val: float) -> None:
        self.uc_scale_c = val

    def validate_uc_scaling(self) -> None:
        if self.type <= 2:
            self.uc_scale_c = self.uc_scale_ab

    def set_h(self, val: int) -> None:
        if val == 0 and self.k == 0 and self.l == 0:
            self.h = 1
            raise InvalidParameter("At least one of hkl must be non-zero")
        self.h = val

    def set_k(self, val: int) -> None:
        if self.h == 0 and val == 0 and self.l == 0:
            self.k = 1
            raise InvalidParameter("At least one of hkl must be non-zero")
        self.k = val

    def set_l(self, val: int) -> None:
        if self.h == 0 and self.k == 0 and val == 0:
            self.l = 1
            raise InvalidParameter("At least one of hkl must be non-zero")
        self.l = val

    def set_hkl(self, h: int, k: int, l: int) -> None:
        """Set all three, non-zero ones first, so no transient (0,0,0) occurs."""
        if h == 0 and k == 0 and l == 0:
            raise InvalidParameter("At least one of hkl must be non-zero")
        for key, val in sorted((("h", h), ("k", k), ("l", l)), key=lambda kv: kv[1] == 0):
            getattr(self, f"set_{key}")(val)

    def set_n_points_x(self, val: int) -> None:
        if val <= 0:
            self.n_points_x = 1
            raise InvalidParameter("n_points_x: Must have a minimum of 1 point")
        self.n_points_x = val

    def set_n_points_z(self, val: int) -> None:
        if val <= 0:
            self.n_points_z = 50
            raise InvalidParameter("n_points_z: Must have a minimum of 1 point")
        self.n_points_z = val

    def set_n_points_z_to_unitcell(self) -> None:
        """Its ``dy`` bug is overwritten by the next ``update_geometry`` (derive), so it is not modelled."""
        val = c_int(self.n_points_x * (self.L[2] / self.L[0]))
        if val <= 0:
            raise InvalidParameter("n_points_z: Must have a minimum of 1 point")
        self.n_points_z = val

    def add_membrane(self, dist: float, width: float) -> None:
        self.membranes += [dist, width]

    def edit_membrane(self, id_: int, dist: float, width: float) -> None:
        if 2 * id_ >= len(self.membranes):
            raise InvalidParameter("Membrane not found")
        if width < 0:
            raise InvalidParameter("Membrane width can't be negative")
        if id_ == 0 and width < 0.02:
            self.membranes[1] = 0.02
            raise InvalidParameter("Width of main membrane can't be less than 0.02")
        if id_ == 0 and dist != 0:
            raise InvalidParameter("Main membrane distance must be 0")
        self.membranes[2 * id_] = dist
        self.membranes[2 * id_ + 1] = width

    def delete_membrane(self, id_: int) -> None:
        if 2 * id_ >= len(self.membranes):
            raise InvalidParameter("Membrane not found")
        if id_ == 0:
            raise InvalidParameter("Main membrane can't be deleted")
        del self.membranes[2 * id_:2 * id_ + 2]

    def set_membranes(self, mems: list[float]) -> None:
        self.membranes = list(mems)
        self.update_channel_fill_container()

    def set_channel_fill(self, fills: list[int]) -> None:
        if len(fills) == len(self.membranes) + 1:  # otherwise silently ignored, as in C++
            self.channel_filled = list(fills)

    def update_channel_fill_container(self) -> None:
        self.channel_filled = [1 if i % 2 == 1 else 0 for i in range(len(self.membranes) + 1)]

    def set_slice_to_primitive_uc(self) -> None:
        cell = lattice.update_a(self.type, self.uc_scale_ab, self.uc_scale_c)
        self.h, self.k, self.l = 0, 0, 1
        self.L = list(cell.a)
        self.slice_position = 0.0

    def set_slice_to_uc(self, margin: float = 0.0) -> None:
        g = derive(self, check_n_points_y=False)
        uc = g.uc_dim_in_orientation
        b2_x = abs(math.cos(g.alpha) * uc[1])
        b2_y = abs(math.sin(g.alpha) * uc[1])
        if uc[2] > 0:
            self.set_slice_thickness(uc[2])
        self.set_slice_width((1.0 + margin) * (uc[0] + b2_x))
        self.set_slice_height((1.0 + margin) * b2_y)

    # ---------------------------------------------------------------- by name
    def set_parameter(self, par: str, val: float) -> None:
        if par == "struct_types":
            self.set_type(c_int(c_round(val)))
        elif par == "uc_scale_ab":
            self.set_uc_scale_ab(val)
        elif par == "uc_scale_c":
            self.set_uc_scale_c(val)
        elif par == "surface_level":
            self.set_surface_level(val)
        elif par == "vol_prop":
            self.set_channel_vol_prop(val)
        elif par == "slice_thickness":
            self.set_slice_thickness(val)
        elif par == "slice_height":
            self.set_slice_height(val)
        elif par == "slice_width":
            self.set_slice_width(val)
        elif par == "slice_position":
            self.set_slice_position(val)
        elif par == "miller_h":
            self.set_h(c_int(c_round(val)))
        elif par == "miller_k":
            self.set_k(c_int(c_round(val)))
        elif par == "miller_l":
            self.set_l(c_int(c_round(val)))
        elif par == "membrane_width":
            for i in range(1, len(self.membranes), 2):
                self.membranes[i] = val

    def get_parameter(self, par: str) -> float:
        values = {
            "struct_types": float(self.type), "uc_scale_ab": self.uc_scale_ab, "uc_scale_c": self.uc_scale_c,
            "surface_level": self.surface_level, "slice_thickness": self.L[2], "slice_height": self.L[1],
            "slice_width": self.L[0], "slice_position": self.slice_position, "miller_h": float(self.h),
            "miller_k": float(self.k), "miller_l": float(self.l),
        }
        if par in values:
            return values[par]
        if par == "vol_prop":
            return self.channel_vol_prop
        if par == "membrane_width":
            for i in range(0, len(self.membranes), 2):
                if self.membranes[i] == 0:
                    return self.membranes[i + 1]
        # C++: no return statement -> undefined behaviour (PORTING_PLAN.md §4.2)
        warnings.warn(f"get_parameter({par!r}) is undefined in SPIRE; returning NaN", RuntimeWarning, stacklevel=2)
        return math.nan


@dataclass(frozen=True)
class Geometry:
    """Derived state, as ``update_geometry`` leaves it."""

    cell: lattice.Cell
    theta: float
    phi: float
    inplane: lattice.InPlane
    n_points_x: int
    n_points_y: int
    n_points_z: int
    dx: float
    dy: float
    dz: float
    L: tuple[float, float, float]
    L_2: tuple[float, float, float]

    @property
    def a(self):
        return self.cell.a

    @property
    def inv_a(self):
        return self.cell.inv_a

    @property
    def alpha(self) -> float:
        return self.inplane.alpha

    @property
    def uc_dim_in_orientation(self):
        return self.inplane.uc_dim_in_orientation

    @property
    def shape(self) -> tuple[int, int, int]:
        """Array shape ``(ny, nx, nz)``; flat index ``z + x*nz + y*nz*nx`` as in C++."""
        return (self.n_points_y, self.n_points_x, self.n_points_z)


def derive(p: Params, check_n_points_y: bool = True) -> Geometry:
    """``update_geometry``: update_a -> orientation -> smallest uc -> n_points_y -> dx, dy, dz."""
    cell = lattice.update_a(p.type, p.uc_scale_ab, p.uc_scale_c)
    theta, phi = lattice.orientation_from_hkl(cell.A_rec, p.h, p.k, p.l)
    inplane = lattice.compute_smallest_uc(cell, p.h, p.k, p.l)
    L = (float(p.L[0]), float(p.L[1]), float(p.L[2]))
    L_2 = (L[0] / 2.0, L[1] / 2.0, L[2] / 2.0)
    ny = c_int(p.n_points_x * (L[1] / L[0]))
    if ny <= 0:
        if check_n_points_y:
            raise InvalidParameter("n_points_y: Must have a minimum of 1 point")
        ny = 1
    return Geometry(cell, theta, phi, inplane, p.n_points_x, ny, p.n_points_z,
                    L[0] / p.n_points_x, L[1] / ny, L[2] / p.n_points_z, L, L_2)
