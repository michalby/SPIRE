"""Channel-volume tables, ``get_channel_proportions`` (src/get_channel_proportions.cpp).

For each surface type, the channel volumes of one unit cell over the level sets ``-3.5, -3.4, … ≤ 3.52``
(accumulated in double), written to ``vols_<name>.dat`` as a readable table followed by the two C++ maps
``<name>_SURFACE_VOL`` (volume proportion → level) and ``<name>_SURFACE_VOL_INV`` (level → proportion)
that ``src/surface_areas_tables.hpp`` holds. The C++ only does type 3 (its loop is hard-coded); any type
can be chosen here. The slice is the (001) unit cell of the default type (Primitive), as in the C++.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .config import GlobalSettings
from .core.cformat import ostream_double as fmt
from .core.lattice import SURFACE_CHOICES
from .params import Params, derive


@dataclass
class VolumeTable:
    name: str
    levels: list[float]
    volumes: list[list[float]]  # per level: channel 1, membrane, channel 2

    def proportions(self) -> list[float]:
        return [(v[0] + v[1] * 0.5) / (v[0] + v[1] + v[2]) for v in self.volumes]


def level_range(begin: float = -3.5, end: float = 3.52, step: float = 0.1) -> list[float]:
    out, x = [], begin
    while x <= end:
        out.append(x)
        x += step
    return out


def unit_cell_params(res: int = 200) -> Params:
    p = Params()
    for f, v in (("set_slice_width", 1), ("set_slice_height", 1), ("set_slice_thickness", 1),
                 ("set_slice_position", 0), ("set_uc_scale_ab", 1), ("set_uc_scale_c", 1)):
        getattr(p, f)(v)
    p.set_hkl(0, 0, 1)
    dim = derive(p).uc_dim_in_orientation
    p.set_slice_width(dim[0])
    p.set_slice_height(dim[1])
    p.set_slice_thickness(dim[2])
    p.set_n_points_x(res)
    p.set_n_points_z_to_unitcell()
    return p


def channel_proportions(type_: int, res: int = 200, levels: Sequence[float] | None = None,
                        gs: GlobalSettings | None = None, backend: str = "auto",
                        progress: Callable[[int, int], None] | None = None) -> VolumeTable:
    from . import measure as M

    p = unit_cell_params(res)
    p.set_type(type_)
    lv = level_range() if levels is None else list(levels)
    vols = []
    for i, level in enumerate(lv):
        p.set_surface_level(level)
        vols.append(M.compute_volume(M.prepare(p, gs, backend)))
        if progress:
            progress(i + 1, len(lv))
    return VolumeTable(SURFACE_CHOICES[type_], lv, vols)


def format_table(t: VolumeTable) -> str:
    lines = [fmt(lv) + " " + "".join(" " + fmt(v) for v in vols) for lv, vols in zip(t.levels, t.volumes, strict=True)]
    prop = t.proportions()
    out = "".join(ln + "\n" for ln in lines) + "\n\n\n"
    out += f"const std::map<double, double> {t.name}_SURFACE_VOL = {{"
    out += ", ".join(f"{{{fmt(pr)}, {fmt(lv)}}}" for pr, lv in zip(prop, t.levels, strict=True)) + "};\n\n\n"
    out += f"const std::map<double, double> {t.name}_SURFACE_VOL_INV = {{"
    out += ", ".join(f"{{{fmt(lv)}, {fmt(pr)}}}" for pr, lv in zip(prop, t.levels, strict=True)) + "};"
    return out


def write_table(t: VolumeTable, folder: str | Path = ".") -> Path:
    path = Path(folder) / f"vols_{t.name}.dat"
    path.write_text(format_table(t))
    return path
