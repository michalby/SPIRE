"""``write_parameters`` / ``read_parameters`` (src/surface_projection.cpp 107-283), byte-compatible."""
from __future__ import annotations

from pathlib import Path

from ..params import Params
from .cformat import ostream_double as fd
from .cformat import stod, stoi, str_split
from .lattice import update_a


def format_parameters(p: Params) -> str:
    a = update_a(p.type, p.uc_scale_ab, p.uc_scale_c).a
    out = [" # parameters"]
    out += [f"Lx={fd(p.L[0])}", f"Ly={fd(p.L[1])}", f"Lz={fd(p.L[2])}", f"slice_position={fd(p.slice_position)}"]
    out += [f"ax={fd(a[0])}", f"ay={fd(a[1])}", f"az={fd(a[2])}"]
    out += [f"uc_scale_ab={fd(p.uc_scale_ab)}", f"uc_scale_c={fd(p.uc_scale_c)}"]
    out += [f"surface_level={fd(p.surface_level)}", "<membranes>"]
    for i in range(0, len(p.membranes), 2):
        out.append(f"pos={fd(p.membranes[i])};width={fd(p.membranes[i + 1])}")
    out.append("</membranes>")
    out.append("channel_filled=" + ",".join(str(int(c)) for c in p.channel_filled))
    out += [f"h={p.h}", f"k={p.k}", f"l={p.l}", f"n_points_x={p.n_points_x}", f"n_points_z={p.n_points_z}"]
    out.append(f"type={p.type}")
    return "\n".join(out) + "\n"


def write_parameters(p: Params, path: str | Path) -> None:
    Path(path).write_text(format_parameters(p))


def parse_parameters(text: str, base: Params | None = None) -> Params:
    """Apply a parameter file to ``base`` (default: a fresh :class:`Params`), with the C++ reader's rules.

    ``ax/ay/az`` are read but have no effect: ``update_geometry`` recomputes ``a`` from the scales.
    """
    p = (base or Params()).copy()
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        stripped = line.lstrip(" ")
        if stripped == "" or stripped[0] == "#":
            continue
        parts = str_split(line, "=")
        if not parts:
            continue
        key = parts[0]
        val = parts[1] if len(parts) > 1 else ""
        if key in ("Lx", "Ly", "Lz"):
            p.L["xyz".index(key[1])] = stod(val)
        elif key == "slice_position":
            p.slice_position = stod(val)
        elif key == "uc_scale_ab":
            p.uc_scale_ab = stod(val)
        elif key == "uc_scale_c":
            p.uc_scale_c = stod(val)
        elif key == "surface_level":
            p.surface_level = stod(val)
        elif key == "<membranes>":
            mems: list[float] = []
            while True:
                if i >= len(lines):
                    raise ValueError("unterminated <membranes> block")
                mline = lines[i]
                i += 1
                if mline == "</membranes>":
                    break
                mem = str_split(mline, ";")
                mems.append(stod(str_split(mem[0], "=")[1]))
                mems.append(stod(str_split(mem[1], "=")[1]))
            p.membranes = mems
        elif key == "channel_filled":
            p.channel_filled = [stoi(v) for v in str_split(val, ",")]
        elif key in ("h", "k", "l"):
            setattr(p, key, stoi(val))
        elif key == "n_points_x":
            p.n_points_x = stoi(val)
        elif key == "n_points_z":
            p.n_points_z = stoi(val)
        elif key == "type":
            p.type = stoi(val)
    if len(p.membranes) + 1 != len(p.channel_filled):
        raise ValueError("There was an error reading the parameter file; parameters not completly restored")
    return p


def read_parameters(path: str | Path, base: Params | None = None) -> Params:
    return parse_parameters(Path(path).read_text(), base)
