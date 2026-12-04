"""Build port objects from golden-case parameters, in the same order as tools/golden/dump.cpp."""
from __future__ import annotations

from spire.params import Params


def _list(s: str) -> list[float]:
    return [float(x) for x in str(s).split(",") if x != ""]


def params_from_case(case: dict) -> Params:
    c = case["params"]
    p = Params()
    if "type" in c:
        p.set_type(int(c["type"]))
    if "uc_ab" in c:
        p.set_uc_scale_ab(float(c["uc_ab"]))
    if "uc_c" in c:
        p.set_uc_scale_c(float(c["uc_c"]))
    for pass_ in (0, 1):
        for key in ("h", "k", "l"):
            if key in c and ((int(c[key]) != 0) == (pass_ == 0)):
                getattr(p, f"set_{key}")(int(c[key]))
    if "width" in c:
        p.set_slice_width(float(c["width"]))
    if "height" in c:
        p.set_slice_height(float(c["height"]))
    if "thickness" in c:
        p.set_slice_thickness(float(c["thickness"]))
    if "position" in c:
        p.set_slice_position(float(c["position"]))
    if "mem" in c:
        p.set_membranes(_list(c["mem"]))
    if "fill" in c:
        p.set_channel_fill([int(v) for v in _list(c["fill"])])
    if "vol_prop" in c:
        p.set_channel_vol_prop(float(c["vol_prop"]))
    if "level" in c:
        p.set_surface_level(float(c["level"]))
    if "nx" in c:
        p.set_n_points_x(int(c["nx"]))
    if "nz" in c:
        p.set_n_points_z(int(c["nz"]))
    return p
