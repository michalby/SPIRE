"""The slice-orientation sketch of the Parameters tab: ``draw_slice_visualization``
(src/slice_orientation_visualisation.cpp) with ``drawme`` and ``svglib``, as a byte-identical string builder.
"""
from __future__ import annotations

from collections.abc import Sequence

from ..config import GlobalSettings
from ..core import linalg as la
from ..core.cformat import ostream_double as g
from ..params import Params, derive

# ------------------------------------------------------------------ svglib


def svg_line(x1: float, y1: float, x2: float, y2: float, color: str = "black", stroke: float = 1,
             fill: str = "black") -> str:
    return (f'<line x1="{g(x1)}" y1="{g(y1)}" x2="{g(x2)}" y2="{g(y2)}" stroke="{color}" stroke-width="{g(stroke)}"'
            f' fill="{fill}" stroke-linecap="round" />')


def svg_polygon(points: Sequence[tuple[float, float]], color: str = "black", stroke: float = 1, fill: str = "black",
                alpha: float = 1) -> str:
    pts = "".join(f"{g(x)},{g(y)} " for x, y in points)
    return (f'<polygon points="{pts}" stroke="{color}" stroke-width="{g(stroke)}" fill="{fill}"'
            f' fill-opacity="{g(alpha)}" stroke-linejoin="round" />')


def svg_canvas(width: int, height: int, objects: Sequence[str]) -> str:
    head = f'<svg version="1.1"\n     baseProfile="full"\n     width="{width}" height="{height}">\n\n'
    return head + "".join(o + "\n" for o in objects) + "</svg>"


# ------------------------------------------------------------------ drawme


def orthogonal_base(n: Sequence[float]) -> tuple[list[float], list[float]]:
    """``VEC_MAT_MATH::get_orthogonal_base``."""
    u = la.unit(n)
    non_zero = next((i for i in range(3) if abs(u[i]) > 1e-8), 2)
    a = [0.0, 0.0, 0.0]
    if non_zero == 0:
        a[0], a[1] = -u[1] / u[0], 1.0
    elif non_zero == 1:
        a[0], a[1] = 1.0, -u[0] / u[1]
    else:
        a[0], a[2] = 1.0, -u[0] / u[2]
    a = la.unit(a)
    b = la.unit(la.cross(u, a))
    return a, b


def project_svg(normal: Sequence[float], res: tuple[int, int], size: tuple[int, int], mid: Sequence[float],
                polys: Sequence[tuple[list, str, str, float, float]], lines: Sequence[tuple[list, list, str, float]]
                ) -> str:
    """``canvas::project_sketch`` + ``draw_projection_svg``: polygons first, then lines."""
    b0, b1 = orthogonal_base(normal)
    m = (b0, b1, (0.0, 0.0, 0.0))
    mp = la.mat_vec(m, mid)
    sx, sy = res[0] / size[0], res[1] / size[1]
    hx, hy = res[0] / 2.0, res[1] / 2.0
    out = []
    for pts, stroke, fill, width, alpha in polys:
        flat = [la.mat_vec(m, p) for p in pts]
        out.append(svg_polygon([((sx * (-mp[0] + q[0])) + hx, (sy * (-mp[1] + q[1])) + hy) for q in flat],
                               stroke, width, fill, alpha))
    for start, end, color, width in lines:
        s, e = la.mat_vec(m, start), la.mat_vec(m, end)
        out.append(svg_line((sx * (-mp[0] + s[0])) + hx, sy * (-mp[1] + s[1]) + hy, sx * (-mp[0] + e[0]) + hx,
                            sy * (-mp[1] + e[1]) + hy, color, width))
    return svg_canvas(res[0], res[1], out)


# ------------------------------------------------------------------ the sketch


def draw_slice_visualization(base: Sequence[float], L: Sequence[float], gs: GlobalSettings | None = None) -> str:
    """``base``: the three base vectors (b1, b2, normal) as 9 numbers; ``L``: the unit-cell edge lengths."""
    gs = gs or GlobalSettings()
    x = la.unit(base[0:3])
    y = list(base[3:6])
    z = la.unit(base[6:9])
    y_rect = la.cross(z, x)
    max_l = max(L[0], max(L[1], L[2]))
    lx, ly, lz = L[0] / max_l, L[1] / max_l, L[2] / max_l
    min_l = min(lx, min(ly, lz))
    phi_proj, theta_proj = 5.061455, 3.49066
    a = 50.0

    def add(v: list[float], w: list[float]) -> list[float]:
        return [v[0] + w[0], v[1] + w[1], v[2] + w[2]]

    r1 = add(la.s_prod(min_l * a, x), la.s_prod(min_l * a, y_rect))
    r2 = add(la.s_prod(-min_l * a, x), la.s_prod(min_l * a, y_rect))
    r3 = add(la.s_prod(-min_l * a, x), la.s_prod(-min_l * a, y_rect))
    r4 = add(la.s_prod(min_l * a, x), la.s_prod(-min_l * a, y_rect))
    c1, c2, c3, c4 = [-lx * a, -ly * a, -lz * a], [-lx * a, ly * a, -lz * a], [lx * a, ly * a, -lz * a], \
        [lx * a, -ly * a, -lz * a]
    c5, c6, c7, c8 = [-lx * a, -ly * a, lz * a], [-lx * a, ly * a, lz * a], [lx * a, ly * a, lz * a], \
        [lx * a, -ly * a, lz * a]
    cube = ("black", "grey", 2.0, 0.3)
    polys = [([c1, c4, c8, c5], *cube), ([c1, c2, c6, c5], *cube), ([c4, c3, c7, c8], *cube),
             ([c1, c2, c3, c4], *cube), ([r1, r2, r3, r4], "blue", "blue", 2.0, 0.3),
             ([c2, c3, c7, c6], *cube), ([c5, c6, c7, c8], *cube)]
    n_proj = la.mat_vec(la.rot_z(phi_proj), la.mat_vec(la.rot_y(theta_proj), [1.0, 0.0, 0.0]))
    o = [0.0, 0.0, 0.0]
    lines = [(o, la.s_prod(a, z), gs.g_color_n, 3.0), (o, la.s_prod(0.5 * a, x), gs.g_color_b1, 1.0),
             (o, la.s_prod(0.5 * a, la.unit(y)), gs.g_color_b2, 1.0)]
    return project_svg(n_proj, (75, 75), (150, 150), o, polys, lines)


def uc_base(p: Params) -> list[float]:
    """``surface_projection::get_uc_base``: b1 and b2 in Cartesian axes, then the normal A_rec·(h, k, l)."""
    geo = derive(p, check_n_points_y=False)
    cell = geo.cell
    a = la.mat_vec(cell.A_dir, geo.inplane.b1)
    b = la.mat_vec(cell.A_dir, geo.inplane.b2)
    c = la.mat_vec(cell.A_rec, (p.h, p.k, p.l))
    return [*a, *b, *c]


def slice_visualization(p: Params, gs: GlobalSettings | None = None) -> str:
    """The sketch for the current parameters, as ``GUI::update_view`` draws it."""
    from ..core.lattice import UNITCELL_DIM

    return draw_slice_visualization(uc_base(p), UNITCELL_DIM[p.type], gs)


__all__ = ["draw_slice_visualization", "slice_visualization", "uc_base"]
