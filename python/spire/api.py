"""Library API with the engine switch (PORTING_PLAN.md §2).

>>> from spire import Params, project
>>> res = project(Params(), engine="continuous")
>>> img = res.image()          # 8-bit greyscale, as SPIRE's get_image
"""
from __future__ import annotations

from dataclasses import replace

from . import Engine
from .config import GlobalSettings
from .engines.base import ProjectionResult
from .params import Params


def project(p: Params, engine: Engine | str = Engine.EXACT, gs: GlobalSettings | None = None,
            backend: str = "auto", options=None, progress=None, cache=None) -> ProjectionResult:
    """``update_geometry`` + ``compute_projection`` with the chosen engine.

    ``options`` is :class:`spire.engines.continuous.Options` for the continuous engine. ``cache`` (exact
    engine) is a :class:`spire.engines.exact.pipeline.ShellCache` that skips the shell and distance transform
    when only the membranes or fills changed since the last call.
    """
    engine = Engine(engine)
    if engine is Engine.EXACT:
        from .engines.exact import compute_projection

        return compute_projection(p, gs, backend, cache=cache)
    from .engines.continuous import compute_projection as continuous

    kw = {} if progress is None else {"progress": progress}
    return continuous(p, gs, options, **kw)


def measure_slice(p: Params, what: str, engine: Engine | str = Engine.EXACT, gs: GlobalSettings | None = None,
                  unit_cell: bool = True, backend: str = "auto", options=None, area: str = "auto"):
    """One measurement as the GUI's Measurements tab runs it (``volume``, ``area``, ``percolation``,
    ``network``). The exact engine reproduces SPIRE; the continuous engine measures on the true distance
    field (sub-voxel volumes, mesh areas, distances to the analytic surface). ``area`` (exact engine):
    ``"cgal"``, ``"voxel"`` or ``"auto"`` (CGAL when the kernels were built with it, as SPIRE)."""
    from . import measure as M

    engine = Engine(engine)
    if engine is Engine.EXACT:
        return M.update_measurements(p, what, gs, unit_cell, backend, area=area)
    from .engines.continuous import Options
    from .engines.continuous import compute_projection as continuous
    from .engines.continuous import measure as CM
    from .params import derive

    q = M.setup_measurement(p, what, gs, unit_cell)
    opt = replace(options) if options is not None else Options()
    if what == "percolation" and opt.reach is None:
        opt.reach = 0.75 * max(derive(q).cell.a)  # pore radii need distances well beyond the membranes
    res = continuous(q, gs, opt)
    assert res.channel is not None
    merged_p, channel = M.merge_adjacent_channels(q, res.channel)
    res = replace(res, params=merged_p, channel=channel)
    out = M.Measurements(params=merged_p)
    if what == "volume":
        out.volumes = CM.volumes(res)
    elif what == "area":
        out.surface_area = CM.surface_areas(res)
    elif what == "percolation":
        out.percolation_thresholds, out.max_pore_radius = CM.percolation(res)
    else:
        raise ValueError(f"{what!r} is not available with the continuous engine")
    return out
