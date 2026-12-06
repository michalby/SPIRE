"""``spire`` command-line entry point (PORTING_PLAN.md §8).

Subcommands: ``project``, ``batch``, ``measure``, ``export``, ``mesh``, ``tables``, ``postprocess``.
Parameters come from a SPIRE parameter file (``--params``, as the GUI saves it) and/or ``--set name=value``
(the 13 batch parameter names, plus ``membranes`` and ``filled_channels`` as comma-separated lists).
The C++ batch tool's own command line is ``spire-batch-compat``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .. import Engine, __version__
from ..params import PARAMETER_NAMES, InvalidParameter, Params

MEASURES = ("volume", "area", "percolation", "network")
EXPORTS = ("grid", "surface-points", "network", "width-dist", "mrct")


# ------------------------------------------------------------------ shared options
def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip() != ""]


def _add_params(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("structure")
    g.add_argument("--params", type=Path, help="SPIRE parameter file (as saved by the GUI)")
    g.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help=f"set a parameter: {', '.join(PARAMETER_NAMES)}, membranes, filled_channels")
    g.add_argument("--resolution", type=_floats, metavar="NX,NZ", help="voxels along the width and the view")
    g.add_argument("--config", type=Path, help="global_settings.conf (default: built-in settings)")


def _add_engine(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--engine", choices=[e.value for e in Engine], default="exact",
                    help="exact: SPIRE's voxel method; continuous: distance-field method (default: exact)")
    g = ap.add_argument_group("continuous engine")
    g.add_argument("--projection", dest="cmode", choices=["count", "supersample", "ray"], default="count",
                   help="count: solid nodes per column (like SPIRE); supersample: anti-aliased; ray: path "
                        "length through the solid (default: count)")
    g.add_argument("--samples", type=int, default=4, help="sub-steps per voxel for supersample / ray (default: 4)")
    g.add_argument("--grid", choices=["spire", "centered"], default="spire",
                   help="spire: the exact engine's nodes; centered: cell centres (default: spire)")


def _options(args):
    """The continuous-engine options from the command line, or ``None`` for the defaults / exact engine."""
    if args.engine != Engine.CONTINUOUS.value:
        if (args.cmode, args.samples, args.grid) != ("count", 4, "spire"):
            raise ValueError("--projection, --samples and --grid need --engine continuous")
        return None
    from ..engines.continuous import Options

    if args.samples < 1:
        raise ValueError("--samples must be at least 1")
    return Options(grid=args.grid, mode=args.cmode, samples=args.samples)


def _apply_set(p: Params, items: list[str]) -> None:
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set {item!r}: expected NAME=VALUE")
        name, val = (s.strip() for s in item.split("=", 1))
        if name == "membranes":
            p.set_membranes(_floats(val))
        elif name in ("filled_channels", "channel_fill"):
            p.set_channel_fill([int(v) for v in _floats(val)])
        elif name in PARAMETER_NAMES:
            p.set_parameter(name, float(val))
        else:
            raise ValueError(f"unknown parameter {name!r}")


def _params(args) -> Params:
    from ..core.paramfile import read_parameters

    p = read_parameters(args.params) if args.params else Params()
    _apply_set(p, args.set)
    if args.resolution:
        if len(args.resolution) != 2:
            raise ValueError("--resolution: give NX,NZ")
        p.set_n_points_x(int(args.resolution[0]))
        p.set_n_points_z(int(args.resolution[1]))
    p.validate_uc_scaling()
    return p


def _gs(args):
    from ..config import GlobalSettings

    return GlobalSettings.load(args.config) if getattr(args, "config", None) else GlobalSettings()


def _grains(s: str | None) -> list[float] | None:
    if s is None:
        return None
    g = _floats(s)
    if len(g) != 7:
        raise ValueError("--grains: give size_mu,size_sigma,number_mu,number_sigma,intensity,blur,mix")
    return g


def _add_post(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("post-processing (grains, then blur, then noise)")
    g.add_argument("--grains", metavar="7 VALUES",
                   help="size_mu,size_sigma,number_mu,number_sigma,intensity,blur,mix")
    g.add_argument("--blur", type=float, default=-1, help="Gaussian blur, sigma in pixels")
    g.add_argument("--noise", type=float, default=-1, help="Gaussian noise magnitude")
    g.add_argument("--seed", type=int, help="random seed (default: the clock, as SPIRE)")


# ------------------------------------------------------------------ subcommands
def cmd_project(args) -> int:
    from .. import imaging as I
    from ..api import project
    from ..core.image import write_pgm

    p = _params(args)
    res = project(p, args.engine, _gs(args), options=_options(args))
    img = res.image(args.invert, args.scaling)
    img = I.post_process(img, _grains(args.grains), args.blur, args.noise, args.seed)
    out = Path(args.output)
    if out.suffix.lower() == ".pgm":
        write_pgm(img, out)
    elif out.suffix.lower() == ".npy":
        import numpy as np

        np.save(out, res.projection)
    else:
        I.write_png(img, out)
    if args.save_params:
        from ..core.paramfile import write_parameters

        write_parameters(res.params, args.save_params)
    print(f"{out} ({img.shape[1]}x{img.shape[0]})")
    return 0


def cmd_batch(args) -> int:
    from .. import batch as B

    p = _params(args)
    bc = B.BatchCreation(p, args.seed)
    for item in args.sweep:
        if "=" not in item:
            raise ValueError(f"--sweep {item!r}: expected NAME=VALUES")
        name, vals = item.split("=", 1)
        if name not in PARAMETER_NAMES:
            raise ValueError(f"unknown parameter {name!r}")
        bc.add_parameter(name, vals)
    skip: list[tuple[str, int]] = []
    for item in args.skip or []:
        name, _, n = item.partition("=")
        if not n or int(n) <= 0:
            raise ValueError(f"--skip {item!r}: expected NAME=STRIDE (> 0)")
        skip.append((name, int(n)))
    prefix = args.prefix
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    post_seed = None if args.seed is None else args.seed + 1
    with B.ToolCallback(prefix, args.summary_format, args.noise, args.blur, _grains(args.grains) or (),
                        engine=args.engine, gs=_gs(args), seed=post_seed, invert=not args.no_invert,
                        scaling=args.scaling, options=_options(args)) as cb:
        if args.mode == "ordered":
            plans = B.plan_ordered(bc)
            print(f"{len(plans)} projections ({bc.total_combinations()} combinations)")
        else:
            if args.n is None:
                raise ValueError("--mode random needs -N")
            drawn = B.plan_random(bc, args.n, args.quadratic, skip)
            plans = [q for q, _ in drawn]
            with open(prefix + "_faulty.txt", "w") as f:
                for i, (_, ok) in enumerate(drawn):
                    if not ok:
                        f.write(f"{i}  caught invalid_parameter_exception\n")
            print(f"creating {len(plans)} random projections")

        def progress(i: int, n: int) -> None:
            if not args.quiet:
                print(f"\r{i}/{n}", end="" if i < n else "\n", file=sys.stderr, flush=True)

        B.run_tool_jobs(cb, plans, args.jobs, progress)
    return 0


def cmd_measure(args) -> int:
    from ..api import measure_slice

    p = _params(args)
    for what in args.what:
        m = measure_slice(p, what, args.engine, _gs(args), unit_cell=not args.slice, options=_options(args),
                          area=args.area)
        if what == "volume":
            total = sum(m.volumes)
            print("volumes " + " ".join(f"{v:.6g}" for v in m.volumes))
            if total > 0:
                print("proportions " + " ".join(f"{v / total:.6g}" for v in m.volumes))
        elif what == "area":
            print("areas " + " ".join(f"{v:.6g}" for v in m.surface_area))
        elif what == "percolation":
            print("percolation_thresholds " + " ".join(f"{v:.6g}" for v in m.percolation_thresholds))
            print("max_pore_radius " + " ".join(f"{v:.6g}" for v in m.max_pore_radius))
        else:
            net = m.network
            assert net is not None
            print(f"minimal_channel_radius {net.minimal_channel_diameter(0):.6g} "
                  f"{net.minimal_channel_diameter(1):.6g}")
            print(f"skeleton_points {net.inner.size} {net.outer.size}")
    return 0


def cmd_export(args) -> int:
    from .. import measure as M
    from ..api import project
    from ..measure import export as E

    p = _params(args)
    gs = _gs(args)
    prefix = args.prefix
    files: list[Path] = []
    if args.what in ("grid", "surface-points"):
        res = project(p, Engine.EXACT, gs)
        files = [E.save_grid(res, prefix)] if args.what == "grid" else E.save_surface_points(res, prefix)
    elif args.what in ("network", "width-dist"):
        net = M.update_measurements(p, "network", gs).network
        assert net is not None
        if args.what == "network":
            files = E.save_network(net, prefix)
        else:
            fn = Path(f"{prefix}_width_distribution.dat")
            fn.write_text(E.format_width_distribution(net))
            files = [fn]
    else:  # mrct, as the GUI's sp_qt::do_something: periodic EDT of the slice's grid, then the transform
        from ..engines.exact import pipeline

        res = project(p, Engine.EXACT, gs)
        assert res.grid is not None
        g = res.geometry
        dmap = pipeline.edt(res.grid, g, True)
        mrct = M.max_radius_covering(dmap, g.shape, (g.dx, g.dy, g.dz))
        fn = Path(f"{prefix}_max_rad_transform.dat")
        fn.write_text(E.format_max_rad_transform(mrct))
        files = [fn]
    for f in files:
        print(f)
    return 0


def cmd_mesh(args) -> int:
    from ..engines.continuous import mesh as MS

    p = _params(args)
    def log(msg: str) -> None:
        print(msg, file=sys.stderr)

    if args.surface:
        r = MS.build_surface(p, args.voxel, args.offset)
        m, info = MS.finish_surface(r, p, keep=args.keep, min_piece=args.min_piece, smooth=args.smooth, log=log)
        state = "open sheet" if info["sheet"] else "NOT a clean sheet"
    else:
        r = MS.build_mesh(p, args.voxel)
        m, info = MS.finish_mesh(r, keep=args.keep, min_piece=args.min_piece, smooth=args.smooth, log=log)
        state = "closed" if info["closed"] else "NOT closed"
    out = MS.export_mesh(m, args.output)
    print(f"{out} ({len(m.vertices)} vertices, {len(m.faces)} faces, {info['bodies']} bodies, {state})")
    return 0


def cmd_tables(args) -> int:
    from .. import tablegen as T
    from ..core.lattice import SURFACE_CHOICES

    types = args.type if args.type else [3]
    if args.all:
        types = list(range(len(SURFACE_CHOICES)))
    levels = T.level_range(args.begin, args.end, args.step)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for t in types:
        def progress(i: int, n: int, name: str = SURFACE_CHOICES[t]) -> None:
            if not args.quiet:
                print(f"\r{name}: {i}/{n}", end="" if i < n else "\n", file=sys.stderr, flush=True)

        table = T.channel_proportions(t, args.res, levels, _gs(args), progress=progress)
        print(T.write_table(table, out))
    return 0


def cmd_postprocess(args) -> int:
    from .. import imaging as I

    if args.output and len(args.files) != 1:
        raise ValueError("-o works with one input file")
    for k, fn in enumerate(args.files):
        img = I.read_png(fn)
        seed = None if args.seed is None else args.seed + 2 * k
        out = I.post_process(img, _grains(args.grains), args.blur, args.noise, seed)
        if args.invert:
            out = I.invert(out)
        dest = args.output or fn
        I.write_png(out, dest)
        print(dest)
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="spire", description="SPIRE projections of triply periodic minimal surfaces")
    ap.add_argument("--version", action="version", version=f"spire {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")

    s = sub.add_parser("project", help="compute one projection image")
    _add_params(s)
    _add_engine(s)
    s.add_argument("-o", "--output", default="projection.png", help=".png, .pgm or .npy (raw float projection)")
    s.add_argument("--invert", action="store_true")
    s.add_argument("--scaling", choices=["LIN", "LOG"], default="LIN")
    s.add_argument("--save-params", type=Path, help="also write the parameter file")
    _add_post(s)
    s.set_defaults(func=cmd_project)

    s = sub.add_parser("batch", help="many projections over swept or random parameters")
    _add_params(s)
    _add_engine(s)
    s.add_argument("--sweep", action="append", default=[], metavar="NAME=VALUES",
                   help="ordered: a list 1,2,3 or a range start:stop:step; random: 0,lo,hi (uniform) or "
                        "1,mu,sigma (normal). The last one changes fastest.")
    s.add_argument("--mode", choices=["ordered", "random"], default="ordered")
    s.add_argument("-N", "--n", type=int, help="number of random projections")
    s.add_argument("--quadratic", action="store_true", help="random: height = width")
    s.add_argument("--skip", action="append", metavar="NAME=STRIDE",
                   help="random: draw NAME only every STRIDE projections")
    s.add_argument("--prefix", default="projection", help="output prefix (default: projection)")
    s.add_argument("--summary-format", choices=["csv", "human"], default="csv")
    s.add_argument("--no-invert", action="store_true", help="the batch tool inverts the images; this does not")
    s.add_argument("--scaling", choices=["LIN", "LOG"], default="LIN")
    s.add_argument("-j", "--jobs", type=int, default=1, help="processes in parallel")
    s.add_argument("-q", "--quiet", action="store_true")
    _add_post(s)
    s.set_defaults(func=cmd_batch)

    s = sub.add_parser("measure", help="channel volumes, surface areas, percolation, network")
    _add_params(s)
    _add_engine(s)
    s.add_argument("what", nargs="+", choices=MEASURES)
    s.add_argument("--slice", action="store_true", help="measure the slice, not the primitive unit cell")
    s.add_argument("--area", choices=["auto", "cgal", "voxel"], default="auto",
                   help="exact engine: CGAL reconstruction (SPIRE's default build) or the voxel-face count; "
                        "auto: CGAL if the kernels were built with it (default)")
    s.set_defaults(func=cmd_measure)

    s = sub.add_parser("export", help="write the grid, surface points, network or distributions (exact engine)")
    _add_params(s)
    s.add_argument("what", choices=EXPORTS)
    s.add_argument("--prefix", default="spire", help="output prefix (default: spire)")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("mesh", help="triangle mesh of the solid (or of the surface) for 3D printing / viewing")
    _add_params(s)
    s.add_argument("-o", "--output", default="spire.stl", help=".stl, .obj, .ply, .glb or .off")
    s.add_argument("--voxel", type=float, help="sampling step (default: automatic)")
    s.add_argument("--surface", action="store_true", help="the open surface f = c instead of the solid")
    s.add_argument("--offset", type=float, default=0.0, help="--surface: signed offset from f = c")
    s.add_argument("--keep", type=float, default=1.0, help="fraction of faces to keep when decimating")
    s.add_argument("--smooth", type=int, default=0, help="Taubin smoothing iterations")
    s.add_argument("--min-piece", type=float, default=0.0, help="drop pieces below this share of the volume/area")
    s.set_defaults(func=cmd_mesh)

    s = sub.add_parser("tables", help="regenerate the channel-volume tables (get_channel_proportions)")
    s.add_argument("--type", type=int, action="append", help="surface type (default: 3, as the C++)")
    s.add_argument("--all", action="store_true", help="all surface types")
    s.add_argument("--res", type=int, default=200)
    s.add_argument("--begin", type=float, default=-3.5)
    s.add_argument("--end", type=float, default=3.52)
    s.add_argument("--step", type=float, default=0.1)
    s.add_argument("-o", "--output", default=".", help="output folder")
    s.add_argument("--config", type=Path)
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_tables)

    s = sub.add_parser("postprocess", help="grains, blur and noise on existing PNGs (overwrites unless -o)")
    s.add_argument("files", nargs="+")
    s.add_argument("-o", "--output")
    s.add_argument("--invert", action="store_true", help="invert after post-processing")
    _add_post(s)
    s.set_defaults(func=cmd_postprocess)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 0
    try:
        return int(args.func(args))
    except (ValueError, InvalidParameter, OSError) as e:
        print(f"spire {args.command}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
