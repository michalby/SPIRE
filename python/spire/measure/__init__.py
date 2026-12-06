"""Measurements of the exact engine (PORTING_PLAN.md §4.2, milestone M3).

Every function follows the C++ ``surface_projection`` method of the same name, including its quirks:

* ``merge_adjacent_channels`` (surface_projection.cpp:1315-1355) renumbers the channels and then calls
  ``set_membranes``, which resets the fill flags to the default pattern ``[0, 1, 0, 1, ...]``.
* ``compute_volume`` and the voxel-face ``compute_surface_area`` add their increments one by one in
  voxel order, so the sums are reproduced with sequential ``cumsum`` instead of pairwise sums.
* ``compute_percolation_threshold`` (surface_projection.cpp:937-971, percolation_analysis.cpp) dilates
  the membranes through every distinct distance of the distance map until no channel cluster spans the
  box. Percolation can only get lost as the threshold grows, so a binary search over the same sorted
  distances gives the same threshold as the C++ linear scan.

The measurement flow of the GUI (``sp_qt::update_measurements``, qt_sp.cpp:527-578, and
``GUI::measure_*``, qt_gui.cpp:1725-1815) is :func:`update_measurements`.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..config import GlobalSettings
from ..engines.base import ProjectionResult
from ..engines.exact import pipeline
from ..params import Geometry, Params

FLT_MIN = float(np.finfo(np.float32).tiny)

__all__ = [
    "MeasureState",
    "prepare",
    "merge_adjacent_channels",
    "compute_volume",
    "compute_surface_area",
    "compute_surface_area_cgal",
    "cgal_jitter",
    "have_cgal",
    "surface_points",
    "neighbours",
    "max_dist_in_channel",
    "percolation_threshold",
    "compute_percolation_threshold",
    "max_radius_covering",
    "channel_skeletons",
    "Network",
    "compute_channel_network",
    "setup_measurement",
    "update_measurements",
    "Measurements",
]


@dataclass
class MeasureState:
    """``surface_projection`` after ``compute_projection`` + ``merge_adjacent_channels``."""

    params: Params  # membranes and fills after the merge
    geometry: Geometry
    grid: np.ndarray  # int16 flat, the coloured grid of compute_projection
    channel: np.ndarray  # int16 flat, merged (all positive)
    projection: ProjectionResult | None = None


# --------------------------------------------------------------------------- merge


def merge_adjacent_channels(p: Params, channel: np.ndarray) -> tuple[Params, np.ndarray]:
    """Returns the new parameters and the renumbered (positive) channel array."""
    fills = p.channel_filled
    identify: dict[int, int] = {}
    fills_new = [fills[0]]
    mem_new: list[float] = []
    counter = 0
    for ii in range(len(fills)):
        if ii > 0 and fills[ii - 1] != fills[ii]:
            fills_new.append(fills[ii])
            counter += 1
            if ii % 2 == 1:
                mem_new += [p.membranes[ii - 1], p.membranes[ii]]
        identify.setdefault(ii + 1, counter + 1)  # unordered_map::emplace keeps the first value
    ch = np.abs(channel.astype(np.int32))
    lut = np.zeros(max(int(ch.max(initial=0)), len(fills)) + 1, dtype=np.int16)
    for k, v in identify.items():
        lut[k] = v  # unknown ids map to 0, as operator[] default-inserts 0
    q = p.copy()
    q.set_channel_fill(fills_new)  # checked against the old membrane count, then reset below
    q.set_membranes(mem_new)
    return q, lut[ch]


def prepare(p: Params, gs: GlobalSettings | None = None, backend: str = "auto") -> MeasureState:
    """``update_geometry`` -> ``compute_projection`` -> ``merge_adjacent_channels``."""
    res = pipeline.compute_projection(p, gs, backend)
    assert res.grid is not None and res.channel is not None
    q, channel = merge_adjacent_channels(p, res.channel)
    return MeasureState(q, res.geometry, res.grid, channel, res)


# --------------------------------------------------------------------------- volume / area


def _sequential_sum(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.cumsum(values, dtype=np.float64)[-1])


def compute_volume(st: MeasureState) -> list[float]:
    g = st.geometry
    vox = g.dx * g.dy * g.dz
    n = len(st.params.membranes) + 1
    ind = np.abs(st.channel.astype(np.int32))
    counts = np.bincount(ind, minlength=n + 1)
    if counts.size > n + 1 or counts[0]:
        raise IndexError("compute_volume: channel id out of range")
    return [_sequential_sum(np.full(int(c), vox)) for c in counts[1:n + 1]]


def neighbours(a: np.ndarray, shape: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Periodic 6-neighbours of every voxel, named as in iterable_voxel.hpp (+x=r, +y=f, +z=u)."""
    v = a.reshape(shape)  # (ny, nx, nz)
    return {
        "u": np.roll(v, -1, axis=2), "d": np.roll(v, 1, axis=2),
        "r": np.roll(v, -1, axis=1), "l": np.roll(v, 1, axis=1),
        "f": np.roll(v, -1, axis=0), "b": np.roll(v, 1, axis=0),
    }


def compute_surface_area(st: MeasureState, method: str = "voxel") -> list[float]:
    """Membrane areas. ``method``: ``"voxel"`` (the voxel-face count of the build without CGAL,
    surface_projection.cpp:1473-1517), ``"cgal"`` (:func:`compute_surface_area_cgal`, SPIRE's default build)
    or ``"auto"`` (CGAL when the kernels were built with it, as SPIRE decides at compile time)."""
    if method == "auto":
        method = "cgal" if have_cgal() else "voxel"
    if method == "cgal":
        return compute_surface_area_cgal(st)
    if method != "voxel":
        raise ValueError(f"unknown area method {method!r} (voxel, cgal, auto)")
    g = st.geometry
    n_mem = int(0.5 * len(st.params.membranes))
    ch = np.abs(st.channel.astype(np.int32))
    nb = neighbours(ch, g.shape)
    order = [("u", g.dx * g.dy), ("f", g.dx * g.dz), ("r", g.dy * g.dz),
             ("d", g.dx * g.dy), ("b", g.dx * g.dz), ("l", g.dy * g.dz)]
    inc = np.stack([np.where(ch > nb[k].reshape(-1), w, 0.0) for k, w in order], axis=1)
    out = [0.0] * n_mem
    is_mem = ch % 2 == 0
    ind = (ch - 2) // 2
    for i in range(n_mem):
        out[i] = _sequential_sum(inc[is_mem & (ind == i)].reshape(-1))
    if np.any(is_mem & ((ind < 0) | (ind >= n_mem)) & (inc.sum(axis=1) > 0)):
        raise IndexError("compute_surface_area: membrane id out of range")
    return out


def have_cgal() -> bool:
    """Whether ``spire._kernels`` was built with the ``cgal`` feature."""
    from .._native import _kernels

    return _kernels is not None and hasattr(_kernels, "afsr_area")


def cgal_jitter(xyz: np.ndarray, spacing: tuple[float, float, float], rand_mag: float = 1e-4) -> np.ndarray:
    """The points plus SPIRE's jitter: a default-seeded ``std::mt19937`` shared by three
    ``std::normal_distribution<double>(0, rand_mag·d)`` (x, y, z), drawn x, y, z per point.

    Vectorised: NumPy's legacy ``RandomState(5489)`` gives the same 32-bit stream. Each distribution keeps the
    second value of its polar-method pair, so point ``2m`` takes accepted pairs ``3m + axis`` (``y·mult``) and
    point ``2m + 1`` the saved ``x·mult`` of the same pairs.
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = len(xyz)
    if n == 0:
        return xyz.copy()
    need = 3 * ((n + 1) // 2)
    rs = np.random.RandomState(5489)
    r = 4294967296.0
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    r2s: list[np.ndarray] = []
    have = 0
    while have < need:
        m = int((need - have) / 0.78) + 16
        raw = rs.randint(0, 2**32, size=4 * m, dtype=np.uint32).astype(np.float64).reshape(m, 4)
        can = (raw[:, 0::2] + raw[:, 1::2] * r) / (r * r)  # generate_canonical<double, 53>
        can = np.where(can >= 1.0, np.nextafter(1.0, 0.0), can)
        u = 2.0 * can - 1.0
        rr = u[:, 0] * u[:, 0] + u[:, 1] * u[:, 1]
        ok = ~((rr > 1.0) | (rr == 0.0))
        xs.append(u[ok, 0])
        ys.append(u[ok, 1])
        r2s.append(rr[ok])
        have += int(ok.sum())
    x = np.concatenate(xs)[:need]
    y = np.concatenate(ys)[:need]
    # libm log, as the C++ (NumPy's SIMD log may differ in the last bit)
    mult = np.array([math.sqrt(-2 * math.log(v) / v) for v in np.concatenate(r2s)[:need].tolist()])
    first, second = (y * mult).reshape(-1, 3), (x * mult).reshape(-1, 3)
    val = np.empty((2 * len(first), 3))
    val[0::2], val[1::2] = first, second
    sd = np.array([rand_mag * d for d in spacing])
    return xyz + (val[:n] * sd + 0.0)


def compute_surface_area_cgal(st: MeasureState) -> list[float]:
    """``compute_surface_area`` of SPIRE's USE_CGAL build: per membrane, its 6-connected surface voxels,
    jittered (:func:`cgal_jitter`), reconstructed by CGAL's advancing front with the ``Perimeter(0.5 ·
    uc_scale_ab)`` priority; the area is the sum of the triangle areas. Needs the ``cgal`` kernel build."""
    from .._native import _kernels

    if _kernels is None or not have_cgal():
        raise RuntimeError("spire._kernels was built without CGAL (maturin develop --features cgal)")
    from ..engines.exact.pipeline import voxel_points

    g = st.geometry
    pts = voxel_points(st.params, g)
    out = []
    for ii in range(int(0.5 * len(st.params.membranes))):
        idx = surface_points(st.channel, g.shape, 2 * ii + 1, 6)
        xyz = cgal_jitter(pts[idx].astype(np.float64), (g.dx, g.dy, g.dz))
        area, _ = _kernels.afsr_area(np.ascontiguousarray(xyz).reshape(-1), 0.5 * st.params.uc_scale_ab)
        out.append(float(area))
    return out


_OFFS6 = [(0, 0, 1), (0, 0, -1), (0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0)]
_OFFS18 = _OFFS6 + [(1, -1, 0), (1, 1, 0), (-1, -1, 0), (-1, 1, 0), (0, -1, 1), (0, -1, -1), (0, 1, 1),
                    (0, 1, -1), (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1)]
_OFFS26 = _OFFS18 + [(a, b, c) for c in (1, -1) for a in (1, -1) for b in (-1, 1)]


def surface_points(channel: np.ndarray, shape: tuple[int, int, int], ch_id: int, n: int = 6) -> np.ndarray:
    """Flat indices of voxels of channel ``|ch_id|`` with a neighbour of a higher channel id."""
    offs = {6: _OFFS6, 18: _OFFS18, 26: _OFFS26}.get(n)
    if offs is None:
        raise ValueError(f"no adjancy model found for n={n}")
    ch = np.abs(channel.astype(np.int32)).reshape(shape)
    c = abs(ch_id)
    found = np.zeros(shape, dtype=bool)
    for dy, dx, dz in offs:  # (y, x, z) offsets
        found |= np.roll(ch, (-dy, -dx, -dz), axis=(0, 1, 2)) > c
    return np.flatnonzero((ch == c) & found)


# --------------------------------------------------------------------------- distances


def max_dist_in_channel(dmap: np.ndarray, channel: np.ndarray, ch_id: int) -> float:
    """``compute_max_dist_in_channel<float>``: starts at FLT_MIN, float sqrt of the squared distances."""
    sel = np.abs(channel.astype(np.int32)) == abs(ch_id)
    if not sel.any():
        return FLT_MIN
    m = np.sqrt(dmap[sel].astype(np.float64)).astype(np.float32).max()
    return float(max(np.float32(FLT_MIN), m))


def _spanning_clusters(occupied: np.ndarray) -> int:
    """Number of non-periodic 6-connected clusters touching both faces along x, y and z."""
    from scipy import ndimage

    lab, n = ndimage.label(occupied)
    if n == 0:
        return 0
    spans = None
    for axis in range(3):
        lo = np.unique(np.take(lab, 0, axis=axis))
        hi = np.unique(np.take(lab, -1, axis=axis))
        s = set(lo[lo > 0].tolist()) & set(hi[hi > 0].tolist())
        spans = s if spans is None else spans & s
    return len(spans or ())


def percolation_threshold(
    channel: np.ndarray, dmap: np.ndarray, shape: tuple[int, int, int], ch_id: int, linear: bool = False
) -> float | None:
    """``percolation_analysis<short,float>::get_percolation_threshold`` (2 x the radius, as float).

    Returns ``None`` where the C++ returns an uninitialised value (no cluster percolates before any
    dilation). ``linear=True`` runs the literal C++ scan instead of the binary search (for tests).
    """
    occ = (np.abs(channel.astype(np.int32)) == abs(ch_id)).reshape(shape)
    dd = np.sqrt(dmap.astype(np.float64)).reshape(shape)  # double sqrt in dilate_surface
    pos = dmap[dmap > 0]
    distances = np.unique(np.sqrt(pos.astype(np.float64)).astype(np.float32))  # std::set<float>

    def perc(t: np.float32) -> int:
        return _spanning_clusters(occ & ~(dd <= float(t)))

    n0 = _spanning_clusters(occ)
    if n0 != 1:
        warnings.warn("get_percolation_threshold: something went wrong, found more than 1 percolating cluster",
                      RuntimeWarning, stacklevel=2)
    if n0 == 0 or distances.size == 0:
        return None
    if linear:
        for t in distances:
            if perc(t) == 0:
                break
        thr = t
    else:
        lo, hi = 0, distances.size - 1  # first index that does not percolate, else the last one
        while lo < hi:
            mid = (lo + hi) // 2
            if perc(distances[mid]) == 0:
                hi = mid
            else:
                lo = mid + 1
        thr = distances[lo]
    return float(np.float32(2) * thr)


def compute_percolation_threshold(
    st: MeasureState,
    periodic: bool,
    backend: str = "auto",
    warn_uninitialised: bool = True,
    undefined: list[int] | None = None,
) -> tuple[list[float], list[float]]:
    """Returns ``(percolation_thresholds, max_pore_radius)`` per channel ``2i+1``.

    Channels where SPIRE's result is undefined (no cluster percolates at all) are appended to
    ``undefined`` when a list is given.
    """
    g = st.geometry
    dmap = pipeline.edt(st.grid, g, periodic, backend)
    ch_nr = len(st.params.membranes) // 2 + 1
    thr = [0.0] * ch_nr
    rad = [0.0] * ch_nr
    stale = 0.0
    for ii in range(ch_nr):
        if st.params.channel_filled[2 * ii] == 1:
            continue
        t = percolation_threshold(st.channel, dmap, g.shape, 2 * ii + 1)
        if t is None:
            # SPIRE reads an uninitialised local here (undefined behaviour). In the reference build the
            # slot still holds the previous channel's threshold, so the port repeats that (0 for the first).
            if warn_uninitialised:
                warnings.warn(f"channel {2 * ii + 1} does not percolate at all; SPIRE's value is undefined "
                              f"here, reporting the previous channel's threshold ({stale})",
                              RuntimeWarning, stacklevel=2)
            t = stale
            if undefined is not None:
                undefined.append(ii)
        stale = t
        thr[ii] = t
        rad[ii] = max_dist_in_channel(dmap, st.channel, 2 * ii + 1)
    return thr, rad


def max_radius_covering(dmap: np.ndarray, shape: tuple[int, int, int], spacing: tuple[float, float, float]
                        ) -> np.ndarray:
    """``distance_transform::compute_max_radius_covering`` (distance_transform.cpp:594-677).

    ``shape`` is (ny, nx, nz), ``spacing`` is (dx, dy, dz). Each voxel gets the largest radius
    ``sqrt(d)`` of a pore-space ball (periodic) that covers it, balls taken in descending order.
    """
    from .._native import kernels

    k = kernels()
    flat = np.ascontiguousarray(dmap, dtype=np.float32).reshape(-1)
    ny, nx, nz = shape
    if k is not None and hasattr(k, "max_radius_covering"):
        return np.asarray(k.max_radius_covering(flat, [nx, ny, nz], list(spacing)))
    from .._reference.mrct import max_radius_covering as ref

    return ref(flat, (nx, ny, nz), spacing)


# --------------------------------------------------------------------------- networks (M4)


def channel_skeletons(image: np.ndarray, dmap: np.ndarray, shape: tuple[int, int, int], ch_ids: list[int],
                      backend: str = "auto") -> list[np.ndarray]:
    """``homotopic_thinning<short>::find_channel_skeleton`` for each id, in turn on one image copy.

    Bit-identical to SPIRE including the order of the returned points (the C++ ``unordered_set`` order).
    """
    from .._native import kernels

    ny, nx, nz = shape
    img = np.ascontiguousarray(image, dtype=np.int16).reshape(-1)
    d = np.ascontiguousarray(dmap, dtype=np.float32).reshape(-1)
    k = kernels() if backend != "reference" else None
    if k is not None and hasattr(k, "channel_skeletons"):
        return [np.asarray(a, dtype=np.int64) for a in k.channel_skeletons(img, d, [nx, ny, nz], list(ch_ids))]
    if backend == "rust":
        raise RuntimeError("Rust kernels not available")
    from .._reference.thinning import channel_skeletons as ref

    return [a.astype(np.int64) for a in ref(img, d, (nx, ny, nz), list(ch_ids))]


@dataclass
class Network:
    """``topological_network`` and the distance map of ``compute_channel_network``."""

    inner: np.ndarray  # flat voxel ids, C++ iteration order
    outer: np.ndarray
    dmap: np.ndarray  # float32 squared distances (periodic EDT of the grid)
    projection: ProjectionResult

    def minimal_channel_diameter(self, channel_id: int) -> float:
        """``get_minimal_channel_diameter`` (despite its name, the smallest *radius* on the skeleton)."""
        if channel_id >= 2:
            return -1.0
        pts = (self.inner, self.outer)[channel_id]
        if pts.size == 0:
            return float(np.finfo(np.float64).max)
        return float(np.sqrt(self.dmap[pts].astype(np.float64)).min())

    def width_distribution(self) -> np.ndarray:
        """Values written by ``print_channel_width_distribution``: d² at the inner, then the outer skeleton."""
        return np.concatenate([self.dmap[self.inner], self.dmap[self.outer]])


def compute_channel_network(st: MeasureState, gs: GlobalSettings | None = None, backend: str = "auto") -> Network:
    """``compute_channel_network`` (surface_projection.cpp:859-880), run after the merge.

    It recomputes the projection with the merged membranes (and their reset fills), takes the periodic
    distance map of that grid and thins channel 1 and channel ``len(membranes) + 1``.
    """
    res = pipeline.compute_projection(st.params, gs, backend, geometry=st.geometry)
    assert res.grid is not None and res.channel is not None
    g = st.geometry
    dmap = pipeline.edt(res.grid, g, True, backend)
    inner, outer = channel_skeletons(res.channel, dmap, g.shape, [1, len(st.params.membranes) + 1], backend)
    return Network(inner, outer, dmap, res)


# --------------------------------------------------------------------------- GUI flow


def setup_measurement(p: Params, what: str, gs: GlobalSettings | None = None, unit_cell: bool = True) -> Params:
    """The parameter changes of ``GUI::measure_*`` before ``update_measurements``.

    ``what`` is ``volume``, ``area``, ``percolation`` or ``network``; ``unit_cell`` is the
    "measurement object" combo box (index 0 = primitive unit cell).
    """
    gs = gs or GlobalSettings()
    q = p.copy()
    if what == "network":  # hard-coded 76, ignores the combo box (qt_gui.cpp:1782-1791)
        q.set_n_points_x(76)
        q.set_n_points_z_to_unitcell()
        return q
    res = {"volume": gs.res_measure_vol, "area": gs.res_measure_area, "percolation": gs.res_measure_perc}[what]
    if unit_cell:
        q.set_slice_to_primitive_uc()
    if res >= 0:
        q.set_n_points_x(res)
        q.set_n_points_z_to_unitcell()  # n_points_y follows in update_geometry
    return q


@dataclass
class Measurements:
    volumes: list[float] = field(default_factory=list)
    surface_area: list[float] = field(default_factory=list)
    percolation_thresholds: list[float] = field(default_factory=list)
    max_pore_radius: list[float] = field(default_factory=list)
    network: Network | None = None
    params: Params | None = None


def update_measurements(
    p: Params,
    what: str,
    gs: GlobalSettings | None = None,
    unit_cell: bool = True,
    backend: str = "auto",
    out: Measurements | None = None,
    area: str = "auto",
) -> Measurements:
    """One GUI measurement: ``setup_measurement`` then ``sp_qt::update_measurements``.

    ``what``: ``volume``, ``area``, ``percolation`` (periodic when ``unit_cell``, as the GUI does) or
    ``network`` (76 voxels wide, whatever ``unit_cell`` says, as ``GUI::measure_network``).
    """
    out = out or Measurements()
    q = setup_measurement(p, what, gs, unit_cell)
    st = prepare(q, gs, backend)
    out.params = st.params
    if what == "volume":
        out.volumes = compute_volume(st)
    elif what == "area":
        out.surface_area = compute_surface_area(st, area)
    elif what == "network":
        out.network = compute_channel_network(st, gs, backend)
    elif what == "percolation":
        out.percolation_thresholds, out.max_pore_radius = compute_percolation_threshold(st, periodic=unit_cell,
                                                                                         backend=backend)
    else:
        raise ValueError(f"unknown measurement {what!r}")
    return out
