"""M5: the continuous engine (field gradients, signed distance, projection modes, measurements, meshes)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("scipy")

from spire.engines.continuous import Options, Surface, compute_projection, signed_distance, surface_of  # noqa: E402
from spire.engines.continuous import measure as CM  # noqa: E402
from spire.engines.exact import compute_projection as exact_projection  # noqa: E402
from spire.engines.exact.pipeline import slice_axes_frame  # noqa: E402
from spire.params import Params, derive  # noqa: E402

TOOLS_PNG = Path(__file__).parents[2].parent / "tools-png" / "_spire.py"


def _params(t: int, n: int = 24, hkl=(0, 0, 1), mem=(0, 0.08)) -> Params:
    p = Params()
    p.set_type(t)
    for i, v in sorted(enumerate(hkl), key=lambda x: x[1] == 0):
        getattr(p, "set_" + "hkl"[i])(v)
    p.set_membranes(list(mem))
    if t == 3:
        p.set_slice_height(1.732)
        p.set_slice_thickness(1.7327)
    p.set_n_points_x(n)
    p.set_n_points_z(n)
    return p


@pytest.mark.parametrize("t", range(7))
def test_gradient_matches_finite_differences(t):
    inv = (6.28, 3.63, 3.62) if t == 3 else (6.283, 6.283, 6.283)
    S = Surface(t, inv, 0.1)
    X = np.random.default_rng(t).uniform(-1, 1, (40, 3))
    h = 1e-6
    num = np.stack([(S(X + h * e) - S(X - h * e)) / (2 * h) for e in np.eye(3)], -1)
    assert np.abs(num - S.grad(X)).max() < 1e-7 * max(1.0, np.abs(num).max())


@pytest.mark.parametrize("t", [3, 5, 6])
def test_native_series_matches_numpy(t):
    from spire._native import have_kernels
    from spire.core import level_sets as ls
    from spire.engines.continuous.field import gradient

    if not have_kernels():
        pytest.skip("spire._kernels not built")
    inv = (6.28, 3.63, 3.62) if t == 3 else (6.283, 6.283, 6.283)
    S = Surface(t, inv, 0.1)
    X = np.random.default_rng(t).uniform(-2, 2, (5, 7, 3))
    f, g = S.value_grad(X)
    ref_f = ls.value(t, X[..., 0], X[..., 1], X[..., 2], inv) - 0.1
    ref_g = gradient(t, X[..., 0], X[..., 1], X[..., 2], inv)
    assert f.shape == ref_f.shape and g.shape == ref_g.shape
    np.testing.assert_allclose(f, ref_f, rtol=0, atol=1e-12)
    np.testing.assert_allclose(g, ref_g, rtol=0, atol=1e-10 * np.abs(ref_g).max())
    np.testing.assert_array_equal(S(X), f)
    np.testing.assert_array_equal(S.grad(X), g)


@pytest.mark.parametrize("t", [0, 3, 5])
def test_signed_distance_against_dense_surface(t):
    """|s| equals the distance to a dense, Newton-projected sampling of the surface."""
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    p = _params(t, 16)
    g = derive(p)
    surf = surface_of(p, g)
    frame = np.array(slice_axes_frame(g))
    u, v, w = (np.linspace(-0.2, 0.2, 6),) * 3
    s = signed_distance(surf, frame, (u, v, w), 0.25)
    # dense reference: fine marching cubes in a wider box, projected onto f = c
    ax = np.linspace(-0.5, 0.5, 201)
    U, V, W = np.meshgrid(ax, ax, ax, indexing="ij")
    X = U[..., None] * frame[0] + V[..., None] * frame[1] + W[..., None] * frame[2]
    verts = marching_cubes(surf(X), 0.0, spacing=(ax[1] - ax[0],) * 3)[0] + ax[0]
    P = verts @ frame
    for _ in range(4):
        gr = surf.grad(P)
        P = P - (surf(P) / (gr * gr).sum(1))[:, None] * gr
    nodes = np.stack(np.meshgrid(u, v, w, indexing="ij"), -1).reshape(-1, 3) @ frame
    d, _ = cKDTree(P).query(nodes)
    ok = d < 0.2  # within reach
    diff = np.abs(s.reshape(-1))[ok] - d[ok]
    # the reference only samples the surface (it overestimates by its spacing, ~1e-3); where Newton
    # cannot converge (near-degenerate rod surfaces at level 0) the port falls back to the seed distance
    assert diff.min() > -1.5e-3
    assert diff.max() < (3e-3 if t >= 5 else 1e-3)


@pytest.mark.skipif(not TOOLS_PNG.exists(), reason="tools-png checkout not next to this repository")
@pytest.mark.parametrize("t,name", [(0, "gyroid"), (1, "diamond"), (2, "primitive")])
def test_matches_tools_png(t, name):
    spec = importlib.util.spec_from_file_location("_tools_png_spire", TOOLS_PNG)
    tp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tp
    spec.loader.exec_module(tp)
    hkl = (1, 2, 3)
    p = _params(t, hkl=hkl)
    p.set_slice_position(0.13)
    g = derive(p)
    frame = np.array(slice_axes_frame(g))
    assert np.abs(frame - tp.spire_frame(*hkl)).max() < 1e-12
    sp = tp.SliceParams(surface=name, a=1.0, level=p.surface_level, width=g.L[0], height=g.L[1],
                        thickness=g.L[2], position=0.13, hkl=hkl, membranes=[(0, 0.08)], filled=[0, 1, 0])
    n = (16, 16, 8)
    hs = [g.L[i] / n[i] for i in range(3)]
    cent = [tp._axis_nodes(g.L[i], n[i], hs[i], 0) for i in range(3)]
    s1, _ = tp._signed_distance(sp, frame, cent, hs, 0.3)
    s2 = signed_distance(surface_of(p, g), frame, (cent[0], cent[1], cent[2] + 0.13), 0.3)
    # identical almost everywhere; at a few nodes tools-png keeps an unconverged foot point (too small a
    # distance, e.g. 0.1367 where the true distance is 0.1445), which the port rejects
    assert np.abs(s1 - s2).max() < 0.02
    assert np.median(np.abs(s1 - s2)) < 1e-5


@pytest.mark.parametrize("t", range(7))
def test_close_to_exact_engine(t):
    p = _params(t, 48)
    a, b = exact_projection(p), compute_projection(p)
    assert b.projection.shape == a.projection.shape
    assert (a.channel == b.channel).mean() > 0.9
    assert (a.grid == b.grid).mean() > 0.9


def test_projection_modes_and_grids():
    p = _params(0, 48)
    base = compute_projection(p).projection.mean()
    for opt in (Options(mode="supersample"), Options(mode="ray"), Options(grid="centered")):
        m = compute_projection(p, options=opt).projection.mean()
        assert abs(m - base) < 0.1 * base


def test_measurements():
    p = _params(0, 24)
    res = compute_projection(p)
    vols = CM.volumes(res)
    assert sum(vols) == pytest.approx(CM.total_volume(res), rel=1e-12)
    assert vols[0] == pytest.approx(vols[2], rel=0.05)  # gyroid at level 0: equal channels
    area = CM.surface_areas(res)
    assert 2.0 < area[0] < 3.5  # gyroid unit cell: about 3.09 per a², minus what the box cuts off
    thr, rad = CM.percolation(res)
    assert all(t > 0 for t in thr) and all(r > 0 for r in rad)


@pytest.mark.parametrize("t", range(7))
def test_closed_meshes(t, tmp_path):
    pytest.importorskip("trimesh")
    from spire.engines.continuous import mesh as Mh

    p = _params(t)
    r = Mh.build_mesh(p, 0.05)
    m, info = Mh.finish_mesh(r, smooth=3)
    assert info["closed"]
    out = Mh.export_mesh(m, tmp_path / "m.stl")
    import trimesh

    assert trimesh.load(out).is_watertight


def test_surface_sheet():
    pytest.importorskip("trimesh")
    from spire.engines.continuous import mesh as Mh

    p = _params(0)
    m, info = Mh.finish_surface(Mh.build_surface(p, 0.04), p)
    assert info["sheet"] and info["boundary"] > 0


def test_api_engine_switch():
    import spire

    p = _params(2, 32)
    for engine in ("exact", "continuous"):
        assert spire.project(p, engine).image().shape == (32, 32)
    a = spire.measure_slice(p, "percolation", "exact")
    b = spire.measure_slice(p, "percolation", "continuous")
    assert b.max_pore_radius[0] == pytest.approx(a.max_pore_radius[0], rel=0.15)
    assert b.percolation_thresholds[0] == pytest.approx(a.percolation_thresholds[0], rel=0.15)
    with pytest.raises(ValueError):
        spire.measure_slice(p, "network", "continuous")
