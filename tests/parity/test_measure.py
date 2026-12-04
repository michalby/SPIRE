"""M3: measurements against the C++ golden cases (volumes, voxel areas, percolation, pore radius)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from spire import measure as M
from spire._native import have_kernels
from spire._reference.mrct import max_radius_covering as mrct_ref
from tests.conftest import golden_index
from tests.parity.helpers import params_from_case

pytestmark = pytest.mark.parity
MEASURED = [c for c in golden_index() if "measure" in c["params"] and "error" not in c]


@pytest.fixture(params=MEASURED, ids=[c["name"] for c in MEASURED])
def mcase(request):
    return request.param


def test_volumes_and_areas(mcase):
    st = M.prepare(params_from_case(mcase))
    assert M.compute_volume(st) == mcase["scalars"]["volumes"]
    assert M.compute_surface_area(st) == mcase["scalars"]["surface_area"]


@pytest.mark.parametrize("periodic", [False, True], ids=["aperiodic", "periodic"])
def test_percolation(mcase, periodic):
    tag = "_periodic" if periodic else ""
    st = M.prepare(params_from_case(mcase))
    undefined: list[int] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        thr, rad = M.compute_percolation_threshold(st, periodic, undefined=undefined)
    want = mcase["scalars"]["perc_threshold" + tag]
    assert rad == mcase["scalars"]["max_pore_radius" + tag]
    for i, (a, b) in enumerate(zip(thr, want, strict=True)):
        if i in undefined and i == 0:
            continue  # SPIRE returns stack garbage there
        assert a == b, f"channel {2 * i + 1}"


def test_binary_search_equals_linear_scan(mcase):
    st = M.prepare(params_from_case(mcase))
    dmap = M.pipeline.edt(st.grid, st.geometry, True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for ch in (1, 3):
            a = M.percolation_threshold(st.channel, dmap, st.geometry.shape, ch)
            b = M.percolation_threshold(st.channel, dmap, st.geometry.shape, ch, linear=True)
            assert a == b


def test_merge_resets_fills():
    from spire.params import Params

    p = Params()
    p.set_membranes([0, 0.1, 0.3, 0.05])
    p.set_channel_fill([0, 1, 1, 1, 0])
    q, ch = M.merge_adjacent_channels(p, np.array([1, -2, 3, -4, 5], dtype=np.int16))
    assert q.membranes == [0, 0.1]
    assert q.channel_filled == [0, 1, 0]
    assert ch.tolist() == [1, 2, 2, 2, 3]


def test_surface_points_neighbourhoods():
    shape = (5, 6, 7)
    ch = np.ones(shape, dtype=np.int16)
    ch[2, 3, 3] = 3
    flat = ch.reshape(-1)
    n6 = M.surface_points(flat, shape, 1, 6)
    n18 = M.surface_points(flat, shape, 1, 18)
    n26 = M.surface_points(flat, shape, 1, 26)
    assert (len(n6), len(n18), len(n26)) == (6, 18, 26)


@pytest.mark.skipif(not have_kernels(), reason="Rust kernels not built")
def test_max_radius_covering_rust_vs_reference():
    from spire._native import kernels

    rng = np.random.default_rng(1)
    for _ in range(5):
        nx, ny, nz = rng.integers(3, 9, size=3)
        d = (rng.integers(0, 6, size=nx * ny * nz) * 0.25).astype(np.float32)
        pix = list(rng.uniform(0.3, 1.0, size=3))
        a = kernels().max_radius_covering(d, [int(nx), int(ny), int(nz)], pix)
        b = mrct_ref(d, (int(nx), int(ny), int(nz)), pix)
        np.testing.assert_array_equal(a, b)
