"""CGAL surface areas (SPIRE's USE_CGAL build) against tools/golden/make_cgal_golden.py.

T2. CGAL breaks ties by heap address: the facet order and orientation vary (the port sums in a canonical
order, so that alone costs ~1e-15), and for nearly regular point sets the advancing front can even choose a
different triangulation. The C++ is stable from run to run only because a fresh process has the same heap
layout; in Python it varies per process. Σ⁺ rods (case_101) take one of three triangulations (relative
change 0, 4e-8 or 4e-3); every other case is unambiguous. The jitter is checked bit for bit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spire import measure as M
from spire.rng import MT19937, NormalDistribution
from tests.parity.helpers import params_from_case

pytestmark = pytest.mark.parity
AMBIGUOUS = {"case_101": 1e-2}  # relative tolerance where CGAL's tie-breaking picks between triangulations
CASES = json.loads((Path(__file__).parent / "golden" / "cgal_areas.json").read_text())


@pytest.mark.parametrize("n", [1, 2, 3, 7, 500])
def test_jitter_matches_libstdcxx(n):
    xyz = np.random.default_rng(n).uniform(-1, 1, (n, 3)).astype(np.float32).astype(np.float64)
    sp = (0.03, 0.05, 0.07)
    g = MT19937()
    dists = [NormalDistribution(0, 1e-4 * s) for s in sp]
    ref = xyz.copy()
    for j in range(n):
        for a in range(3):
            ref[j, a] += dists[a](g)
    np.testing.assert_array_equal(M.cgal_jitter(xyz, sp), ref)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_cgal_area(case):
    if not M.have_cgal():
        pytest.skip("spire._kernels built without the cgal feature")
    st = M.prepare(params_from_case(case))
    got = M.compute_surface_area(st, "cgal")
    rtol = AMBIGUOUS.get(case["name"], 1e-12)
    np.testing.assert_allclose(got, case["surface_area"], rtol=rtol, atol=1e-15)
    np.testing.assert_allclose(M.compute_surface_area(st, "auto"), case["surface_area"], rtol=rtol, atol=1e-15)


def test_area_methods():
    st = M.prepare(params_from_case(CASES[0]))
    with pytest.raises(ValueError):
        M.compute_surface_area(st, "nonsense")
    assert M.compute_surface_area(st) == M.compute_surface_area(st, "voxel")
