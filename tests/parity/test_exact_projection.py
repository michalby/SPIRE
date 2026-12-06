"""M2 parity: the exact engine against the C++ golden data (T1: exact array equality)."""
from __future__ import annotations

import numpy as np
import pytest

from spire import _native
from spire.engines.exact import compute_projection, voxel_points
from tests.conftest import golden_index, load_golden
from tests.parity.helpers import params_from_case

pytestmark = pytest.mark.parity
CASES = [c for c in golden_index() if "error" not in c]
IDS = [c["name"] for c in CASES]
SMALL = [c for c in CASES if c["scalars"]["n_points_x"] * c["scalars"]["n_points_y"] * c["scalars"]["n_points_z"]
         <= 4000 and c["params"].get("type", 2) in (0, 1, 2, 4)]


def _check(case, backend):
    g = load_golden(case["name"])
    res = compute_projection(params_from_case(case), backend=backend, with_dist2=True)
    assert np.array_equal(res.channel, g["channel"]), "channel"
    assert np.array_equal(res.dist2, g["dist2"]), "dist2"
    assert np.array_equal(res.grid, g["grid"]), "grid"
    assert np.array_equal(res.projection.ravel(), g["projection"]), "projection"
    assert np.array_equal(res.image(False, "LIN").ravel(), g["img_lin"])


@pytest.mark.skipif(not _native.have_kernels(), reason="spire._kernels not built")
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_exact_engine_rust(case):
    _check(case, "rust")


@pytest.mark.parametrize("case", SMALL, ids=[c["name"] for c in SMALL])
def test_exact_engine_reference(case):
    _check(case, "reference")


@pytest.mark.parametrize("case", [c for c in CASES if "points" in load_golden(c["name"])], ids=lambda c: c["name"])
def test_voxel_points(case):
    g = load_golden(case["name"])
    assert np.array_equal(voxel_points(params_from_case(case)).ravel(), g["points"])
