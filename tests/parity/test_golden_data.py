"""Sanity checks of the committed golden data (the C++ dumps themselves, no port code)."""
import numpy as np
import pytest

from tests.conftest import golden_index, load_golden

CASES = [c for c in golden_index() if "error" not in c]


@pytest.mark.parity
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_golden_shapes(case):
    s = case["scalars"]
    nx, ny, nz = int(s["n_points_x"]), int(s["n_points_y"]), int(s["n_points_z"])
    g = load_golden(case["name"])
    assert g["grid"].size == g["channel"].size == g["dist2"].size == nx * ny * nz
    assert g["projection"].size == g["img_lin"].size == nx * ny
    if "points" in g:
        assert g["points"].size == 3 * nx * ny * nz
    # the projection is the per-column count of membrane voxels
    counts = (g["grid"].reshape(ny, nx, nz) == 1).sum(axis=2).astype(np.float32).ravel()
    assert np.array_equal(counts, g["projection"])
