"""EDT parity: Rust kernel and Python reference against the C++ ``distance_transform`` (T1)."""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spire import _native
from spire._reference.edt import edt_3d
from tests.conftest import GOLDEN

pytestmark = pytest.mark.parity
Z = np.load(GOLDEN / "edt.npz")
META = Z["meta"]
need_rust = pytest.mark.skipif(not _native.have_kernels(), reason="spire._kernels not built")


def _args(i):
    nx, ny, nz, px, py, pz, periodic = META[i]
    return Z[f"grid_{i}"], [int(nx), int(ny), int(nz)], [px, py, pz], bool(periodic)


@need_rust
@pytest.mark.parametrize("i", range(len(META)))
def test_rust_matches_cpp(i):
    grid, dims, spacing, periodic = _args(i)
    got = _native.kernels().edt_sq(grid, dims, spacing, periodic)
    assert np.array_equal(got, Z[f"dist2_{i}"], equal_nan=True)


@pytest.mark.parametrize("i", [i for i in range(len(META)) if np.prod(META[i][:3]) <= 400])
def test_reference_matches_cpp(i):
    grid, dims, spacing, periodic = _args(i)
    assert np.array_equal(edt_3d(grid, dims, spacing, periodic), Z[f"dist2_{i}"], equal_nan=True)


@need_rust
@settings(max_examples=60, deadline=None)
@given(
    dims=st.tuples(st.integers(1, 7), st.integers(1, 7), st.integers(1, 7)),
    spacing=st.tuples(*[st.floats(0.003, 4.0, allow_nan=False)] * 3),
    periodic=st.booleans(),
    seed=st.integers(0, 2**31 - 1),
    density=st.floats(0.0, 1.0),
)
def test_rust_matches_reference(dims, spacing, periodic, seed, density):
    rng = np.random.default_rng(seed)
    grid = (rng.random(int(np.prod(dims))) < density).astype(np.int16)
    a = _native.kernels().edt_sq(grid, list(dims), list(spacing), periodic)
    b = edt_3d(grid, list(dims), list(spacing), periodic)
    assert np.array_equal(a, b, equal_nan=True)
