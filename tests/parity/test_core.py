"""M1 parity: shared core against the C++ golden data (T1: exact equality)."""
from __future__ import annotations

import numpy as np
import pytest

from spire.core import lattice
from spire.core.image import get_image
from spire.core.paramfile import format_parameters, parse_parameters
from spire.params import derive
from tests.conftest import GOLDEN, golden_index, load_golden
from tests.parity.helpers import params_from_case

pytestmark = pytest.mark.parity
CASES = [c for c in golden_index() if "error" not in c]
IDS = [c["name"] for c in CASES]


def test_kernel_long_matches_iml():
    z = np.load(GOLDEN / "kernels.npz")
    bad = []
    for hkl, x, y in zip(z["hkl"], z["x"], z["y"], strict=True):
        got = lattice.kernel_long(*map(int, hkl))
        if got != (tuple(map(int, x)), tuple(map(int, y))):
            bad.append(tuple(map(int, hkl)))
    assert not bad, bad[:10]
    assert len(z["hkl"]) > 20000


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_geometry(case):
    s = case["scalars"]
    p = params_from_case(case)
    g = derive(p)
    assert g.theta == s["theta"]
    assert g.phi == s["phi"]
    assert g.alpha == s["alpha"]
    assert g.inplane.len_b1 == s["len_b1"] and g.inplane.len_b2 == s["len_b2"]
    assert list(g.inplane.b1) == s["b1"] and list(g.inplane.b2) == s["b2"]
    assert list(g.uc_dim_in_orientation) == s["uc_dim_in_orientation"]
    assert list(g.a) == s["a"] and list(g.inv_a) == s["inv_a"]
    assert [c for row in g.cell.A_rec for c in row] == s["A_rec"]
    assert list(g.L) == s["L"]
    assert p.surface_level == s["surface_level"]
    assert (g.n_points_x, g.n_points_y, g.n_points_z) == (s["n_points_x"], s["n_points_y"], s["n_points_z"])
    assert (g.dx, g.dy, g.dz) == (s["dx"], s["dy"], s["dz"])
    assert p.membranes == s["membranes"]
    assert p.channel_filled == [int(v) for v in s["channel_filled"]]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_write_parameters_bytes(case):
    g = load_golden(case["name"])
    assert format_parameters(params_from_case(case)) == bytes(g["params_txt"]).decode()


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_read_parameters_roundtrip(case):
    g = load_golden(case["name"])
    p = params_from_case(case)
    q = parse_parameters(bytes(g["params_txt"]).decode())
    # the file keeps 6 significant digits, so compare through the file format
    assert format_parameters(q) == format_parameters(p)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_get_image(case):
    g = load_golden(case["name"])
    for key, inv, scaling in (("img_lin", False, "LIN"), ("img_lin_inv", True, "LIN"),
                              ("img_log", False, "LOG"), ("img_log_inv", True, "LOG")):
        got = get_image(g["projection"], inv, scaling)
        assert np.array_equal(got, g[key]), key
