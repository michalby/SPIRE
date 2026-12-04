"""M4: homotopic thinning, networks, max-radius-covering transform and the print_* exports (T1)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from spire import measure as M
from spire._native import have_kernels
from spire._reference.thinning import channel_skeletons as ref_skeletons
from spire._reference.unordered_set import UnorderedSet
from spire.measure import export as E
from tests.conftest import golden_index, load_golden
from tests.parity.helpers import params_from_case

pytestmark = pytest.mark.parity
NETWORK = [c for c in golden_index() if "network" in c["params"].get("measure", "") and "error" not in c]
needs_rust = pytest.mark.skipif(not have_kernels(), reason="Rust kernels not built")


@pytest.fixture(params=NETWORK, ids=[c["name"] for c in NETWORK])
def ncase(request):
    return request.param


def _text(g, key):
    return bytes(g[key]).decode()


def test_network_flow(ncase):
    g = load_golden(ncase["name"])
    net = M.compute_channel_network(M.prepare(params_from_case(ncase)))
    assert np.array_equal(net.projection.channel, g["network_channel"])
    assert np.array_equal(net.dmap, g["network_dist2"])
    assert np.array_equal(net.inner, g["network0"])  # same points in the same (unordered_set) order
    assert np.array_equal(net.outer, g["network1"])
    assert [net.minimal_channel_diameter(i) for i in (0, 1)] == ncase["scalars"]["min_channel_diameter"]


def test_exports(ncase):
    g = load_golden(ncase["name"])
    s = ncase["scalars"]
    st = M.prepare(params_from_case(ncase))
    net = M.compute_channel_network(st)
    res = net.projection
    assert E.format_topological_network(net, 0) == _text(g, "txt_network0")
    assert E.format_topological_network(net, 1) == _text(g, "txt_network1")
    assert E.format_width_distribution(net) == _text(g, "txt_width")
    assert E.format_channel_surface_points(res, 1) == _text(g, "txt_surface1")
    assert E.format_channel_surface_points(res, 2) == _text(g, "txt_surface2")
    assert E.format_grid(res) == _text(g, "txt_grid")
    mrct = M.max_radius_covering(g["mrct_dist2"], st.geometry.shape, (s["dx"], s["dy"], s["dz"]))
    assert np.array_equal(mrct, g["mrct"])
    assert E.format_max_rad_transform(mrct) == _text(g, "txt_mrct")


@pytest.mark.slow
def test_reference_thinning_on_golden():
    c = NETWORK[0]
    g = load_golden(c["name"])
    s = c["scalars"]
    dims = (int(s["n_points_x"]), int(s["n_points_y"]), int(s["n_points_z"]))
    n0, n1 = ref_skeletons(g["network_channel"], g["network_dist2"], dims, [1, len(s["membranes"]) + 1])
    assert np.array_equal(n0, g["network0"]) and np.array_equal(n1, g["network1"])


@needs_rust
@pytest.mark.parametrize("seed", range(12))
def test_thinning_rust_vs_reference(seed):
    from spire._native import kernels

    rng = np.random.default_rng(seed)
    nx, ny, nz = (int(v) for v in rng.integers(3, 8, size=3))
    img = rng.choice(np.array([1, -1, 2, 3, -3], dtype=np.int16), size=nx * ny * nz, p=[0.5, 0.1, 0.15, 0.15, 0.1])
    d = (rng.integers(0, 9, size=img.size) * 0.5).astype(np.float32)
    a = kernels().channel_skeletons(img, d, [nx, ny, nz], [1, 3])
    b = ref_skeletons(img, d, (nx, ny, nz), [1, 3])
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)


def test_small_dims_rejected():
    with pytest.raises(ValueError):
        ref_skeletons(np.ones(18, dtype=np.int16), np.zeros(18, dtype=np.float32), (3, 3, 2), [1])


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ (libstdc++)")
def test_unordered_set_model_against_libstdcxx(tmp_path):
    src = Path(__file__).parents[2] / "tools" / "codegen" / "unordered_set_probe.cpp"
    exe = tmp_path / "probe"
    subprocess.run(["g++", "-O1", "-o", str(exe), str(src)], check=True)
    rng = np.random.default_rng(0)
    for n in (0, 1, 13, 14, 60, 700, 6000):
        seq = [int(v) for v in rng.integers(0, 40000, size=n)]
        out = subprocess.run([str(exe)], input="\n".join(map(str, seq)), capture_output=True, text=True, check=True)
        assert [int(v) for v in out.stdout.split()] == list(UnorderedSet(seq))
    table = subprocess.run([str(exe), "t"], capture_output=True, text=True, check=True).stdout.split("\n")
    counts = [int(line.split()[1]) for line in table if line]
    from spire._reference.unordered_set import BUCKETS

    assert [1, *counts] == BUCKETS[: len(counts) + 1]
