"""The fused Rust pass (channels, membranes, colours, z-sum) equals the step-by-step NumPy path."""
import numpy as np
import pytest

from spire import Params, _native
from spire.config import GlobalSettings
from spire.engines.exact import pipeline as P
from spire.params import derive

pytestmark = pytest.mark.skipif(not _native.have_kernels(), reason="spire._kernels not built")

CASES = [
    (0, [0.0, 0.02], [0, 1, 0]),
    (1, [0.0, 0.1], [1, 1, 0]),
    (2, [0.0, 0.05, 0.1, 0.03, -0.12, 0.04], [0, 1, 1, 0, 1, 1, 0]),
    (4, [0.0, 0.0], [1, 0, 0]),
    (0, [0.0, 0.08, 0.2, 0.05], [1, 0]),  # fewer flags than channels
]


@pytest.mark.parametrize("typ,membranes,filled", CASES)
def test_compose_matches_numpy(typ, membranes, filled):
    p = Params(type=typ, n_points_x=40, n_points_z=30, membranes=membranes, channel_filled=filled)
    g = derive(p)
    grid, sign = P._classify(p, g, GlobalSettings().level_min_width, "rust")
    dmap = P.edt(grid, g)
    channel = P.assign_channels(sign, dmap, membranes)
    want = P.apply_channel_colors(P.mark_membranes(grid, channel, dmap, membranes), channel, filled)
    got_grid, got_channel, got_proj = P.compose(grid, sign, dmap, p, g, "rust")
    assert np.array_equal(got_channel, channel)
    assert np.array_equal(got_grid, want)
    assert np.array_equal(got_proj, P.project_grid(want, g))


def test_shell_cache_reuses_and_matches():
    cache = P.ShellCache()
    p = Params(type=0, n_points_x=40, n_points_z=30)
    P.compute_projection(p, cache=cache)
    first = cache.value
    q = p.copy()
    q.membranes, q.channel_filled = [0.0, 0.1], [1, 1, 0]
    cached = P.compute_projection(q, cache=cache)
    assert cache.value is first  # shell and distances reused
    fresh = P.compute_projection(q)
    assert np.array_equal(cached.projection, fresh.projection)
    assert np.array_equal(cached.grid, fresh.grid)
    q.l = 2
    P.compute_projection(q, cache=cache)
    assert cache.value is not first
