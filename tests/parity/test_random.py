"""``spire.rng`` and ``spire.imaging`` against the C++ (libstdc++) probes: tools/golden/make_random_golden.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from spire import imaging as I
from spire import rng as R

GOLDEN = Path(__file__).parent / "golden" / "random.npz"
_spec = importlib.util.spec_from_file_location(
    "make_random_golden", Path(__file__).parents[2] / "tools" / "golden" / "make_random_golden.py")
assert _spec and _spec.loader
MRG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MRG)


@pytest.fixture(scope="module")
def gold():
    with np.load(GOLDEN) as z:
        return dict(z)


@pytest.mark.parametrize("seed", MRG.RNG_SEEDS)
def test_rng(gold, seed):
    g = R.MT19937(seed & 0xFFFFFFFF)
    assert [g() for _ in range(5)] == gold[f"rng_{seed}_raw"].tolist()
    assert [R.generate_canonical(g) for _ in range(3)] == gold[f"rng_{seed}_can"].tolist()
    assert [R.uniform_real(g, -2, 3) for _ in range(3)] == gold[f"rng_{seed}_uni"].tolist()
    n = R.NormalDistribution(1, 2)
    assert [n(g) for _ in range(5)] == gold[f"rng_{seed}_nor"].tolist()
    ints = [R.uniform_int(g, 0, w) for w in (0, 1, 7, 76, 1000, 65535) for _ in range(3)]
    assert ints == gold[f"rng_{seed}_int"].tolist()


@pytest.mark.parametrize("seed,w,h", MRG.IMG_CASES)
def test_imaging(gold, seed, w, h):
    src = MRG.probe_image(w, h)
    got = {
        "blur1": I.gaussian_blur(src, 1), "blur2": I.gaussian_blur(src, 2),
        "noise": I.gaussian_noise(src, 40, seed), "add_grains": I.add_grains(src, 3, 2, 20, 5, 200, seed),
        "create_grains": I.create_grains(w, h, 3, 2, 20, 5, 200, seed), "invert": I.invert(src),
    }
    got["add_images"] = I.add_images(src, got["create_grains"], 0.7, 0.4)
    for name, arr in got.items():
        np.testing.assert_array_equal(arr, gold[f"img_{seed}_{name}"], err_msg=name)


def test_unseeded_runs_differ():
    src = MRG.probe_image(32, 32)
    assert not np.array_equal(I.gaussian_noise(src, 40), I.gaussian_noise(src, 40))


def test_post_process_order_and_png(tmp_path):
    src = MRG.probe_image(40, 30)
    a = I.post_process(src, grains=[3, 2, 20, 5, 200, 1, 0.3], blur=1, noise=20, seed=9)
    b = I.post_process(src, grains=[3, 2, 20, 5, 200, 1, 0.3], blur=1, noise=20, seed=9)
    np.testing.assert_array_equal(a, b)
    g = I.gaussian_blur(I.create_grains(40, 30, 3, 2, 20, 5, 200, 9), 1)
    want = I.gaussian_noise(I.gaussian_blur(I.add_images(src, g, 0.7, 0.3), 1), 20, 10)
    np.testing.assert_array_equal(a, want)
    I.write_png(a, tmp_path / "x.png")
    np.testing.assert_array_equal(I.read_png(tmp_path / "x.png"), a)
    with pytest.raises(ValueError):
        I.post_process(src, grains=[1, 2])
