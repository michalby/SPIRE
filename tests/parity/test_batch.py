"""The batch tool against the unchanged C++ ``batch_tool`` (tools/golden/make_batch_golden.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spire.batch import BatchCreation, GuiCallback
from spire.cli import batch_compat
from spire.params import Params

GOLDEN = json.loads((Path(__file__).parent / "golden" / "batch" / "batch.json").read_text())


def _digest(f: Path) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.array(Image.open(f))).tobytes()).hexdigest()


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_batch_tool(name, tmp_path, monkeypatch, capsys):
    case = GOLDEN[name]
    monkeypatch.chdir(tmp_path)
    argv = case["args"].split() + ([] if case["seed"] is None else ["--seed", str(case["seed"])])
    assert batch_compat.main(argv) == 0
    assert capsys.readouterr().out == case["stdout"]
    pre = case["prefix"]
    assert (tmp_path / f"{pre}_summary.txt").read_text() == case["summary"]
    if "faulty" in case:
        assert (tmp_path / f"{pre}_faulty.txt").read_text() == case["faulty"]
    got = {f.name: _digest(f) for f in sorted(tmp_path.glob("*.png"))}
    assert got == case["images"]


def _collect(bc):
    seen = []

    def cb(b, vals):
        seen.append((tuple(vals), (b.params.h, b.params.k, b.params.l)))
        return True

    return seen, cb


def test_ranges_and_lists():
    bc = BatchCreation(Params(), seed=1)
    bc.add_parameter("slice_width", "1:2:0.25")
    bc.add_parameter("surface_level", "0.3:-0.3:-0.3")
    bc.add_parameter("uc_scale_ab", "1,2,,3")
    bc.add_parameter("miller_h", [1, 2])
    assert bc.values[0] == [1.0, 1.25, 1.5, 1.75, 2.0]
    assert bc.values[1] == pytest.approx([0.3, 0.0, -0.3])
    assert bc.values[2] == [1.0, 2.0, 3.0]
    assert bc.total_combinations() == 5 * 3 * 3 * 2
    acc, x = [], 0.0
    while x <= 1.0:  # accumulated in double, like the C++ loop
        acc.append(x)
        x += 0.1
    bc.reset_parameters()
    bc.add_parameter("slice_width", "0:1:0.1")
    assert bc.values[0] == acc and len(acc) == 11  # 10 × 0.1 < 1
    for bad in ("0:1:0", "1:0:0.5", "0:1:-1", "0:1"):  # as the C++ rejects them (and "0:1" is undefined)
        with pytest.raises(ValueError):
            bc.add_parameter("slice_width", bad)


def test_odometer_and_hkl_dedup():
    bc = BatchCreation(Params(), seed=1)
    bc.add_parameter("slice_width", "1,2")
    bc.add_parameter("miller_h", "0,1,2")
    bc.add_parameter("miller_k", "0,2")
    bc.add_parameter("miller_l", "1")
    seen, cb = _collect(bc)
    assert bc.do_loop(cb) == len(seen)
    hkl = [s[1] for s in seen]
    # (0,0,1); (0,2,1); (1,0,1); (1,2,1); (2,0,1); (2,2,1) all distinct directions, then repeated for width 2
    assert hkl == [(0, 0, 1), (0, 2, 1), (1, 0, 1), (1, 2, 1), (2, 0, 1), (2, 2, 1)] * 2
    assert bc.external_counter == 12
    bc.reset_parameters()
    bc.add_parameter("miller_h", "0,1,2")
    bc.add_parameter("miller_k", "0")
    bc.add_parameter("miller_l", "0,2")
    seen, cb = _collect(bc)
    bc.do_loop(cb)
    # (0,0,0) is rejected by the setter; (0,0,2) = (0,0,1); (2,0,0) = (1,0,0)
    assert [s[1] for s in seen] == [(0, 0, 2), (1, 0, 0), (1, 0, 2), (2, 0, 2)]


def test_callback_stop_and_no_miller():
    bc = BatchCreation(Params(), seed=1)
    bc.add_parameter("slice_width", "1,2,3")
    calls = []
    assert bc.do_loop(lambda b, v: calls.append(v) or len(calls) < 2) == 1
    assert calls == [[1.0], [2.0]]


def test_random_reproducible_and_errors(capsys):
    def draw(seed):
        bc = BatchCreation(Params(), seed=seed)
        bc.add_parameter("slice_width", "0,1,2")
        bc.add_parameter("surface_level", "1,0,0.1")
        return [(bc.set_random_parameters(True), bc.params.L[0], bc.params.L[1], bc.params.surface_level)
                for _ in range(4)]

    assert draw(5) == draw(5) != draw(6)
    assert all(ok and w == h for ok, w, h, _ in draw(5))
    bc = BatchCreation(Params(), seed=1)
    bc.add_parameter("slice_width", "0,1")
    assert not bc.set_random_parameters(False)
    assert "not enough parameters" in capsys.readouterr().err
    bc = BatchCreation(Params(), seed=1)
    bc.add_parameter("slice_width", "2,1,2")
    with pytest.raises(ValueError):
        bc.set_random_parameters(False)


def test_gui_callback(tmp_path):
    p = Params()
    p.set_n_points_x(16)
    p.set_n_points_z(8)
    bc = BatchCreation(p, seed=1)
    bc.add_parameter("slice_width", "1,1.5")
    bc.add_parameter("miller_l", "1,2")
    prog = []
    cb = GuiCallback(str(tmp_path / "projection"), progress=prog.append)
    cb.init()
    assert bc.do_loop(cb) == 2  # (0,0,2) repeats (0,0,1); the directions reset with each width
    cb.finalize()
    lines = (tmp_path / "projection_summary.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == [str(tmp_path / f"projection_{i}.png") for i in range(2)]
    assert "slice_width=1.5 " in lines[1] and lines[1].endswith(" ")
    assert prog == [0, 2]
    assert (tmp_path / "projection_1.png").exists()


def test_compat_post_processing_and_help(tmp_path, monkeypatch, capsys):
    from spire import imaging as I

    monkeypatch.chdir(tmp_path)
    img = np.tile(np.arange(30, dtype=np.uint8) * 8, (20, 1))
    I.write_png(img, "a.png")
    assert batch_compat.main(["--gaussian_blur", "1", "--seed", "3", "--post_processing", "a.png"]) == 0
    np.testing.assert_array_equal(I.read_png("a.png"), I.gaussian_blur(img, 1))
    assert batch_compat.main([]) == 0
    assert "--miller_h" in capsys.readouterr().out
    assert batch_compat.main(["--membranes", "0.1,0.03", "--filled_channels", "0,1,0", "--resolution", "4,4"]) == 1
    assert "couldn't find main membrane" in capsys.readouterr().err
