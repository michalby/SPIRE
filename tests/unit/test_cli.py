"""The ``spire`` command line."""
from __future__ import annotations

import re

import numpy as np
import pytest

from spire import imaging as I
from spire.cli.main import main

SMALL = ["--resolution", "24,12"]


def _renamed(summary, prefix: str) -> str:
    return re.sub(r"^c_", prefix, summary.read_text(), flags=re.M)


def test_help(capsys):
    assert main([]) == 0
    assert "project" in capsys.readouterr().out


def test_project_png_and_params(tmp_path, capsys):
    out = tmp_path / "a.png"
    pf = tmp_path / "a.txt"
    assert main(["project", *SMALL, "--set", "struct_types=0", "--set", "miller_l=2", "--set", "membranes=0,0.05",
                 "--invert", "-o", str(out), "--save-params", str(pf)]) == 0
    img = I.read_png(out)
    assert img.shape == (24, 24) and img.dtype == np.uint8
    out2 = tmp_path / "b.png"
    assert main(["project", "--params", str(pf), "--invert", "-o", str(out2)]) == 0
    np.testing.assert_array_equal(I.read_png(out2), img)
    assert main(["project", *SMALL, "--engine", "continuous", "-o", str(tmp_path / "c.npy")]) == 0
    assert np.load(tmp_path / "c.npy").shape == (24, 24)


def test_project_continuous_options(tmp_path, capsys):
    from spire import Params, project
    from spire.engines.continuous import Options

    out = tmp_path / "ray.npy"
    assert main(["project", *SMALL, "--engine", "continuous", "--projection", "ray", "--samples", "2",
                 "-o", str(out)]) == 0
    p = Params()
    p.set_n_points_x(24)
    p.set_n_points_z(12)
    ref = project(p, "continuous", options=Options(mode="ray", samples=2)).projection
    np.testing.assert_array_equal(np.load(out), ref)
    assert main(["project", *SMALL, "--projection", "ray", "-o", str(tmp_path / "x.png")]) == 1
    assert "need --engine continuous" in capsys.readouterr().err


def test_project_errors(capsys):
    assert main(["project", "--set", "nonsense=1"]) == 1
    assert "unknown parameter" in capsys.readouterr().err
    assert main(["project", "--set", "slice_width=-1"]) == 1


@pytest.mark.parametrize("jobs", [1, 2])
def test_batch_ordered_matches_compat(tmp_path, monkeypatch, jobs):
    from spire.cli import batch_compat

    monkeypatch.chdir(tmp_path)
    assert batch_compat.main(["--membranes", "0,0.03", "--filled_channels", "0,1,0", "--resolution", "20,10",
                              "--fn_prefix", "c", "--struct_types", "0,1", "--miller_h", "0,1",
                              "--uc_scale_ab", "1,1.5"]) == 0
    assert main(["batch", "--set", "membranes=0,0.03", "--resolution", "20,10", "--prefix", "out/n",
                 "--sweep", "struct_types=0,1", "--sweep", "miller_h=0,1", "--sweep", "uc_scale_ab=1,1.5",
                 "-j", str(jobs), "-q"]) == 0
    c = sorted(tmp_path.glob("c_*.png"))
    n = sorted((tmp_path / "out").glob("n_*.png"))
    assert len(c) == len(n) == 4  # uc_scale_ab changes fastest: same hkl direction, skipped (as in C++)
    for a, b in zip(c, n, strict=True):
        np.testing.assert_array_equal(I.read_png(a), I.read_png(b))
    assert _renamed(tmp_path / "c_summary.txt", "out/n_") == (tmp_path / "out/n_summary.txt").read_text()


def test_batch_random_matches_compat(tmp_path, monkeypatch):
    from spire.cli import batch_compat

    monkeypatch.chdir(tmp_path)
    assert batch_compat.main(["--membranes", "0,0.03", "--filled_channels", "0,1,0", "--resolution", "16,8",
                              "--fn_prefix", "c", "--mode", "random", "--N", "6", "--seed", "4", "--skip",
                              "struct_types,3", "--struct_types", "0,0,2.9", "--miller_l", "0,-1,1.5"]) == 0
    assert main(["batch", "--set", "membranes=0,0.03", "--resolution", "16,8", "--prefix", "n", "--mode",
                 "random", "-N", "6", "--seed", "4", "--skip", "struct_types=3", "--sweep", "struct_types=0,0,2.9",
                 "--sweep", "miller_l=0,-1,1.5", "-j", "2", "-q"]) == 0
    assert (tmp_path / "c_faulty.txt").read_text() == (tmp_path / "n_faulty.txt").read_text() != ""
    assert _renamed(tmp_path / "c_summary.txt", "n_") == (tmp_path / "n_summary.txt").read_text()


def test_measure(capsys):
    assert main(["measure", "volume", "area", "--resolution", "20,20"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("volumes ") and "areas " in out
    vols = [float(v) for v in out.splitlines()[0].split()[1:]]
    assert len(vols) == 3 and abs(vols[0] - vols[2]) < 0.05


def test_export(tmp_path, capsys):
    pre = str(tmp_path / "x")
    for what in ("grid", "surface-points", "mrct"):
        assert main(["export", what, *SMALL, "--prefix", pre]) == 0
    assert (tmp_path / "x_grid.dat").exists()
    assert (tmp_path / "x_membrane_0.dat").exists()
    assert (tmp_path / "x_max_rad_transform.dat").stat().st_size > 0


def test_postprocess(tmp_path):
    src = np.tile(np.arange(32, dtype=np.uint8) * 7, (16, 1))
    I.write_png(src, tmp_path / "a.png")
    assert main(["postprocess", str(tmp_path / "a.png"), "--blur", "1", "--noise", "30", "--seed", "2",
                 "-o", str(tmp_path / "b.png")]) == 0
    want = I.post_process(src, None, 1, 30, 2)
    np.testing.assert_array_equal(I.read_png(tmp_path / "b.png"), want)


def test_tables_small(tmp_path, capsys):
    assert main(["tables", "--type", "2", "--res", "12", "--begin", "-0.2", "--end", "0.25", "--step", "0.2",
                 "-o", str(tmp_path), "-q"]) == 0
    text = (tmp_path / "vols_Primitive.dat").read_text()
    assert text.count("\n\n\n") == 2 and "Primitive_SURFACE_VOL_INV" in text


def test_mesh(tmp_path, capsys):
    pytest.importorskip("trimesh")
    out = tmp_path / "m.stl"
    assert main(["mesh", "--set", "struct_types=0", "--voxel", "0.06", "-o", str(out)]) == 0
    assert out.stat().st_size > 0 and "closed" in capsys.readouterr().out
