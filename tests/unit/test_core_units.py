import math
import subprocess
import sys
from pathlib import Path

import pytest

from spire.config import GlobalSettings
from spire.core import lattice, tables
from spire.core.cformat import ostream_double, stod, stoi, str_split
from spire.params import InvalidParameter, Params

ROOT = Path(__file__).resolve().parents[2]


def test_c_round_half_away_from_zero():
    assert lattice.c_round(0.5) == 1.0 and lattice.c_round(-0.5) == -1.0 and lattice.c_round(2.5) == 3.0
    assert lattice.c_round(0.49999999999999994) == 0.0


def test_mod_snaps():
    assert lattice.mod(2.0000001, 1.0) == pytest.approx(0.0000001, abs=1e-6)
    assert lattice.mod(1.999999999, 1.0) == pytest.approx(-1e-9, abs=1e-12)


def test_tables_first_insert_wins_and_clamp():
    assert tables.get_level("Gyroid", 1.0) == -3.5
    assert tables.get_level("Gyroid", 0.0) == 1.6
    assert tables.get_level("Gyroid", 2.0) == -3.5  # clamp at the end
    assert tables.get_prop("Gyroid", -3.0) == 1.0  # INV plateau
    with pytest.warns(RuntimeWarning):
        assert tables.get_level("Beta-M rods", 0.5) == 0.5


def test_cformat():
    assert ostream_double(1.97065e-15) == "1.97065e-15"
    assert ostream_double(0.1) == "0.1" and ostream_double(100000.0) == "100000" and ostream_double(1e6) == "1e+06"
    assert stod(" 1.5abc") == 1.5 and stoi("12x") == 12
    assert str_split("a==b=", "=") == ["a", "b"]


def test_config_defaults_and_file(tmp_path):
    assert GlobalSettings.load(tmp_path / "missing.conf") == GlobalSettings()
    gs = GlobalSettings.load(ROOT / "global_settings.conf")
    assert (gs.res_measure_vol, gs.res_measure_area, gs.res_measure_perc) == (-1, -1, 76)
    assert gs.level_min_width == 0.05


def test_setter_quirks():
    p = Params()
    with pytest.raises(InvalidParameter):
        p.set_l(0)
    assert p.l == 1
    with pytest.raises(InvalidParameter):
        p.set_n_points_z(0)
    assert p.n_points_z == 50
    p.set_type(99)
    assert p.type == 2
    p.set_membranes([0, 0.1, 0.3, 0.05])
    assert p.channel_filled == [0, 1, 0, 1, 0]
    p.set_channel_fill([1, 1, 1])  # wrong length: ignored
    assert p.channel_filled == [0, 1, 0, 1, 0]
    p.set_membranes([0.1, 0.1])
    with pytest.warns(RuntimeWarning):
        assert math.isnan(p.get_parameter("membrane_width"))


@pytest.mark.parametrize("script", ["gen_fourier_tables.py", "gen_volume_tables.py", "gen_tooltips.py"])
def test_generated_tables_up_to_date(script):
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "codegen" / script), "--check"], capture_output=True)
    assert r.returncode == 0, r.stdout
