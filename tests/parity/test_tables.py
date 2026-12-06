"""``spire.tablegen`` against ``vols_Lonsdaleite.dat`` written by the unchanged ``get_channel_proportions``."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from spire import tablegen as T

GOLDEN = (Path(__file__).parent / "golden" / "batch" / "vols_Lonsdaleite.dat").read_text()


def test_levels_and_some_rows():
    lv = T.level_range()
    rows = GOLDEN.split("\n\n\n\n")[0].splitlines()
    assert len(lv) == len(rows) == 71
    pick = [33, 36, 40]
    t = T.channel_proportions(3, 200, [lv[i] for i in pick])
    got = T.format_table(t).split("\n\n\n\n")[0].splitlines()
    assert got == [rows[i] for i in pick]


def test_format_blocks():
    t = T.VolumeTable("X", [0.0, 0.5], [[1.0, 0.0, 0.0], [0.25, 0.5, 0.25]])
    assert T.format_table(t) == ("0  1 0 0\n0.5  0.25 0.5 0.25\n\n\n\n"
                                 "const std::map<double, double> X_SURFACE_VOL = {{1, 0}, {0.5, 0.5}};\n\n\n"
                                 "const std::map<double, double> X_SURFACE_VOL_INV = {{0, 1}, {0.5, 0.5}};")


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("SPIRE_SLOW"), reason="about 90 s; set SPIRE_SLOW=1")
def test_full_table(tmp_path):
    path = T.write_table(T.channel_proportions(3), tmp_path)
    assert path.read_text() == GOLDEN
