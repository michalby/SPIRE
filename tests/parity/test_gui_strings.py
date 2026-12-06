"""GUI string builders against the unchanged C++ (tools/golden/make_gui_golden.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from spire.gui.orientation_svg import draw_slice_visualization, slice_visualization, uc_base
from spire.params import Params

CASES = json.loads((Path(__file__).parent / "golden" / "gui" / "orientation.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"t{c['type']}_{''.join(map(str, c['hkl']))}")
def test_orientation_svg(case):
    assert draw_slice_visualization(case["base"], case["L"]) == case["svg"]
    p = Params()
    p.set_type(case["type"])
    p.set_hkl(*case["hkl"])
    assert uc_base(p) == case["base"]
    assert slice_visualization(p) == case["svg"]
