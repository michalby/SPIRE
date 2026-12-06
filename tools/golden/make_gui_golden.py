"""Builds the orientation-sketch probe (unchanged ``slice_orientation_visualisation.cpp`` + ``drawme.cpp``)
and writes ``tests/parity/golden/gui/orientation.json``: SVG strings for 7 types × 8 orientations.

Needs g++. Usage: ``python tools/golden/make_gui_golden.py``.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
HKL = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 1, 1), (1, 2, 3), (-2, 1, 0), (3, -1, 2), (0, 1, 1)]


def main() -> None:
    from spire.core.lattice import UNITCELL_DIM
    from spire.gui.orientation_svg import uc_base
    from spire.params import Params

    out = ROOT / "tests/parity/golden/gui"
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory() as t:
        exe = Path(t) / "orientation_probe"
        src = ROOT / "src"
        subprocess.run(["g++", "-O2", "-std=c++11", "-ffp-contract=off", "-I", str(src),
                        str(ROOT / "tools/codegen/orientation_probe.cpp"),
                        str(src / "slice_orientation_visualisation.cpp"), str(src / "drawme.cpp"), "-o", str(exe)],
                       check=True)
        for type_ in range(7):
            for hkl in HKL:
                p = Params()
                p.set_type(type_)
                p.set_hkl(*hkl)
                base, dims = uc_base(p), list(UNITCELL_DIM[type_])
                svg = subprocess.run([str(exe), *map(repr, map(float, base + dims))], capture_output=True, text=True,
                                     check=True).stdout
                cases.append({"type": type_, "hkl": list(hkl), "base": base, "L": dims, "svg": svg})
    (out / "orientation.json").write_text(json.dumps(cases, indent=0) + "\n")
    print(f"wrote {out / 'orientation.json'} ({len(cases)} sketches)")


if __name__ == "__main__":
    main()
