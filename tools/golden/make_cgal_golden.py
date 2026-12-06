#!/usr/bin/env python3
"""CGAL surface areas from SPIRE's USE_CGAL build, for tests/parity/test_cgal_area.py.

    cmake -S tools/golden -B build-cgal -DGOLDEN_USE_CGAL=ON && cmake --build build-cgal --target spire_golden
    python tools/golden/make_cgal_golden.py --harness build-cgal/spire_golden --out tests/parity/golden/cgal_areas.json

Runs the measurement cases of the default matrix (those with ``area``). CGAL's advancing-front reconstruction
returns its facets in an order that depends on heap addresses, so the C++ sum varies in the last bits from
run to run: the test compares with a relative tolerance (T2, PORTING_PLAN.md §6.4).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_golden as G  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = []
    for i, c in enumerate(G.default_cases()):
        if "area" not in c.get("measure", ""):
            continue
        with tempfile.TemporaryDirectory() as d:
            r = G.run_case(a.harness, c, Path(d))
        if "error" in r:
            print(f"case {i}: {r['error']}", file=sys.stderr)
            return 1
        out.append({"name": G.case_name(i, c), "params": c, "surface_area": r["scalars"]["surface_area"]})
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} cases -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
