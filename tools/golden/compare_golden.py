#!/usr/bin/env python3
"""Compare two golden-data directories array by array (used by CI to check reproducibility)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

UNDEFINED_LIMIT = 1e6  # a percolation threshold this large is SPIRE reading an uninitialised local


def _defined(scalars: dict | None) -> dict | None:
    """Drop percolation thresholds that are uninitialised memory in SPIRE (PORTING_PLAN.md §4.2)."""
    if scalars is None:
        return None
    out = dict(scalars)
    for key in ("perc_threshold", "perc_threshold_periodic"):
        if key in out:
            out[key] = [v if abs(v) < UNDEFINED_LIMIT else None for v in out[key]]
    return out


def main(a: Path, b: Path) -> int:
    ia = json.loads((a / "index.json").read_text())
    ib = json.loads((b / "index.json").read_text())
    bad = 0
    if [c["params"] for c in ia] != [c["params"] for c in ib]:
        print("case matrices differ")
        return 1
    for ca, cb in zip(ia, ib, strict=False):
        sa, sb = _defined(ca.get("scalars")), _defined(cb.get("scalars"))
        if sa != sb or ca.get("error") != cb.get("error"):
            print(f"{ca['name']}: scalars differ")
            bad += 1
            continue
        if "error" in ca:
            continue
        with np.load(a / f"{ca['name']}.npz") as za, np.load(b / f"{cb['name']}.npz") as zb:
            for k in za.files:
                if k not in zb.files or not np.array_equal(za[k], zb[k]):
                    print(f"{ca['name']}: {k} differs")
                    bad += 1
    print(f"{len(ia)} cases compared, {bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
