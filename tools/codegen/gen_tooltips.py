#!/usr/bin/env python3
"""Generate ``python/spire/gui/tooltips.py`` from src/sp_gui_tooltips.h (the GUI's tooltip texts).

    python3 tools/codegen/gen_tooltips.py [--check]
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "sp_gui_tooltips.h"
OUT = ROOT / "python" / "spire" / "gui" / "tooltips.py"


def render() -> str:
    text = SRC.read_text()
    items = re.findall(r'const std::string (\w+)\s*=\s*("(?:[^"\\]|\\.)*")\s*;', text)
    lines = ['"""Tooltip texts of the GUI, generated from src/sp_gui_tooltips.h by tools/codegen/gen_tooltips.py."""',
             "# ruff: noqa: E501", ""]
    for name, lit in items:
        value = ast.literal_eval(lit)  # C escapes used here (\n, \") read the same in Python
        lines.append(f"{name.upper()} = {value!r}")
    return "\n".join(lines) + "\n"


def main() -> int:
    out = render()
    if "--check" in sys.argv:
        return 0 if OUT.read_text() == out else 1
    OUT.write_text(out)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
