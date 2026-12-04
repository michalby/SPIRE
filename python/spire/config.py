"""``global_settings`` (src/global_settings.hpp) and its config file ``global_settings.conf``.

Note (PORTING_PLAN.md §3.5): the C++ batch tool and table generator open the misspelled
``global_settins.conf`` and so always use these defaults; the GUI reads the real file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .core.cformat import stod, stoi, str_split, strip


@dataclass
class GlobalSettings:
    level_min_width: float = 0.05
    g_color_b1: str = "#5aa02c"
    g_color_b2: str = "#ffcc00"
    g_color_n: str = "#c83737"
    res_measure_vol: int = 76
    res_measure_area: int = 76
    res_measure_perc: int = 76

    @classmethod
    def load(cls, filename: str | Path | None) -> GlobalSettings:
        """Read a config file with the C++ parser's rules; a missing file gives the defaults."""
        gs = cls()
        if filename is None:
            return gs
        try:
            text = Path(filename).read_text()
        except OSError:
            return gs
        for line in text.split("\n"):
            line = strip(strip(line, " "), "=")
            if line == "" or line[0] == "#":
                continue
            pair = str_split(line, "=")
            if len(pair) != 2:
                continue
            key, val = strip(pair[0]), strip(pair[1])
            if key in ("g_color_b1", "g_color_b2", "g_color_n"):
                setattr(gs, key, val)
            elif key in ("res_measure_vol", "res_measure_area", "res_measure_perc"):
                setattr(gs, key, stoi(val))
            elif key == "level_min_width":
                gs.level_min_width = stod(val)
        return gs
