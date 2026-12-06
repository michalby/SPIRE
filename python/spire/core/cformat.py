"""C/C++ text conversions used by the parameter and config files."""
from __future__ import annotations

import math
import re

_FLOAT = re.compile(r"\s*([+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|inf(?:inity)?|nan))", re.I)
_INT = re.compile(r"\s*([+-]?\d+)")


def ostream_double(x: float, precision: int = 6) -> str:
    """``std::ostream << double`` with default flags (``%g``; ``setprecision`` = ``precision``)."""
    if math.isnan(x):
        return "-nan" if math.copysign(1.0, x) < 0 else "nan"
    if math.isinf(x):
        return "-inf" if x < 0 else "inf"
    return format(x, f".{max(precision, 1)}g")


def stod(s: str) -> float:
    """``std::stod``: parse the longest leading number, raise ``ValueError`` if there is none."""
    m = _FLOAT.match(s)
    if not m:
        raise ValueError(f"stod: no conversion: {s!r}")
    return float(m.group(1))


def stoi(s: str) -> int:
    """``std::stoi``."""
    m = _INT.match(s)
    if not m:
        raise ValueError(f"stoi: no conversion: {s!r}")
    return int(m.group(1))


def str_split(s: str, delim: str) -> list[str]:
    """``my_utility::str_split``: split and drop empty pieces."""
    return [w for w in s.split(delim) if w != ""]


def strip(s: str, c: str = " ") -> str:
    """``my_utility::strip``: remove a character from both ends (``in.erase`` loop)."""
    return s.strip(c)
