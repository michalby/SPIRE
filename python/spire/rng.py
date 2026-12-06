"""``std::mt19937`` and the libstdc++ distributions SPIRE uses (PORTING_PLAN.md §8).

With the same seed these give the same numbers as the C++ build (libstdc++, GCC 13): random batches
(``set_random_parameters``) and post-processing (``img_manip.cpp``) can be reproduced exactly.
``tests/parity/test_random.py`` checks them against a compiled probe (``tools/golden/make_random_golden.py``).
"""
from __future__ import annotations

import math
import time

_N, _M = 624, 397
_MASK32 = 0xFFFFFFFF


class MT19937:
    """``std::mt19937`` (32-bit Mersenne Twister, default seed 5489)."""

    min = 0
    max = _MASK32

    def __init__(self, seed: int = 5489) -> None:
        self.seed(seed)

    def seed(self, seed: int) -> None:
        mt = [0] * _N
        mt[0] = seed & _MASK32
        for i in range(1, _N):
            mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & _MASK32
        self._mt = mt
        self._i = _N

    def _twist(self) -> None:
        mt = self._mt
        for i in range(_N):
            y = (mt[i] & 0x80000000) | (mt[(i + 1) % _N] & 0x7FFFFFFF)
            v = mt[(i + _M) % _N] ^ (y >> 1)
            if y & 1:
                v ^= 0x9908B0DF
            mt[i] = v
        self._i = 0

    def __call__(self) -> int:
        if self._i >= _N:
            self._twist()
        y = self._mt[self._i]
        self._i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & _MASK32


def clock_seed() -> int:
    """What the C++ uses: ``system_clock::now().time_since_epoch().count()`` (ns), truncated by ``seed()``."""
    return time.time_ns()


def generate_canonical(g: MT19937) -> float:
    """``std::generate_canonical<double, 53>``: two 32-bit draws."""
    r = 4294967296.0
    s = float(g()) + float(g()) * r
    ret = s / (r * r)
    if ret >= 1.0:
        ret = math.nextafter(1.0, 0.0)
    return ret


def uniform_real(g: MT19937, a: float, b: float) -> float:
    """``std::uniform_real_distribution<double>(a, b)``."""
    return generate_canonical(g) * (b - a) + a


class NormalDistribution:
    """``std::normal_distribution<double>`` (Marsaglia polar method; keeps the second value)."""

    def __init__(self, mean: float = 0.0, stddev: float = 1.0) -> None:
        self.mean, self.stddev = mean, stddev
        self._saved: float | None = None

    def __call__(self, g: MT19937) -> float:
        if self._saved is not None:
            ret, self._saved = self._saved, None
        else:
            while True:
                x = 2.0 * generate_canonical(g) - 1.0
                y = 2.0 * generate_canonical(g) - 1.0
                r2 = x * x + y * y
                if not (r2 > 1.0 or r2 == 0.0):
                    break
            mult = math.sqrt(-2 * math.log(r2) / r2)
            self._saved = x * mult
            ret = y * mult
        return ret * self.stddev + self.mean


def uniform_int(g: MT19937, a: int, b: int) -> int:
    """``std::uniform_int_distribution<int>(a, b)`` for ranges below 2³² (Lemire, libstdc++ ≥ 11)."""
    urange = b - a
    if urange == _MASK32:
        return g() + a
    rng = urange + 1
    product = g() * rng
    low = product & _MASK32
    if low < rng:
        threshold = (-rng & _MASK32) % rng
        while low < threshold:
            product = g() * rng
            low = product & _MASK32
    return (product >> 32) + a
