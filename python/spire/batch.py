"""Batch creation, ``batch_creation`` (src/batch_lib.cpp), and the batch tool's callbacks (src/batch_tool.cpp).

:class:`BatchCreation` walks all combinations of the swept parameters like an odometer (the last
parameter changes fastest) and skips Miller-index triples whose direction was already done;
:meth:`BatchCreation.set_random_parameters` draws random parameters with the same random numbers as the
C++ for the same seed. A callback computes and saves each projection.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from typing import IO

from . import Engine
from . import imaging as I
from . import rng as R
from .config import GlobalSettings
from .core.cformat import ostream_double, stod, str_split
from .params import PARAMETER_NAMES, InvalidParameter, Params

__all__ = ["BatchCreation", "Callback", "ToolCallback", "GuiCallback", "gcd_euclid", "plan_ordered", "plan_random",
           "run_tool_jobs", "tool_job"]


Callback = Callable[["BatchCreation", list[float]], bool]
"""Called with the batch object (its ``params`` set) and the current swept values; False stops the loop."""


def gcd_euclid(vals: Sequence[int]) -> int:
    """``my_utility::gcd_euclid`` of a list (0 for an empty list)."""
    if not vals:
        return 0
    g = vals[0]
    for v in vals[1:]:
        g = math.gcd(g, v) if (g or v) else 0
    return g


def _trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


class BatchCreation:
    """``batch_creation``. ``seed`` seeds the ``std::mt19937`` used by random mode."""

    def __init__(self, params: Params, seed: int | None = None) -> None:
        self.params = params
        self.parameters: list[str] = []
        self.values: list[list[float]] = []
        self.generator = R.MT19937((R.clock_seed() // 10**9 if seed is None else seed) & 0xFFFFFFFF)
        self.external_counter = 0  # configurations considered, including skipped ones
        self.log: IO[str] = sys.stdout
        self.err: IO[str] = sys.stderr

    # ------------------------------------------------------------ parameters
    def add_parameter(self, parameter: str, values: str | Sequence[float]) -> None:
        """A comma-separated list, a range ``start:stop:step`` (accumulated in double, end included when
        reached; counting down needs a negative step), or a sequence of numbers."""
        if not isinstance(values, str):
            self.parameters.append(parameter)
            self.values.append([float(v) for v in values])
            return
        parts_range = str_split(values, ":")
        parts = str_split(values, ",")
        vals: list[float] = []
        if len(parts_range) > 1:
            if len(parts_range) < 3:
                raise ValueError(f"invalid range in {values}")
            start, end, step = (stod(s) for s in parts_range[:3])
            if step == 0 or (start < end and step < 0) or (start > end and step > 0):
                raise ValueError(f"invalid range in {values}")
            ii = start
            if start < end:
                while ii <= end:
                    vals.append(ii)
                    ii += step
            elif start > end:  # the C++ subtracts the (negative) step and never ends; this counts down
                while ii >= end:
                    vals.append(ii)
                    ii += step
            else:
                vals.append(start)
        else:
            vals = [stod(s) for s in parts]
        if not vals:
            raise ValueError(f"{parameter}: no values")
        self.parameters.append(parameter)
        self.values.append(vals)

    def reset_parameters(self) -> None:
        self.parameters.clear()
        self.values.clear()

    def total_combinations(self) -> int:
        return math.prod(len(v) for v in self.values)

    def format_cur_parameters(self, vals: Sequence[float]) -> str:
        return "".join(f"{n}={ostream_double(v)} " for n, v in zip(self.parameters, vals, strict=True))

    # ---------------------------------------------------------------- loops
    @staticmethod
    def check_hkl_doubles(h: float, k: float, l: float, visited: set[tuple[int, int, int]]) -> bool:
        """True if the direction (h, k, l) was done already (the sign counts: (1,0,0) ≠ (-1,0,0))."""
        hi, ki, li = int(h), int(k), int(l)
        g = abs(gcd_euclid([abs(hi), abs(ki), abs(li)]))
        if g == 0:
            raise ZeroDivisionError("hkl = 000")
        red = (_trunc_div(hi, g), _trunc_div(ki, g), _trunc_div(li, g))
        if red in visited:
            return True
        visited.add(red)
        return False

    def do_loop(self, callback: Callback) -> int:
        """All combinations; returns how many the callback was called for. A callback returning False stops."""
        if any(len(v) == 0 for v in self.values):
            raise ValueError("a swept parameter has no values")
        pos = {n: i for i, n in enumerate(self.parameters)}  # the last occurrence, as in C++
        miller = [pos[n] for n in ("miller_h", "miller_k", "miller_l") if n in pos]
        n_miller = sum(1 for n in self.parameters if n in ("miller_h", "miller_k", "miller_l"))
        hkl_first = min(miller) if miller else -1
        its = [0] * len(self.values)
        computed = 0
        visited: set[tuple[int, int, int]] = set()
        if not its:
            return 0
        while True:
            stop = False
            for ii in range(len(its) - 1, -1, -1):
                if its[ii] == len(self.values[ii]):
                    its[ii] = 0
                    if ii == 0:
                        stop = True
                    else:
                        its[ii - 1] += 1
                    if ii == hkl_first:
                        visited.clear()
                if n_miller == 0:
                    visited.clear()
            if stop:
                break
            cur = [self.values[i][its[i]] for i in range(len(its))]
            caught = False
            for name, val in zip(self.parameters, cur, strict=True):
                try:
                    self.params.set_parameter(name, val)
                except InvalidParameter as e:
                    print(f"{self.format_cur_parameters(cur)}: {e}", file=self.log)
                    caught = True
            if not caught and not self.check_hkl_doubles(self.params.h, self.params.k, self.params.l, visited):
                if not callback(self, cur):
                    break
                computed += 1
            its[-1] += 1
            self.external_counter += 1
        return computed

    def set_random_parameters(self, quadratic: bool, skip: Sequence[str] = ()) -> bool:
        """Draws every parameter not in ``skip`` from its distribution ``(0, lo, hi)`` uniform or
        ``(1, mu, sigma)`` normal (a new distribution object per draw, as in C++). Returns False if a
        value was rejected (the setter's fallback stays) or a parameter has the wrong number of values."""
        caught = False
        for name, vals in zip(self.parameters, self.values, strict=True):
            if name in skip:
                continue
            if len(vals) != 3:
                print(f"{name}: not enough parameters provided! Provide three comma-separated parameters!",
                      file=self.err)
                return False
            if int(vals[0]) == 0:
                val = R.uniform_real(self.generator, vals[1], vals[2])
            elif vals[0] == 1:
                val = R.NormalDistribution(vals[1], vals[2])(self.generator)
            else:  # the C++ would use an uninitialised value
                raise ValueError(f"{name}: unknown distribution {vals[0]!r} (0 = uniform, 1 = normal)")
            try:
                self.params.set_parameter(name, val)
            except InvalidParameter:
                caught = True
        if quadratic:
            self.params.set_slice_height(self.params.L[0])
        return not caught


# ---------------------------------------------------------------- callbacks
def _render(p: Params, engine: Engine | str, gs: GlobalSettings | None, invert: bool, scaling: str, options=None):
    from .api import project

    p.validate_uc_scaling()
    return project(p, engine, gs, options=options).image(invert, scaling)


def tool_job(p: Params, fn: str, engine, gs, invert: bool, scaling: str, grains, blur: float, noise: float,
             seed: int | None, options) -> str:
    """Computes, post-processes and writes one image of the batch tool (picklable, for ``jobs > 1``)."""
    img = _render(p, engine, gs, invert, scaling, options)
    I.write_png(I.post_process(img, list(grains) or None, blur, noise, seed), fn)
    return fn


def _summary_human(fn: str, p: Params) -> str:
    return fn + "    " + "".join(f"{n}={ostream_double(p.get_parameter(n))} " for n in PARAMETER_NAMES)


class ToolCallback:
    """``cmd_callback`` of the batch tool: ``<prefix>_00000.png``…, post-processing, ``<prefix>_summary.txt``.

    Images are inverted with linear scaling. ``seed`` makes the post-processing reproducible (the C++
    reads the clock).
    """

    def __init__(self, prefix: str, summary_format: str = "csv", gaussian_noise: float = -1,
                 gaussian_blur: float = -1, grains: Sequence[float] = (), engine: Engine | str = Engine.EXACT,
                 gs: GlobalSettings | None = None, seed: int | None = None, options=None,
                 invert: bool = True, scaling: str = "LIN") -> None:
        self.prefix = prefix
        self.counter = 0
        if summary_format not in ("human", "csv"):
            print('unkown summary format, using "csv"', file=sys.stderr)
            summary_format = "csv"
        self.summary_format = summary_format
        self.noise, self.blur, self.grains = gaussian_noise, gaussian_blur, list(grains)
        self.engine, self.gs, self.seed, self.options = engine, gs, seed, options
        self.invert, self.scaling = invert, scaling
        self.files: list[str] = []
        self._summary = open(prefix + "_summary.txt", "w")  # noqa: SIM115 - closed in close()
        if summary_format == "csv":
            self._summary.write("filename" + "".join("," + n for n in PARAMETER_NAMES) + "\n")

    def job(self, p: Params) -> tuple:
        """The arguments of :func:`tool_job` for the next image (and advances the counter)."""
        fn = f"{self.prefix}_{self.counter:05d}.png"
        seed = None if self.seed is None else self.seed + 2 * self.counter
        self.counter += 1
        return (p, fn, self.engine, self.gs, self.invert, self.scaling, self.grains, self.blur, self.noise, seed,
                self.options)

    def record(self, fn: str, p: Params) -> None:
        """Appends the summary line of an image written by :func:`tool_job`."""
        if self.summary_format == "human":
            line = _summary_human(fn, p)
        else:
            line = fn + "".join("," + ostream_double(p.get_parameter(n)) for n in PARAMETER_NAMES)
        self._summary.write(line + "\n")
        self._summary.flush()
        self.files.append(fn)

    def __call__(self, bc: BatchCreation, values: list[float]) -> bool:
        job = self.job(bc.params)
        tool_job(*job)
        self.record(job[1], bc.params)
        return True

    def close(self) -> None:
        self._summary.close()

    def __enter__(self) -> ToolCallback:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class GuiCallback:
    """``gui_callback``: ``<prefix>_0.png``…, summary lines ``fn    name=value …``.

    ``render`` replaces the plain PNG writer (the GUI draws a parameter legend); ``progress`` gets the
    number of configurations considered; ``keep_going`` = False stops the loop after the current image.
    """

    def __init__(self, prefix: str = "./projection", invert: bool = False, scaling: str = "LIN",
                 engine: Engine | str = Engine.EXACT, gs: GlobalSettings | None = None,
                 render: Callable[[Params, object, str], None] | None = None,
                 progress: Callable[[int], None] | None = None, options=None) -> None:
        self.prefix, self.invert, self.scaling = prefix, invert, scaling
        self.engine, self.gs, self.render, self.progress, self.options = engine, gs, render, progress, options
        self.keep_going = True
        self.internal_counter = 0
        self._summary: IO[str] | None = None

    def init(self) -> None:
        self._summary = open(self.prefix + "_summary.txt", "w")  # noqa: SIM115 - closed in finalize()
        self.internal_counter = 0

    def finalize(self) -> None:
        if self._summary:
            self._summary.close()
            self._summary = None

    def __call__(self, bc: BatchCreation, values: list[float]) -> bool:
        if self._summary is None:
            self.init()
        assert self._summary is not None
        p = bc.params
        fn = f"{self.prefix}_{self.internal_counter}.png"
        img = _render(p, self.engine, self.gs, self.invert, self.scaling, self.options)
        if self.render is not None:
            self.render(p, img, fn)
        else:
            I.write_png(img, fn)
        self._summary.write(_summary_human(fn, p) + "\n")
        self._summary.flush()
        self.internal_counter += 1
        if self.progress is not None:
            self.progress(bc.external_counter)
        return self.keep_going



# ---------------------------------------------------------------- whole runs
def plan_ordered(bc: BatchCreation) -> list[Params]:
    """The parameter sets ``do_loop`` would hand to the callback, in order."""
    out: list[Params] = []

    def take(b: BatchCreation, v: list[float]) -> bool:
        b.params.validate_uc_scaling()  # the callback changes the shared parameters, as in C++
        out.append(b.params.copy())
        return True

    bc.do_loop(take)
    return out


def plan_random(bc: BatchCreation, n: int, quadratic: bool = False, skip: Sequence[tuple[str, int]] = ()
                ) -> list[tuple[Params, bool]]:
    """``n`` random parameter sets as the batch tool draws them; ``skip`` = (name, stride): the parameter keeps
    its value except every ``stride``-th projection. The flag is False where a value was rejected."""
    out = []
    for counter in range(n):
        names = [name for name, stride in skip if counter % stride and counter > 0]
        ok = bc.set_random_parameters(quadratic, names)
        bc.params.validate_uc_scaling()
        out.append((bc.params.copy(), ok))
    return out


def run_tool_jobs(cb: ToolCallback, plans: Sequence[Params], jobs: int = 1,
                  progress: Callable[[int, int], None] | None = None) -> list[str]:
    """Renders ``plans`` with the batch tool's callback, ``jobs`` processes at a time; summary in order."""
    work = [cb.job(p) for p in plans]
    done = 0
    if jobs <= 1:
        for job in work:
            tool_job(*job)
            cb.record(job[1], job[0])
            done += 1
            if progress:
                progress(done, len(work))
        return [w[1] for w in work]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    # spawn, not fork: a forked child can hang on locks held by the native thread pools of the parent
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
        for job, _ in zip(work, ex.map(tool_job, *zip(*work, strict=True)), strict=True):
            cb.record(job[1], job[0])
            done += 1
            if progress:
                progress(done, len(work))
    return [w[1] for w in work]
