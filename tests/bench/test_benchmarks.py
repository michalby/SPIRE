"""Performance budgets of PORTING_PLAN.md §6.1 (pytest-benchmark).

Opt-in, because they take a minute and depend on the machine::

    SPIRE_BENCH=1 .venv/bin/python -m pytest tests/bench --benchmark-only

Each benchmark fails if its best round exceeds the budget times ``SPIRE_BENCH_SLACK`` (default 1.5,
for slower CI runners). The results table is the record for docs/benchmarks.md.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("pytest_benchmark")
if os.environ.get("SPIRE_BENCH") != "1":
    pytest.skip("benchmarks are opt-in: set SPIRE_BENCH=1", allow_module_level=True)

from spire import Params, measure_slice, project  # noqa: E402
from spire._native import have_kernels  # noqa: E402

SLACK = float(os.environ.get("SPIRE_BENCH_SLACK", "1.5"))
SURFACES = ["gyroid", "diamond", "primitive", "lonsdaleite", "iwp", "beta_m", "sigma_p"]


def gui_default(t: int = 0) -> Params:
    """The GUI's start-up view: x = 150, z = 75 (y follows the aspect ratio)."""
    p = Params()
    p.set_type(t)
    p.set_n_points_x(150)
    p.set_n_points_z(75)
    return p


def check(benchmark, budget: float) -> None:
    best = benchmark.stats.stats.min
    assert best < budget * SLACK, f"best {best:.3f} s > budget {budget} s × {SLACK}"


@pytest.fixture(autouse=True)
def _need_kernels():
    if not have_kernels():
        pytest.skip("the budgets assume the Rust kernels")


@pytest.mark.parametrize("t", range(7), ids=SURFACES)
def test_exact_projection(benchmark, t):
    p = gui_default(t)
    benchmark.pedantic(project, args=(p, "exact"), rounds=3, warmup_rounds=1)
    check(benchmark, 0.5 if t not in (5, 6) else 1.0)


@pytest.mark.parametrize("t", range(7), ids=SURFACES)
def test_continuous_projection(benchmark, t):
    p = gui_default(t)
    benchmark.pedantic(project, args=(p, "continuous"), rounds=2, warmup_rounds=1)
    check(benchmark, 3.0 if t not in (5, 6) else 6.0)


@pytest.mark.parametrize("what", ["volume", "area", "percolation", "network"])
def test_measurement(benchmark, what):
    p = Params()  # measurements use the res_measure_* / 76-voxel settings, not the view resolution
    benchmark.pedantic(measure_slice, args=(p, what), rounds=2, warmup_rounds=1)
    check(benchmark, 2.0)
