# Benchmarks

These are the budgets from PORTING_PLAN.md §6.1. The suite in `tests/bench/` checks them. It is
opt-in:

```bash
SPIRE_BENCH=1 .venv/bin/python -m pytest tests/bench --benchmark-only
```

A benchmark fails if its best round exceeds the budget times `SPIRE_BENCH_SLACK` (default 1.5).

## Results

The machine: a 4-core x86-64 Linux cloud container, Python 3.13, Rust kernels built with
`--release`. The best of 2–3 rounds is shown, after one warm-up round.

Projections use the app's default view, x = 150 and z = 75 (150 × 150 × 75 ≈ 1.7 M voxels):

| Surface | `exact` | `continuous` (count) |
|---|---|---|
| Gyroid | 0.68 s | 2.96 s |
| Diamond | 0.61 s | 3.31 s |
| Primitive | 0.65 s | 2.15 s |
| Lonsdaleite | 0.27 s | 2.21 s |
| I-WP | 0.24 s | 3.46 s |
| β-M rods | 0.42 s | 4.19 s |
| Σ⁺ rods | 0.50 s | 5.27 s |

Measurements of the primitive unit cell use the shipped settings (76 voxels):

| Measurement | Time |
|---|---|
| volume | 0.06 s |
| area (voxel faces) | 0.10 s |
| percolation | 0.18 s |
| network | 0.36 s |
| area with CGAL (Gyroid, β-M; including the projection) | 0.44 s, 0.33 s |

The budgets in the suite are:

| What | Budget |
|---|---|
| `exact` projection | 0.5 s (1.0 s for the rod packings) |
| `continuous` projection | 3 s (6 s for the rod packings) |
| each measurement | 2 s |

On this shared container, the `exact` projections of Gyroid, Diamond and Primitive were slightly over
0.5 s. Single runs on a quiet machine took 0.2–0.4 s. All benchmarks pass within the slack.

## Notes

- The rod packings (β-M and Σ⁺) are Fourier series of about 130 terms. In the continuous engine, their
  value and gradient run in a Rust kernel (`series_value_grad`). With that kernel, a projection takes
  4–5 s; with NumPy alone it took 14–19 s.
- The rest of the continuous engine's time is the k-d tree search and the Newton refinement of the
  cubic surfaces, which run in NumPy and SciPy.
- The exact engine's hot loops run in Rust: voxel levels, the distance transform, thinning and the
  max-radius covering.
