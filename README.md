# SPIRE-py — a Python (+ Rust) port of SPIRE

**SPIRE** (*Structure Projection Image Recognition Environment*, Tobias Hain, GPLv3) computes planar
projections of slices cut out of triply periodic surfaces (gyroid, diamond, primitive, lonsdaleite,
I-WP, β-M and Σ⁺ rod packings). The projections look like TEM images of thin sections through
cubic membranes, prolamellar bodies and similar structures, so you can compare them with micrographs.

This repository is a **fork** of [tohain/SPIRE](https://github.com/tohain/SPIRE). The original C++/Qt
code is unchanged under [`src/`](src/), and its manual is in [`README.upstream.md`](README.upstream.md).
The fork adds a **Python port with Rust kernels** that does everything SPIRE does. The port has two engines:

| Engine | What it does | When to use it |
|---|---|---|
| **`exact`**: the SPIRE algorithm | Reproduces SPIRE's own pipeline step by step: voxel grid, thin `f = c` shell, Euclidean distance transform, channel labelling by voxel distance, and projection by voxel counting. It uses the same float/double types, loop order and rounding as SPIRE. | You need images and numbers identical to SPIRE's, for example to reproduce published figures, use old parameter files or extend old batches. |
| **`continuous`**: the MISTER PLIS method | Uses the method of the *SPIRE 3D model* tool in [`michalby/tools-png`](https://github.com/michalby/tools-png) (`_spire.py`). It computes the exact signed distance to the analytic surface (marching-cubes seed points, a k-d tree, then Newton foot-point refinement). Membranes and filled channels become one implicit solid. The projection is that solid summed through the slab, and the same solid gives a closed, printable 3D mesh. | You want smoother images that do not depend much on resolution, membrane widths that are true lengths rather than voxel-quantised, and a 3D model that matches the image exactly. |

Both engines share the same parameters, parameter files, GUI, batch tool and output formats. You
choose the engine with one switch.

> **Status: planning.** No port code is written yet. The full plan is in
> **[`PORTING_PLAN.md`](PORTING_PLAN.md)**: architecture, a module-by-module mapping from C++ to Python
> and Rust, the parity test strategy and milestones.

---

## What the port will offer (feature parity checklist)

Everything below exists in the C++ SPIRE and has to work in the port:

- **Surfaces:** Gyroid, Diamond, Primitive, Lonsdaleite (hexagonal cell, `a : b : c = 1 : √3 : 1.7327`),
  I-WP, β-M rods and Σ⁺ rods, using the same nodal and Fourier level-set formulas.
- **Surface control:** level-set value *c*, or volume proportion of the first channel through SPIRE's lookup tables.
- **Geometry:** unit-cell scale factors (xy and z), slice width, height and thickness, slice position along
  the normal, orientation by Miller indices *hkl*, and resolution (*n<sub>x</sub>*, *n<sub>z</sub>*; *n<sub>y</sub>* follows the aspect ratio).
- **Orientation maths:** θ/φ from *hkl*; the smallest in-plane unit cell from the integer kernel of *(h k l)*
  (IML `kernelLong`); the in-plane rotation so that the longer base vector *b₁* lies along the image x axis;
  the periodicity length along the normal.
- **Membranes:** any number of extra membranes at signed distances with given widths, and per-channel
  "filled" flags (channel / membrane / channel / …).
- **Projection image:** linear or log scaling, inversion, 8-bit greyscale PNG; optionally the
  parameters printed in the image margin; unit-cell and orientation overlays.
- **Measurements:** channel volumes, membrane surface areas (CGAL advancing-front reconstruction, or the
  voxel-face fallback), percolation thresholds (largest sphere that passes through), maximal pore radius,
  minimal channel diameter from the topological skeleton (homotopic thinning), and channel-width
  distributions. Each can be run per slice or per primitive unit cell, at the resolutions set in the config.
- **Batch creation:** lists `1,2,3` and ranges `start:stop:step` for any parameter, file prefix and
  numbering, a `<prefix>_summary.txt` file, and "render parameters" / "render all parameters".
- **Export:** the voxel grid as `x y z marked channel`, channel surface points, topological networks,
  width distributions, and `write_parameters` / `read_parameters` files (the same text format, readable
  by both the C++ SPIRE and the port).
- **Command-line tools:** the batch tool, `get_channel_proportions` and `lookuptable_builder`.
- **GUI:** a PySide6 (Qt 6) desktop app with the same tabs: Parameters, Measurements, Batch creation and Export.
  It runs computations in background threads and shows a busy indicator for each task in the status bar.
- **Config file:** `global_settings.conf` with the same keys (`res_measure_*`, `level_min_width`, base-vector colours).

Additions in the port, available with either engine:

- a library API (`import spire`) and a command-line interface (`spire project …`, `spire batch …`, `spire measure …`);
- 3D model export (STL/OBJ/PLY/GLB) with the `continuous` engine, the same output as the MISTER PLIS *SPIRE 3D model* tool;
- the engine switch and a side-by-side difference view in the GUI.

## Planned layout

```
python/spire/            pure-Python package (API, parameters, I/O, GUI, CLI)
  core/                  geometry, lattice, level sets, lookup tables, image output
  engines/exact/         port of surface_projection::compute_projection & measurements
  engines/continuous/    MISTER PLIS signed-distance / implicit-solid engine (+ meshing)
  gui/                   PySide6 application
  cli/                   batch tool, get_channel_proportions, lookuptable_builder
rust/spire-kernels/      PyO3 crate: EDT, homotopic thinning, percolation, voxel loops
tests/parity/            golden outputs generated with the C++ build (bit-for-bit checks)
src/, ext_libs/, …       the original C++ SPIRE (reference, kept unchanged)
```

## Why Python, and where Rust

The arithmetic-heavy steps vectorise well in NumPy: evaluating the level sets on 10⁶–10⁸ points, the
projection sum, image scaling and the continuous engine's k-d tree and Newton steps. Some steps are
inherently serial graph and queue algorithms: SPIRE's own distance transform (where exact output
matters), homotopic thinning with its lookup table, the percolation flood fills and the neighbourhood
scans. In Python those would take minutes at the default 76³ voxels and hours at higher resolutions.
They go into a small **Rust** extension (`spire-kernels`, built with maturin/PyO3, using rayon for
threads). Each Rust kernel has a slow pure-Python reference twin, which keeps the kernels testable.
Details and benchmarks to hit are in the plan.

## Building the original C++ SPIRE (for reference outputs)

The parity tests need golden files produced by the original program. See
[`README.upstream.md`](README.upstream.md#install) for how to build it. In short, you need CMake, Qt 5,
libpng, GMP and BLAS, and optionally CGAL:

```sh
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_QT_GUI=ON -DBUILD_BATCH_TOOL=ON ..
make
```

## Developing the Python port

```sh
python3 -m venv .venv
.venv/bin/pip install maturin
.venv/bin/maturin develop --release -E dev,continuous   # builds spire._kernels (Rust) in place
.venv/bin/python -m pytest
```

The package lives in `python/spire/`, the Rust crate in `rust/spire-kernels/`. Golden data from the
C++ build is committed in `tests/parity/golden/`; [`tools/golden/`](tools/golden/README.md) has the
harness that produces it (it needs only GMP, OpenBLAS, libpng and Boost headers, no Qt).

## License

GPLv3, like the original SPIRE. All original copyright notices are kept. The bundled IML library and
the other third-party licences are in [`licenses/`](licenses/).
