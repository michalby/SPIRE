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

> **Status:** the port is complete (milestones M0–M8 of [`PORTING_PLAN.md`](PORTING_PLAN.md)). The
> `exact` engine's projections, measurements, exports, batch outputs, lookup tables and orientation
> sketch are bit-for-bit identical to the C++ SPIRE on x86-64 Linux. The comparison runs against golden
> data from the unchanged C++ sources. The exception is CGAL surface areas: CGAL's own results depend
> on memory layout, so these agree to about 1e-15, and to within 0.4 % for rare ambiguous cases
> ([details](docs/engines.md)).

## Documentation

- **[User guide](docs/user_guide.md):** installing; the desktop app, the `spire` command line, the
  compatible batch tool and the Python library; parameters and the settings file.
- **[The two engines](docs/engines.md):** how `exact` and `continuous` work, how their results differ,
  and which to use.
- **[Coming from the C++ SPIRE](docs/migration.md):** what carries over unchanged, and which behaviours
  differ.
- **[Benchmarks](docs/benchmarks.md)** and **[development](docs/development.md):** building, tests,
  golden data, CI, wheels and app bundles.
- **[`PORTING_PLAN.md`](PORTING_PLAN.md):** the design, the C++ → Python/Rust mapping and the feature
  matrix.

## Quick start

```sh
python3 -m venv .venv
.venv/bin/pip install maturin
.venv/bin/maturin develop --release -E gui,continuous
.venv/bin/spire-gui                                   # the desktop app
.venv/bin/spire project --set miller_l=2 --invert -o gyroid.png
.venv/bin/spire project --engine continuous --projection ray --invert -o gyroid_ray.png
.venv/bin/spire mesh --smooth 10 -o gyroid.stl        # 3D model of the same solid
```

```python
from spire import Params, project
p = Params(); p.set_hkl(1, 1, 0)
img = project(p).image(invert=True)                   # uint8, as SPIRE's get_image
```

---

## Features

Everything the C++ SPIRE does:

- **Surfaces:** Gyroid, Diamond, Primitive, Lonsdaleite (hexagonal cell, `a : b : c = 1 : √3 : 1.7327`),
  I-WP, β-M rods and Σ⁺ rods, with the same nodal and Fourier level-set formulas.
- **Surface control:** the level-set value *c*, or the volume proportion of the first channel through
  SPIRE's lookup tables.
- **Geometry:**
  - unit-cell scale factors (xy and z);
  - slice width, height, thickness and position along the normal;
  - orientation by Miller indices *hkl*;
  - resolution (*n<sub>x</sub>*, *n<sub>z</sub>*; *n<sub>y</sub>* follows the aspect ratio).
- **Orientation maths:** θ/φ from *hkl*; the smallest in-plane unit cell from the integer kernel of *(h k l)*
  (IML `kernelLong`); the in-plane rotation that puts the longer base vector *b₁* along the image x axis;
  the periodicity length along the normal.
- **Membranes:** any number of extra membranes at signed distances with given widths, and per-channel
  "filled" flags.
- **Projection image:** linear or log scaling, inversion, 8-bit greyscale PNG/PGM, the parameters printed
  under the image, and unit-cell and orientation overlays.
- **Measurements:** channel volumes, membrane areas (CGAL reconstruction or voxel faces), percolation thresholds, maximal pore radius, minimal
  channel diameter from the topological skeleton, and channel-width distributions. Each runs per slice or
  per primitive unit cell.
- **Batch creation:** lists and ranges for any parameter, ordered or random, a summary file, and
  post-processing (blur, grains, noise).
- **Export:** the voxel grid, channel surface points, topological networks, width distributions and the
  max-radius-covering transform. Parameter files are readable by both the C++ SPIRE and the port.
- **Tools:** the batch tool (`spire-batch-compat`, option for option) and the lookup-table generator
  (`spire tables`).
- **GUI:** a PySide6 (Qt 6) app with SPIRE's tabs, controls and tooltips. Its background workers can be
  stopped.

Added by the port:

- the library API (`import spire`) and the `spire` command line, with parallel batches;
- the `continuous` engine, with three projection modes (count, supersample, ray);
- closed 3D models (STL/OBJ/PLY/GLB/OFF) of the projected solid;
- the engine switch and a difference view in the app;
- seeded post-processing and random batches;
- app bundles for Windows, macOS and Linux, which replace the old precompiled Windows binaries.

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
.venv/bin/maturin develop --release -E dev,continuous,gui   # builds spire._kernels (Rust) in place
.venv/bin/python -m pytest
```

The package is in `python/spire/` and the Rust crate in `rust/spire-kernels/`. Golden data from the C++
build is committed in `tests/parity/golden/`. [`tools/golden/`](tools/golden/README.md) has the harness
that produces it; the harness needs only GMP, OpenBLAS, libpng and Boost headers, not Qt. The layout,
checks, CI and packaging are described in [docs/development.md](docs/development.md).

## License

GPLv3, like the original SPIRE. All original copyright notices are kept. The bundled IML library and
the other third-party licences are in [`licenses/`](licenses/).
